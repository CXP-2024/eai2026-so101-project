"""Event-triggered sliding-window subgoal monitor for closed-loop execution."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eai_so101.vlm.schema import SubgoalStep, VerificationResult
from eai_so101.vlm.verifier import VLMVerifier


@dataclass
class MonitorDecision:
    """State transition output emitted by `EventTriggeredMonitor.observe_step`."""

    action: str  # "continue" | "advance" | "retry" | "replan" | "done"
    trigger_event: str | None = None
    verification: VerificationResult | None = None


@dataclass
class MonitorStats:
    checks_triggered: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    retries_used: int = 0
    replans_used: int = 0
    events_log: list[dict[str, Any]] = field(default_factory=list)


class EventTriggeredMonitor:
    """Sliding-window event detector that queries `VLMVerifier` only at meaningful boundaries.

    Triggers verification ONLY when:
    1. Gripper finishes closing during `pick` (and arm has lifted/settled for a few steps),
    2. Gripper opens & arm retracts/settles during `place_in_zone` / `place_on`,
    3. Or a per-subgoal timeout is reached.

    Supports both synchronous verification (deterministic evaluation) and asynchronous
    background verification (non-blocking `get_action` execution).
    """

    def __init__(
        self,
        verifier: VLMVerifier,
        window_k: int = 2,
        async_mode: bool = False,
        poll_interval_steps: int | None = None,
        max_retries_per_step: int = 2,
        pick_timeout_steps: int = 95,
        place_timeout_steps: int = 125,
    ) -> None:
        self.verifier = verifier
        self.window_k = max(1, int(window_k))
        self.async_mode = async_mode
        self.poll_interval_steps = poll_interval_steps
        self.max_retries_per_step = max_retries_per_step
        self.pick_timeout_steps = pick_timeout_steps
        self.place_timeout_steps = place_timeout_steps

        self._front_buf: deque[np.ndarray] = deque(maxlen=self.window_k)
        self._wrist_buf: deque[np.ndarray] = deque(maxlen=self.window_k)
        self._q_history: deque[np.ndarray] = deque(maxlen=12)

        self.steps_in_subgoal = 0
        self.retries_on_current = 0
        self._checked_this_attempt_at: int = -999
        self._was_open = False
        self._was_closed = False
        self._saw_close_event = False
        self._steps_since_close = 0
        self._saw_open_event = False
        self._steps_since_open = 0
        self._pending_future: Future[VerificationResult] | None = None
        self._pending_event: str | None = None
        self._executor = ThreadPoolExecutor(max_workers=1) if async_mode else None
        self.stats = MonitorStats()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)

    def reset_episode(self) -> None:
        self._front_buf.clear()
        self._wrist_buf.clear()
        self._q_history.clear()
        self.stats = MonitorStats()
        self.reset_subgoal(keep_retries=False)

    def reset_subgoal(self, keep_retries: bool = False) -> None:
        self._front_buf.clear()
        self._wrist_buf.clear()
        self._q_history.clear()
        self.steps_in_subgoal = 0
        if not keep_retries:
            self.retries_on_current = 0
        self._checked_this_attempt_at = -999
        self._was_open = False
        self._was_closed = False
        self._saw_close_event = False
        self._steps_since_close = 0
        self._saw_open_event = False
        self._steps_since_open = 0
        self._pending_future = None
        self._pending_event = None

    @staticmethod
    def _extract_arms(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        state = obs["state"]
        if "left_arm" in state and "right_arm" in state:
            return (
                np.asarray(state["left_arm"], dtype=np.float32),
                np.asarray(state["right_arm"], dtype=np.float32),
            )
        arm = np.asarray(state["arm"], dtype=np.float32)
        if arm.shape[0] == 12:
            return arm[:6], arm[6:]
        return arm, arm

    @staticmethod
    def _extract_wrist(obs: dict[str, Any], active_arm: str) -> np.ndarray | None:
        imgs = obs.get("images", {})
        if active_arm == "left" and "left_wrist" in imgs:
            return imgs["left_wrist"]
        if active_arm == "right" and "right_wrist" in imgs:
            return imgs["right_wrist"]
        if "wrist" in imgs:
            return imgs["wrist"]
        return None

    def _detect_trigger(self, step: SubgoalStep, active_q: np.ndarray) -> str | None:
        # Optional fixed-interval ablation baseline
        if self.poll_interval_steps is not None and self.poll_interval_steps > 0:
            if self.steps_in_subgoal > 0 and self.steps_in_subgoal % self.poll_interval_steps == 0:
                return f"periodic_{self.poll_interval_steps}"
            return None

        # Cooldown so we don't spam checks in consecutive steps
        if self.steps_in_subgoal - self._checked_this_attempt_at < 18:
            return None

        g_curr = float(active_q[5])
        if len(self._q_history) >= 2:
            g_prev = float(self._q_history[-2][5])
            if step.skill == "pick":
                # Hysteresis gripper closing edge only after arm has left home (>=25 steps)
                if self.steps_in_subgoal >= 12 and g_curr >= 0.40:
                    self._was_open = True
                if self.steps_in_subgoal >= 25 and not self._saw_close_event and (
                    (self._was_open and g_curr <= 0.33) or (g_prev > 0.35 and g_curr <= 0.32)
                ):
                    self._saw_close_event = True
                    self._steps_since_close = 0
                if self._saw_close_event:
                    self._steps_since_close += 1
                    # Also check if motion settled after lift
                    settled = False
                    if len(self._q_history) >= 5:
                        vel = float(np.max(np.abs(self._q_history[-1][:5] - self._q_history[-4][:5])))
                        settled = vel < 0.015
                    if (self._steps_since_close >= 22 and settled) or self._steps_since_close >= 32:
                        return "gripper_close_lift"
            else:
                # Place skills: hysteresis gripper opening edge only after arm has approached target (>=25 steps)
                if self.steps_in_subgoal >= 12 and g_curr <= 0.34:
                    self._was_closed = True
                if self.steps_in_subgoal >= 25 and not self._saw_open_event and (
                    (self._was_closed and g_curr >= 0.42) or (g_prev < 0.38 and g_curr >= 0.45)
                ):
                    self._saw_open_event = True
                    self._steps_since_open = 0
                if self._saw_open_event:
                    self._steps_since_open += 1
                    settled = False
                    if len(self._q_history) >= 5:
                        vel = float(np.max(np.abs(self._q_history[-1][:5] - self._q_history[-4][:5])))
                        settled = vel < 0.020
                    min_retreat = 24 if step.skill == "place_on" else 18
                    max_retreat = 36 if step.skill == "place_on" else 30
                    if (self._steps_since_open >= min_retreat and settled) or self._steps_since_open >= max_retreat:
                        return "gripper_open_retreat"

        # Settled fallback only when no gripper close/open transition is already in progress
        settled_min_steps = 72 if step.skill == "pick" else 88
        if (
            not self._saw_close_event
            and not self._saw_open_event
            and self.steps_in_subgoal >= settled_min_steps
            and len(self._q_history) >= 6
        ):
            vel = float(np.max(np.abs(self._q_history[-1] - self._q_history[-6])))
            if vel < 0.008 and self._checked_this_attempt_at < 0:
                return "arm_settled"

        timeout = self.pick_timeout_steps if step.skill == "pick" else self.place_timeout_steps
        if self.steps_in_subgoal >= timeout:
            return "timeout"
        return None

    def _consume_result(self, step: SubgoalStep, event: str, res: VerificationResult) -> MonitorDecision:
        self.stats.checks_triggered += 1
        self.stats.events_log.append(
            {
                "step_id": step.step_id,
                "subtask": step.subtask_prompt,
                "steps_in_subgoal": self.steps_in_subgoal,
                "event": event,
                "satisfied": res.satisfied,
                "failure_mode": res.failure_mode,
                "latency_s": round(res.latency_s, 3),
                "reason": res.reason,
            }
        )

        if res.satisfied:
            self.stats.checks_passed += 1
            return MonitorDecision(action="advance", trigger_event=event, verification=res)

        self.stats.checks_failed += 1
        # If periodic polling says in_progress before timeout, let execution continue
        if res.failure_mode == "in_progress" and event != "timeout" and self.steps_in_subgoal < (
            self.pick_timeout_steps if step.skill == "pick" else self.place_timeout_steps
        ) - 10:
            return MonitorDecision(action="continue", trigger_event=event, verification=res)

        # For dropped object during place, replan so the planner can re-insert pick -> place!
        if step.skill != "pick" and res.failure_mode in ("dropped", "not_grasped", "wrong_zone", "misaligned_stack"):
            if self.retries_on_current < self.max_retries_per_step:
                self.retries_on_current += 1
                self.stats.replans_used += 1
                return MonitorDecision(action="replan", trigger_event=event, verification=res)

        if self.retries_on_current < self.max_retries_per_step:
            self.retries_on_current += 1
            self.stats.retries_used += 1
            return MonitorDecision(action="retry", trigger_event=event, verification=res)

        # Exhausted retries: ask planner to replan from current state
        self.stats.replans_used += 1
        return MonitorDecision(action="replan", trigger_event=event, verification=res)

    def observe_step(self, obs: dict[str, Any], step: SubgoalStep) -> MonitorDecision:
        """Record latest observation and trigger or collect VLM verification if an event fires."""
        front = obs["images"]["front"]
        wrist = self._extract_wrist(obs, step.arm)
        left_q, right_q = self._extract_arms(obs)
        active_q = right_q if step.arm == "right" else left_q

        self._front_buf.append(front)
        if wrist is not None:
            self._wrist_buf.append(wrist)
        self._q_history.append(active_q.copy())
        self.steps_in_subgoal += 1

        # Collect completed async verification if running
        if self._pending_future is not None:
            if self._pending_future.done():
                res = self._pending_future.result()
                ev = self._pending_event or "async"
                self._pending_future = None
                self._pending_event = None
                return self._consume_result(step, ev, res)
            return MonitorDecision(action="continue")

        event = self._detect_trigger(step, active_q)
        if event is None:
            return MonitorDecision(action="continue")

        self._checked_this_attempt_at = self.steps_in_subgoal
        front_snap = list(self._front_buf)
        wrist_snap = list(self._wrist_buf) if self._wrist_buf else None

        if self.async_mode and self._executor is not None and event != "timeout":
            self._pending_event = event
            self._pending_future = self._executor.submit(
                self.verifier.verify,
                front_snap,
                step,
                wrist_snap,
                left_q.copy(),
                right_q.copy(),
            )
            return MonitorDecision(action="continue", trigger_event=f"{event}_dispatched")

        res = self.verifier.verify(
            front_frames=front_snap,
            step=step,
            wrist_frames=wrist_snap,
            left_qpos=left_q,
            right_qpos=right_q,
        )
        return self._consume_result(step, event, res)
