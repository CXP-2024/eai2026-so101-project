"""Hierarchical closed-loop VLM planner + verifier + VLA executor policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eai_so101.constants import ARM_HOME_QPOS, GRIPPER_OPEN
from eai_so101.policies.lang_act import LangACTPolicyRunner
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.monitor import EventTriggeredMonitor
from eai_so101.vlm.planner import VLMPlanner
from eai_so101.vlm.schema import SubgoalStep, TaskPlan


@dataclass
class EpisodeTrace:
    plan: TaskPlan | None = None
    replans: list[TaskPlan] = field(default_factory=list)
    completed_steps: list[SubgoalStep] = field(default_factory=list)
    retract_count: int = 0
    subgoal_switches: list[dict[str, Any]] = field(default_factory=list)


class HierarchicalVLMPolicy:
    """Closed-loop VLM Planner + Event-Triggered Verifier + Language-Conditioned Executor.

    Supports three hierarchical execution modes for clean ablation:
    - `"ours"`: VLM plan + EventTriggeredMonitor + VLMVerifier + retract-and-retry/replan
    - `"open_loop"`: VLM plan at t=0, fixed-duration switching, no verifier/retry (Baseline B3)
    """

    def __init__(
        self,
        executor: LangACTPolicyRunner,
        vlm_client: ParateraVLMClient | None = None,
        planner: VLMPlanner | None = None,
        monitor: EventTriggeredMonitor | None = None,
        mode: str = "ours",
        annotate_zones: bool = True,
        include_wrist: bool = True,
        window_k: int = 2,
        async_verify: bool = False,
        poll_interval_steps: int | None = None,
        fixed_pick_steps: int = 74,
        fixed_place_steps: int = 94,
        retract_steps: int = 12,
    ) -> None:
        self.executor = executor
        self.mode = mode
        self.fixed_pick_steps = fixed_pick_steps
        self.fixed_place_steps = fixed_place_steps
        self.retract_steps = retract_steps

        self.client = vlm_client or ParateraVLMClient()
        self.planner = planner or VLMPlanner(self.client, annotate_zones=annotate_zones)
        if monitor is not None:
            self.monitor = monitor
        else:
            from eai_so101.vlm.verifier import VLMVerifier

            verifier = VLMVerifier(self.client, annotate_zones=annotate_zones, include_wrist=include_wrist)
            self.monitor = EventTriggeredMonitor(
                verifier=verifier,
                window_k=window_k,
                async_mode=async_verify,
                poll_interval_steps=poll_interval_steps,
            )

        self.plan: TaskPlan | None = None
        self.steps: list[SubgoalStep] = []
        self.step_idx: int = 0
        self.steps_in_current = 0
        self._retract_queue: list[np.ndarray] = []
        self._pending_replan_reason: str | None = None
        self._pending_failed_step: SubgoalStep | None = None
        self.trace = EpisodeTrace()

    def reset(self, **kwargs: Any) -> None:
        self.executor.reset()
        self.monitor.reset_episode()
        self.plan = None
        self.steps = []
        self.step_idx = 0
        self.steps_in_current = 0
        self._retract_queue.clear()
        self._pending_replan_reason = None
        self._pending_failed_step = None
        self.trace = EpisodeTrace()

    @staticmethod
    def _extract_state12(obs: dict[str, Any]) -> np.ndarray:
        st = obs["state"]
        if "left_arm" in st and "right_arm" in st:
            return np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
        arm = np.asarray(st["arm"], dtype=np.float32)
        return arm if arm.shape[0] == 12 else np.concatenate([arm, arm], axis=-1)

    def _queue_retract_to_home(self, obs: dict[str, Any], arm: str) -> None:
        """Schedule smooth open-gripper arm retraction toward ARM_HOME_QPOS for clean recovery."""
        q_curr = self._extract_state12(obs)
        q_target = q_curr.copy()
        home_open = ARM_HOME_QPOS.astype(np.float32).copy()
        home_open[5] = GRIPPER_OPEN
        if arm == "left":
            q_target[:6] = home_open
        else:
            q_target[6:] = home_open
        self._retract_queue.clear()
        for s in range(1, self.retract_steps + 1):
            u = 0.5 * (1.0 - np.cos(np.pi * (s / self.retract_steps)))
            self._retract_queue.append(((1.0 - u) * q_curr + u * q_target).astype(np.float32))
        self.trace.retract_count += 1
        self.executor.clear_chunk_cache()

    def _ensure_plan(self, obs: dict[str, Any]) -> None:
        if self.plan is not None:
            return
        instruction = str(obs.get("prompt", ""))
        self.plan = self.planner.plan(obs["images"]["front"], instruction)
        self.steps = list(self.plan.steps)
        self.step_idx = 0
        self.steps_in_current = 0
        self.trace.plan = self.plan
        self.monitor.reset_subgoal(keep_retries=False)

    def current_step(self) -> SubgoalStep | None:
        if 0 <= self.step_idx < len(self.steps):
            return self.steps[self.step_idx]
        return None

    def get_step_action(self, obs: dict[str, Any]) -> np.ndarray:
        self._ensure_plan(obs)

        # Finish any smooth retract-to-home maneuver before starting retry/replan
        if self._retract_queue:
            q_cmd = self._retract_queue.pop(0)
            if not self._retract_queue and self._pending_replan_reason is not None and self._pending_failed_step is not None:
                # Replan AFTER retracting arm out of camera view so VLM sees table clearly!
                new_plan = self.planner.replan(
                    front_rgb=obs["images"]["front"],
                    instruction=str(obs.get("prompt", "")),
                    completed_steps=self.trace.completed_steps,
                    failed_step=self._pending_failed_step,
                    failure_reason=self._pending_replan_reason,
                )
                self.trace.replans.append(new_plan)
                self.steps = list(new_plan.steps)
                self.step_idx = 0
                self.steps_in_current = 0
                self.monitor.reset_subgoal(keep_retries=False)
                self._pending_replan_reason = None
                self._pending_failed_step = None
            return q_cmd

        cur = self.current_step()
        if cur is None:
            # All subgoals complete: hold final settled home pose
            return np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

        if self.mode == "open_loop":
            budget = self.fixed_pick_steps if cur.skill == "pick" else self.fixed_place_steps
            if self.steps_in_current >= budget:
                self.trace.completed_steps.append(cur)
                self.step_idx += 1
                self.steps_in_current = 0
                self.executor.clear_chunk_cache()
                cur = self.current_step()
                if cur is None:
                    return np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
            self.steps_in_current += 1
            return self.executor.get_step_action(obs, prompt_override=cur.subtask_prompt)

        # Closed-loop ("ours"): monitor proprioception events + VLM verifier
        decision = self.monitor.observe_step(obs, cur)
        if decision.action == "advance":
            self.trace.completed_steps.append(cur)
            self.trace.subgoal_switches.append(
                {
                    "action": "advance",
                    "from_subtask": cur.subtask_prompt,
                    "event": decision.trigger_event,
                    "steps": self.steps_in_current,
                }
            )
            self.step_idx += 1
            self.steps_in_current = 0
            self.monitor.reset_subgoal(keep_retries=False)
            self.executor.clear_chunk_cache()
            cur = self.current_step()
            if cur is None:
                return np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

        elif decision.action == "retry":
            self.trace.subgoal_switches.append(
                {
                    "action": "retry",
                    "subtask": cur.subtask_prompt,
                    "event": decision.trigger_event,
                    "reason": decision.verification.reason if decision.verification else "",
                    "steps": self.steps_in_current,
                }
            )
            retract_arm = cur.arm
            if (
                cur.skill in ("place_in_zone", "place_on")
                and self.step_idx > 0
                and self.steps[self.step_idx - 1].skill == "pick"
                and self.steps[self.step_idx - 1].object_color == cur.object_color
            ):
                # Roll back to preceding pick so a dropped cube is grasped again rather than placed empty-handed.
                self.step_idx -= 1
                if self.trace.completed_steps and self.trace.completed_steps[-1] == self.steps[self.step_idx]:
                    self.trace.completed_steps.pop()
                retract_arm = self.steps[self.step_idx].arm
            self.steps_in_current = 0
            self.monitor.reset_subgoal(keep_retries=True)
            self._queue_retract_to_home(obs, retract_arm)
            return self._retract_queue.pop(0)

        elif decision.action == "replan":
            reason = decision.verification.reason if decision.verification else "subgoal verification failed"
            self.trace.subgoal_switches.append(
                {
                    "action": "replan",
                    "subtask": cur.subtask_prompt,
                    "event": decision.trigger_event,
                    "reason": reason,
                    "steps": self.steps_in_current,
                }
            )
            self._pending_failed_step = cur
            self._pending_replan_reason = reason
            self._queue_retract_to_home(obs, cur.arm)
            return self._retract_queue.pop(0)

        self.steps_in_current += 1
        return self.executor.get_step_action(obs, prompt_override=cur.subtask_prompt)

    def get_action(self, obs: dict[str, Any], horizon: int = 16) -> np.ndarray:
        """Course-compatible block interface `(horizon, 12)`."""
        self._ensure_plan(obs)
        cur = self.current_step()
        if cur is None:
            home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
            return np.repeat(home12[None, :], horizon, axis=0)
        # Update monitor with latest observation and obtain action chunk for active subgoal
        if self.mode != "open_loop":
            decision = self.monitor.observe_step(obs, cur)
            if decision.action == "advance":
                self.trace.completed_steps.append(cur)
                self.step_idx += 1
                self.monitor.reset_subgoal(keep_retries=False)
                self.executor.clear_chunk_cache()
                cur = self.current_step()
                if cur is None:
                    home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
                    return np.repeat(home12[None, :], horizon, axis=0)
            elif decision.action == "retry":
                if (
                    cur.skill in ("place_in_zone", "place_on")
                    and self.step_idx > 0
                    and self.steps[self.step_idx - 1].skill == "pick"
                    and self.steps[self.step_idx - 1].object_color == cur.object_color
                ):
                    self.step_idx -= 1
                    if self.trace.completed_steps and self.trace.completed_steps[-1] == self.steps[self.step_idx]:
                        self.trace.completed_steps.pop()
                    cur = self.steps[self.step_idx]
                self.monitor.reset_subgoal(keep_retries=True)
                self.executor.clear_chunk_cache()
            elif decision.action == "replan":
                reason = decision.verification.reason if decision.verification else "verification failed"
                new_plan = self.planner.replan(
                    front_rgb=obs["images"]["front"],
                    instruction=str(obs.get("prompt", "")),
                    completed_steps=self.trace.completed_steps,
                    failed_step=cur,
                    failure_reason=reason,
                )
                self.steps = list(new_plan.steps)
                self.step_idx = 0
                self.monitor.reset_subgoal(keep_retries=False)
                self.executor.clear_chunk_cache()
                cur = self.current_step()
                if cur is None:
                    home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)
                    return np.repeat(home12[None, :], horizon, axis=0)
        return self.executor.get_action(obs, horizon=horizon, prompt_override=cur.subtask_prompt)
