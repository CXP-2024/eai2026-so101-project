"""Embodied Tool-Use Agent exposing `pick(arm, target_xy)` and `place(arm, target_xy)` to a cloud VLM.

Reframes long-horizon manipulation as a physical ReAct / Tool-Use Agent loop:
  Observe(front, wrists, proprio)
    -> Plan & Ground via cloud VLM (GLM-4.5V outputs 2D [x1,y1,x2,y2] target boxes)
    -> Invoke Physical Skill Tool: `pick(arm, target_xy)` or `place(arm, target_xy)`
       (backed by lightweight Visual-Prompted ACT models: vp_moe_pick / vp_moe_place)
    -> Event-Triggered Tool Observation -> Verify -> Advance / Retract+Retry / Replan
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eai_so101.constants import ARM_HOME_QPOS, GRIPPER_OPEN
from eai_so101.policies.lang_act import LangACTPolicyRunner, TextEncoderCache
from eai_so101.policies.visual_prompt import ZONE_NORM_CENTERS
from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.monitor import EventTriggeredMonitor
from eai_so101.vlm.planner import VLMPlanner
from eai_so101.vlm.schema import SubgoalStep, TaskPlan
from eai_so101.vlm.verifier import VLMVerifier


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise 2D visual grounding module for a tabletop SO-101 robot camera. "
    "Return each visible colored cube's bounding box [x1, y1, x2, y2] in 0-1000 normalized coordinates "
    "(0=left/top, 1000=right/bottom). Return ONLY valid JSON."
)


@dataclass
class SkillCallRecord:
    tool: str
    arm: str
    target_xy: tuple[float, float] | None
    subtask: str
    outcome: str  # "advance" | "retry" | "replan"
    steps: int
    event: str | None = None
    reason: str = ""


class EmbodiedSkillAgent:
    """Cloud VLM Agent with two spatially grounded neural manipulation tools: `pick` and `place`."""

    def __init__(
        self,
        pick_ckpt: str,
        place_ckpt: str,
        vlm_client: ParateraVLMClient,
        replan_every: int = 32,
        window_k: int = 2,
        retract_steps: int = 14,
        max_retries_per_step: int = 2,
        device: str = "cuda",
    ) -> None:
        self.client = vlm_client
        self.planner = VLMPlanner(self.client, annotate_zones=True)
        self.verifier = VLMVerifier(self.client, annotate_zones=True, include_wrist=True)
        self.monitor = EventTriggeredMonitor(
            verifier=self.verifier,
            window_k=window_k,
            async_mode=False,
            max_retries_per_step=max_retries_per_step,
            pick_timeout_steps=100,
            place_timeout_steps=120,
        )

        # Two specialized physical skill tools sharing one lightweight text encoder
        shared_enc = TextEncoderCache(device=device)
        self.pick_tool = LangACTPolicyRunner(
            pick_ckpt, device=device, replan_every=replan_every, text_encoder=shared_enc
        )
        self.place_tool = LangACTPolicyRunner(
            place_ckpt, device=device, replan_every=replan_every, text_encoder=shared_enc
        )
        self.retract_steps = retract_steps

        self.plan: TaskPlan | None = None
        self.steps: list[SubgoalStep] = []
        self.step_idx: int = 0
        self.steps_in_current: int = 0
        self.completed_steps: list[SubgoalStep] = []
        self.skill_log: list[SkillCallRecord] = []
        self._retract_queue: list[np.ndarray] = []
        self._pending_replan_reason: str | None = None
        self._pending_failed_step: SubgoalStep | None = None
        self._cube_boxes_norm: dict[str, tuple[float, float]] = {}
        self._active_target_xy: tuple[float, float] | None = None
        self._grounded_step_key: tuple[int, int] | None = None  # (step_idx, retry_count)

    def reset(self) -> None:
        self.pick_tool.reset()
        self.place_tool.reset()
        self.monitor.reset_episode()
        self.plan = None
        self.steps = []
        self.step_idx = 0
        self.steps_in_current = 0
        self.completed_steps = []
        self.skill_log = []
        self._retract_queue.clear()
        self._pending_replan_reason = None
        self._pending_failed_step = None
        self._cube_boxes_norm = {}
        self._active_target_xy = None
        self._grounded_step_key = None

    def current_step(self) -> SubgoalStep | None:
        if 0 <= self.step_idx < len(self.steps):
            return self.steps[self.step_idx]
        return None

    @staticmethod
    def _extract_state12(obs: dict[str, Any]) -> np.ndarray:
        st = obs["state"]
        if "left_arm" in st and "right_arm" in st:
            return np.concatenate([st["left_arm"], st["right_arm"]], axis=-1).astype(np.float32)
        arm = np.asarray(st["arm"], dtype=np.float32)
        return arm if arm.shape[0] == 12 else np.concatenate([arm, arm], axis=-1)

    def _queue_retract_to_home(self, obs: dict[str, Any], arm: str) -> None:
        q_curr = self._extract_state12(obs)
        q_target = q_curr.copy()
        home_pose = ARM_HOME_QPOS.astype(np.float32).copy()
        if arm == "left":
            q_target[:6] = home_pose
        else:
            q_target[6:] = home_pose
        self._retract_queue.clear()
        for s in range(1, self.retract_steps + 1):
            u = 0.5 * (1.0 - np.cos(np.pi * (s / self.retract_steps)))
            self._retract_queue.append(((1.0 - u) * q_curr + u * q_target).astype(np.float32))
        self.pick_tool.clear_chunk_cache()
        self.place_tool.clear_chunk_cache()

    def _ground_cubes_vlm(self, front_rgb: np.ndarray, colors: list[str]) -> dict[str, tuple[float, float]]:
        """Query cloud VLM (GLM-4.5V) for 2D [x1, y1, x2, y2] bounding boxes of requested cubes."""
        cols = sorted({c.lower().strip() for c in colors if c})
        if not cols:
            return {}
        schema_str = ", ".join(f'"{c}": [x1, y1, x2, y2]' for c in cols)
        user_txt = (
            f"Locate the following colored cubes in this tabletop image: {', '.join(cols)}. "
            f"Return ONLY valid JSON with exact keys: {{{schema_str}}} in 0-1000 normalized coordinates."
        )
        payload, _, _, _ = self.client.chat_vision_json(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_text=user_txt,
            images=[("Front tabletop view:", front_rgb)],
            max_tokens=320,
            temperature=0.0,
        )
        out: dict[str, tuple[float, float]] = {}
        if isinstance(payload, dict):
            for c in cols:
                bb = payload.get(c)
                if isinstance(bb, list) and len(bb) == 4:
                    x1, y1, x2, y2 = [float(v) for v in bb]
                    out[c] = (
                        float(np.clip((x1 + x2) / 2000.0, 0.02, 0.98)),
                        float(np.clip((y1 + y2) / 2000.0, 0.02, 0.98)),
                    )
        return out

    def _resolve_target_xy(self, obs: dict[str, Any], step: SubgoalStep, force_reground: bool = False) -> tuple[float, float] | None:
        """Resolve 2D target (nx, ny) for a `pick` or `place` skill call using VLM visual grounding."""
        if step.skill == "pick":
            color = (step.object_color or "").lower().strip()
            if force_reground or color not in self._cube_boxes_norm:
                grounded = self._ground_cubes_vlm(obs["images"]["front"], [color])
                self._cube_boxes_norm.update(grounded)
            return self._cube_boxes_norm.get(color)

        if step.skill == "place_on" and step.target_object:
            base_c = step.target_object.lower().strip()
            grounded = self._ground_cubes_vlm(obs["images"]["front"], [base_c])
            if base_c in grounded:
                self._cube_boxes_norm[base_c] = grounded[base_c]
            return self._cube_boxes_norm.get(base_c)

        # place_in_zone
        zone = (step.target_zone or "middle").lower().strip()
        p_low = step.subtask_prompt.lower()
        slot = "front" if "(front)" in p_low else ("back" if "(back)" in p_low else "center")
        return ZONE_NORM_CENTERS.get((zone, slot), ZONE_NORM_CENTERS.get((zone, "center")))

    def _ensure_plan_and_grounding(self, obs: dict[str, Any]) -> None:
        if self.plan is None:
            instruction = str(obs.get("prompt", ""))
            self.plan = self.planner.plan(obs["images"]["front"], instruction)
            self.steps = list(self.plan.steps)
            self.step_idx = 0
            # Batch-ground all mentioned cubes ONCE at episode start (only 1 VLM call, ~1.7s!)
            all_colors = [s.object_color for s in self.steps if s.object_color]
            self._cube_boxes_norm = self._ground_cubes_vlm(obs["images"]["front"], all_colors)

    def get_step_action(self, obs: dict[str, Any]) -> np.ndarray:
        """Execute one 20 Hz control step within the closed-loop Embodied Skill Agent."""
        home12 = np.concatenate([ARM_HOME_QPOS, ARM_HOME_QPOS]).astype(np.float32)

        # 1. Finish smooth retraction before retrying or replanning
        if self._retract_queue:
            act = self._retract_queue.pop(0)
            if not self._retract_queue and self._pending_replan_reason is not None:
                failed = self._pending_failed_step
                reason = self._pending_replan_reason
                self._pending_failed_step = None
                self._pending_replan_reason = None
                if failed is not None:
                    new_plan = self.planner.replan(
                        front_rgb=obs["images"]["front"],
                        instruction=str(obs.get("prompt", "")),
                        completed_steps=self.completed_steps,
                        failed_step=failed,
                        failure_reason=reason,
                    )
                    self.steps = list(new_plan.steps)
                    self.step_idx = 0
                    self.steps_in_current = 0
                    self._grounded_step_key = None
                    self._cube_boxes_norm = {}
                    self.monitor.reset_subgoal(keep_retries=False)
            return act

        self._ensure_plan_and_grounding(obs)
        cur = self.current_step()
        if cur is None:
            return home12

        # 2. Ensure target_xy is grounded for current skill call (re-ground on retry!)
        step_key = (self.step_idx, self.monitor.retries_on_current)
        if self._grounded_step_key != step_key:
            is_retry = self.monitor.retries_on_current > 0
            self._active_target_xy = self._resolve_target_xy(obs, cur, force_reground=is_retry)
            self._grounded_step_key = step_key

        # 3. Monitor proprioceptive events and verify tool result via VLM
        decision = self.monitor.observe_step(obs, cur)
        tool_name = "pick" if cur.skill == "pick" else "place"
        if decision.action == "advance":
            self.skill_log.append(
                SkillCallRecord(
                    tool=tool_name,
                    arm=cur.arm,
                    target_xy=self._active_target_xy,
                    subtask=cur.subtask_prompt,
                    outcome="advance",
                    steps=self.steps_in_current,
                    event=decision.trigger_event,
                    reason=decision.verification.reason if decision.verification else "",
                )
            )
            self.completed_steps.append(cur)
            self.step_idx += 1
            self.steps_in_current = 0
            self._grounded_step_key = None
            self.monitor.reset_subgoal(keep_retries=False)
            self.pick_tool.clear_chunk_cache()
            self.place_tool.clear_chunk_cache()
            cur = self.current_step()
            if cur is None:
                return home12
            self._active_target_xy = self._resolve_target_xy(obs, cur, force_reground=False)
            self._grounded_step_key = (self.step_idx, 0)

        elif decision.action == "retry":
            self.skill_log.append(
                SkillCallRecord(
                    tool=tool_name,
                    arm=cur.arm,
                    target_xy=self._active_target_xy,
                    subtask=cur.subtask_prompt,
                    outcome="retry",
                    steps=self.steps_in_current,
                    event=decision.trigger_event,
                    reason=decision.verification.reason if decision.verification else "",
                )
            )
            retract_arm = cur.arm
            if (
                cur.skill != "pick"
                and self.step_idx > 0
                and self.steps[self.step_idx - 1].skill == "pick"
                and self.steps[self.step_idx - 1].object_color == cur.object_color
            ):
                self.step_idx -= 1
                if self.completed_steps and self.completed_steps[-1] == self.steps[self.step_idx]:
                    self.completed_steps.pop()
                retract_arm = self.steps[self.step_idx].arm
            self.steps_in_current = 0
            self._grounded_step_key = None
            self.monitor.reset_subgoal(keep_retries=True)
            self._queue_retract_to_home(obs, retract_arm)
            return self._retract_queue.pop(0)

        elif decision.action == "replan":
            reason = decision.verification.reason if decision.verification else "skill verification failed"
            self.skill_log.append(
                SkillCallRecord(
                    tool=tool_name,
                    arm=cur.arm,
                    target_xy=self._active_target_xy,
                    subtask=cur.subtask_prompt,
                    outcome="replan",
                    steps=self.steps_in_current,
                    event=decision.trigger_event,
                    reason=reason,
                )
            )
            self._pending_failed_step = cur
            self._pending_replan_reason = reason
            self._queue_retract_to_home(obs, cur.arm)
            return self._retract_queue.pop(0)

        # 4. Invoke the selected physical skill tool with VLM-grounded target_xy
        self.steps_in_current += 1
        if cur.skill == "pick":
            return self.pick_tool.get_step_action(
                obs, prompt_override=cur.subtask_prompt, target_norm=self._active_target_xy
            )
        return self.place_tool.get_step_action(
            obs, prompt_override=cur.subtask_prompt, target_norm=self._active_target_xy
        )
