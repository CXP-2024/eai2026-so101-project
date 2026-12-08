"""Closed-loop VLM task planner and replanner with calibrated camera zone grounding."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from eai_so101.vlm.client import ParateraVLMClient
from eai_so101.vlm.schema import SubgoalStep, TaskPlan


def annotate_front_view(front_rgb: np.ndarray) -> np.ndarray:
    """Draw non-privileged fixed-camera zone badges along the bottom border of `front` RGB.

    Using calibrated camera geometry, the overhead front camera faces the robots from the front:
    - Image-LEFT  == Robot's RIGHT zone (served by RIGHT arm)
    - Image-CENTER == MIDDLE zone
    - Image-RIGHT == Robot's LEFT zone (served by LEFT arm)

    Badges sit strictly in the bottom margin (y >= 448) so tabletop zones & cubes stay unoccluded.
    """
    img = np.asarray(front_rgb, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    scale_x = w / 640.0
    scale_y = h / 480.0

    # Bottom zone labels (outside taped boxes)
    badges = [
        (int(12 * scale_x), int(450 * scale_y), int(214 * scale_x), int(476 * scale_y), "right zone (R-arm)"),
        (int(232 * scale_x), int(450 * scale_y), int(408 * scale_x), int(476 * scale_y), "middle zone"),
        (int(426 * scale_x), int(450 * scale_y), int(628 * scale_x), int(476 * scale_y), "left zone (L-arm)"),
    ]
    overlay = img.copy()
    for x0, y0, x1, y1, _ in badges:
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), thickness=-1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, dst=img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.36, 0.45 * min(scale_x, scale_y))
    thickness = 1
    for x0, y0, x1, y1, label in badges:
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        tx = x0 + max(4, (x1 - x0 - tw) // 2)
        ty = y0 + max(th + 2, (y1 - y0 + th) // 2)
        cv2.putText(img, label, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return img


PLANNER_SYSTEM_PROMPT = """You are the high-level closed-loop task planner for a bimanual SO-101 tabletop robot cell.

CAMERA & WORKSPACE CONVENTION (CRITICAL — READ CAREFULLY):
- The overhead `front` camera faces the two robots from across the table.
- Top-left of the image is the ROBOT'S RIGHT ARM; the leftmost taped box is the ROBOT'S RIGHT ZONE (`right`).
- Center taped box is the MIDDLE ZONE (`middle`).
- Top-right of the image is the ROBOT'S LEFT ARM; the rightmost taped box is the ROBOT'S LEFT ZONE (`left`).
- Tabletop objects may be 3.0 cm colored cubes (`red`, `green`, `blue`, `yellow`) OR other graspable objects (such as opaque gray cups/containers; specify a cup by its zone, e.g., `object_color="gray cup in left zone"`).

ARM REACHABILITY & SKILL RULES:
- `right` arm handles tasks in the `right` zone (including middle <-> right transfers, right-zone or middle-zone Lift, right-zone Stack).
- `left` arm handles tasks in the `left` zone (middle <-> left transfers, left-zone Lift, and left-zone Stack).
- CRITICAL SAME-ARM RULE: In every `(pick -> place_in_zone)` or `(pick -> place_on)` pair for an object, BOTH steps MUST use the SAME `arm` (`arm="left"` if destination zone is `"left"`; `arm="right"` if destination zone is `"right"`). Never pick with `right` arm and place with `left` arm!
- Available atomic skills:
  1. `"pick"`: grasp a target object (cube, cup handle, etc.) and lift it clear off the table. Required fields: `arm`, `skill="pick"`, `object_color` (semantic target description, e.g. `"red"` or `"gray cup in left zone"`), `expected_state`.
  2. `"place_in_zone"`: transport and release a held object into a zone (`left`, `middle`, or `right`). Required fields: `arm`, `skill="place_in_zone"`, `object_color`, `target_zone`, `slot` (`"front"`, `"back"`, or `"center"`), `expected_state`.
  3. `"place_on"`: transport and stack a held object squarely on top of a base object already resting in `target_zone`. Required fields: `arm`, `skill="place_on"`, `object_color`, `target_object`, `target_zone`, `expected_state`.

ORDERING RULES FOR MULTI-OBJECT TASKS:
- Each `"pick"` MUST be immediately followed by `"place_in_zone"` or `"place_on"` on the SAME object before picking another object (unless the instruction only asks to lift/uncover an object).
- If placing TWO separate cubes side-by-side into the same zone (no stacking), assign `slot="front"` to the first cube and `slot="back"` to the second cube in that zone.
- If STACKING cube A on top of cube B inside zone Z:
  - Look at the image! If B is ALREADY sitting in zone Z (e.g., single-arm Stack where both red and green start in `ROBOT RIGHT ZONE`), do NOT place B again! Output ONLY 2 steps: `pick` A, then `place_on` A onto `target_object=B` in zone Z.
  - If B is currently in the `MIDDLE ZONE` (e.g., LongSort L3), first `pick` B (with arm Z) and `place_in_zone` B into zone Z with `slot="center"`, THEN `pick` A (with arm Z) and `place_on` A onto `target_object=B` in zone Z.
- For Lift / Uncover ("Lift the red cube..." or "Lift the cup in the left zone..."): output 1 step with `skill="pick"`, `arm="left"` if the target is in the `left` zone else `arm="right"`, and `object_color` naming the exact object & zone (e.g., `"red"` or `"gray cup in left zone"`).
- REPEATED TRANSFERS / EXACT COUNTS: When an instruction specifies an explicit transfer chain (e.g. `middle -> right -> middle -> right -> middle -> right` for 3 visits to the right zone), emit EVERY SINGLE `(pick -> place_in_zone)` pair for EVERY arrow in the chain (e.g., 3 visits = 5 arrows = 10 steps; 2 visits = 3 arrows = 6 steps). Do NOT stop early!
- FLEXIBLE OUTER ZONE ("left or right outer zones"): When any outer zone is allowed for each cube, route each cube to the outer zone on the side of the arm closest to it (`right` if cube is on the left/center-left of the image, `left` if cube is on the right/center-right) and alternate `slot="front"` / `slot="back"` to avoid crowding or cross-midline reach limits.

CANONICAL EXAMPLES:
1) Instruction: "Stack the red cube squarely on top of the green cube using the right arm." (both already in ROBOT RIGHT ZONE)
-> {"steps":[
  {"arm":"right","skill":"pick","object_color":"red","target_zone":null,"target_object":null,"slot":null,"expected_state":"the right gripper holds the red cube lifted above the table"},
  {"arm":"right","skill":"place_on","object_color":"red","target_zone":"right","target_object":"green","slot":null,"expected_state":"the red cube rests squarely on top of the green cube in the right zone and the right gripper is open and clear"}
]}

2) Instruction: "Sort the red and yellow cubes into the left zone, and the green and blue cubes into the right zone." (4 cubes in middle)
-> {"steps":[
  {"arm":"right","skill":"pick","object_color":"green","target_zone":null,"target_object":null,"slot":null,"expected_state":"the right gripper holds the green cube lifted above the table"},
  {"arm":"right","skill":"place_in_zone","object_color":"green","target_zone":"right","target_object":null,"slot":"front","expected_state":"the green cube rests inside the right zone and the right gripper is open and clear"},
  {"arm":"right","skill":"pick","object_color":"blue","target_zone":null,"target_object":null,"slot":null,"expected_state":"the right gripper holds the blue cube lifted above the table"},
  {"arm":"right","skill":"place_in_zone","object_color":"blue","target_zone":"right","target_object":null,"slot":"back","expected_state":"the blue cube rests inside the right zone and the right gripper is open and clear"},
  {"arm":"left","skill":"pick","object_color":"red","target_zone":null,"target_object":null,"slot":null,"expected_state":"the left gripper holds the red cube lifted above the table"},
  {"arm":"left","skill":"place_in_zone","object_color":"red","target_zone":"left","target_object":null,"slot":"front","expected_state":"the red cube rests inside the left zone and the left gripper is open and clear"},
  {"arm":"left","skill":"pick","object_color":"yellow","target_zone":null,"target_object":null,"slot":null,"expected_state":"the left gripper holds the yellow cube lifted above the table"},
  {"arm":"left","skill":"place_in_zone","object_color":"yellow","target_zone":"left","target_object":null,"slot":"back","expected_state":"the yellow cube rests inside the left zone and the left gripper is open and clear"}
]}

3) Instruction: "In the left zone, stack the red cube on the green cube; in the right zone, stack the blue cube on the yellow cube." (4 cubes in middle)
-> {"steps":[
  {"arm":"right","skill":"pick","object_color":"yellow","target_zone":null,"target_object":null,"slot":null,"expected_state":"the right gripper holds the yellow cube lifted above the table"},
  {"arm":"right","skill":"place_in_zone","object_color":"yellow","target_zone":"right","target_object":null,"slot":"center","expected_state":"the yellow cube rests inside the right zone and the right gripper is open and clear"},
  {"arm":"right","skill":"pick","object_color":"blue","target_zone":null,"target_object":null,"slot":null,"expected_state":"the right gripper holds the blue cube lifted above the table"},
  {"arm":"right","skill":"place_on","object_color":"blue","target_zone":"right","target_object":"yellow","slot":null,"expected_state":"the blue cube rests squarely on top of the yellow cube in the right zone and the right gripper is open and clear"},
  {"arm":"left","skill":"pick","object_color":"green","target_zone":null,"target_object":null,"slot":null,"expected_state":"the left gripper holds the green cube lifted above the table"},
  {"arm":"left","skill":"place_in_zone","object_color":"green","target_zone":"left","target_object":null,"slot":"center","expected_state":"the green cube rests inside the left zone and the left gripper is open and clear"},
  {"arm":"left","skill":"pick","object_color":"red","target_zone":null,"target_object":null,"slot":null,"expected_state":"the left gripper holds the red cube lifted above the table"},
  {"arm":"left","skill":"place_on","object_color":"red","target_zone":"left","target_object":"green","slot":null,"expected_state":"the red cube rests squarely on top of the green cube in the left zone and the left gripper is open and clear"}
]}

OUTPUT FORMAT:
Return ONLY valid JSON with key `"steps"` matching the schema above."""


def _parse_steps(payload: Any) -> list[SubgoalStep]:
    if isinstance(payload, dict):
        raw_steps = payload.get("steps") or payload.get("plan") or []
    elif isinstance(payload, list):
        raw_steps = payload
    else:
        raise ValueError(f"Unexpected planner JSON type: {type(payload)}")

    steps: list[SubgoalStep] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            continue
        steps.append(
            SubgoalStep(
                step_id=idx,
                arm=item.get("arm", "right"),
                skill=item.get("skill", "pick"),
                object_color=item.get("object_color", item.get("object", "red")),
                target_zone=item.get("target_zone", item.get("zone")),
                target_object=item.get("target_object", item.get("base_object")),
                slot=item.get("slot"),
                expected_state=item.get("expected_state", ""),
            )
        )
    if not steps:
        raise ValueError(f"Planner produced zero valid steps: {payload!r}")
    return steps


class VLMPlanner:
    """High-level VLM task planner & closed-loop replanner."""

    def __init__(self, client: ParateraVLMClient, annotate_zones: bool = True) -> None:
        self.client = client
        self.annotate_zones = annotate_zones

    def _prepare_front(self, front_rgb: np.ndarray, annotate: bool | None = None) -> np.ndarray:
        use_ann = self.annotate_zones if annotate is None else annotate
        return annotate_front_view(front_rgb) if use_ann else np.asarray(front_rgb, dtype=np.uint8)

    def plan(
        self,
        front_rgb: np.ndarray,
        instruction: str,
        annotate: bool | None = None,
        model_override: str | None = None,
    ) -> TaskPlan:
        """Generate an ordered list of verifiable atomic subgoals from initial front image + prompt."""
        img = self._prepare_front(front_rgb, annotate=annotate)
        user_text = (
            f"Instruction: {instruction}\n"
            "Inspect the current tabletop image carefully and produce the complete JSON sequence "
            "of atomic steps needed to satisfy the instruction."
        )
        payload, model_used, dt, raw = self.client.chat_vision_json(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_text=user_text,
            images=[("Front overhead camera:", img)],
            max_tokens=1500,
            temperature=0.0,
            model_override=model_override,
        )
        steps = _parse_steps(payload)
        return TaskPlan(
            instruction=instruction,
            steps=steps,
            model_used=model_used,
            latency_s=dt,
            raw_response=raw,
        )

    def replan(
        self,
        front_rgb: np.ndarray,
        instruction: str,
        completed_steps: Sequence[SubgoalStep],
        failed_step: SubgoalStep,
        failure_reason: str,
        annotate: bool | None = None,
        model_override: str | None = None,
    ) -> TaskPlan:
        """Re-plan remaining steps after a subgoal verification failure or dropped object."""
        img = self._prepare_front(front_rgb, annotate=annotate)
        done_desc = (
            "\n".join(f"- DONE: {s.subtask_prompt}" for s in completed_steps)
            if completed_steps
            else "- (none completed yet)"
        )
        user_text = (
            f"Original instruction: {instruction}\n"
            f"Previously completed steps:\n{done_desc}\n"
            f"Failed step: {failed_step.subtask_prompt}\n"
            f"Observed failure reason: {failure_reason}\n"
            "Look at the CURRENT tabletop image (some cubes may already be in their target zones, "
            "and a dropped cube may have landed back on the table or inside a zone). "
            "Output ONLY the REMAINING JSON steps needed from the current visual state to complete "
            "the full instruction."
        )
        payload, model_used, dt, raw = self.client.chat_vision_json(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_text=user_text,
            images=[("Current front overhead camera:", img)],
            max_tokens=1500,
            temperature=0.0,
            model_override=model_override,
        )
        steps = _parse_steps(payload)
        return TaskPlan(
            instruction=instruction,
            steps=steps,
            model_used=model_used,
            latency_s=dt,
            raw_response=raw,
        )
