"""Structured subgoal schema and canonical prompt grammar shared between VLM planner and VLA executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ColorName = Literal["red", "green", "blue", "yellow"]
ZoneName = Literal["left", "middle", "right"]
ArmName = Literal["left", "right"]
SkillName = Literal["pick", "place_in_zone", "place_on"]
SlotName = Literal["front", "back", "center"]

VALID_COLORS: tuple[str, ...] = ("red", "green", "blue", "yellow")
VALID_ZONES: tuple[str, ...] = ("left", "middle", "right")
VALID_ARMS: tuple[str, ...] = ("left", "right")
VALID_SKILLS: tuple[str, ...] = ("pick", "place_in_zone", "place_on")
VALID_SLOTS: tuple[str, ...] = ("front", "back", "center")


def canonical_subtask_prompt(
    arm: str,
    skill: str,
    object_color: str,
    target_zone: str | None = None,
    target_object: str | None = None,
    slot: str | None = None,
) -> str:
    """Build exact atomic prompt string used across scripted labels, VLM plans, and VLA training."""
    arm = arm.lower().strip()
    skill = skill.lower().strip()
    obj = object_color.lower().strip()
    if skill == "pick":
        return f"{arm} arm: pick the {obj} cube"
    if skill == "place_in_zone":
        zone = (target_zone or arm).lower().strip()
        if slot in ("front", "back"):
            return f"{arm} arm: place the {obj} cube in the {zone} zone ({slot})"
        return f"{arm} arm: place the {obj} cube in the {zone} zone"
    if skill == "place_on":
        tgt = (target_object or "green").lower().strip().replace("_cube", "")
        return f"{arm} arm: place the {obj} cube on the {tgt} cube"
    raise ValueError(f"Unsupported skill: {skill}")


def canonical_expected_state(
    arm: str,
    skill: str,
    object_color: str,
    target_zone: str | None = None,
    target_object: str | None = None,
) -> str:
    """Build verifiable yes/no state description for VLM subgoal monitoring."""
    arm = arm.lower().strip()
    skill = skill.lower().strip()
    obj = object_color.lower().strip()
    if skill == "pick":
        return f"the {arm} gripper holds the {obj} cube lifted above the table"
    if skill == "place_in_zone":
        zone = (target_zone or arm).lower().strip()
        return f"the {obj} cube rests inside the {zone} zone and the {arm} gripper is open and clear"
    if skill == "place_on":
        tgt = (target_object or "green").lower().strip().replace("_cube", "")
        zone_txt = f" in the {target_zone} zone" if target_zone else ""
        return (
            f"the {obj} cube rests squarely on top of the {tgt} cube{zone_txt} "
            f"and the {arm} gripper is open and clear"
        )
    raise ValueError(f"Unsupported skill: {skill}")


@dataclass
class SubgoalStep:
    """Single atomic verifiable subgoal produced by the VLM planner."""

    step_id: int
    arm: str
    skill: str
    object_color: str
    target_zone: str | None = None
    target_object: str | None = None
    slot: str | None = None
    expected_state: str = ""
    subtask_prompt: str = ""

    def __post_init__(self) -> None:
        self.arm = str(self.arm).lower().strip()
        if self.arm not in VALID_ARMS:
            self.arm = "left" if self.target_zone == "left" else "right"
        self.skill = str(self.skill).lower().strip()
        if self.skill not in VALID_SKILLS:
            if self.target_object:
                self.skill = "place_on"
            elif self.target_zone:
                self.skill = "place_in_zone"
            else:
                self.skill = "pick"
        self.object_color = str(self.object_color).lower().strip().replace("_cube", "")
        if self.object_color not in VALID_COLORS:
            for c in VALID_COLORS:
                if c in self.object_color:
                    self.object_color = c
                    break
        if self.target_zone is not None:
            tz = str(self.target_zone).lower().strip()
            self.target_zone = tz if tz in VALID_ZONES else None
        if self.target_object is not None:
            to = str(self.target_object).lower().strip().replace("_cube", "")
            for c in VALID_COLORS:
                if c in to:
                    to = c
                    break
            self.target_object = to if to in VALID_COLORS else None
        if self.slot is not None:
            sl = str(self.slot).lower().strip()
            self.slot = sl if sl in VALID_SLOTS else None

        # Enforce kinematic arm-zone assignment for dual-arm reachability
        if self.skill in ("place_in_zone", "place_on") and self.target_zone in ("left", "right"):
            self.arm = self.target_zone

        self.subtask_prompt = canonical_subtask_prompt(
            arm=self.arm,
            skill=self.skill,
            object_color=self.object_color,
            target_zone=self.target_zone,
            target_object=self.target_object,
            slot=self.slot,
        )
        if not self.expected_state:
            self.expected_state = canonical_expected_state(
                arm=self.arm,
                skill=self.skill,
                object_color=self.object_color,
                target_zone=self.target_zone,
                target_object=self.target_object,
            )

    @property
    def target_cube_name(self) -> str:
        return f"{self.object_color}_cube"

    @property
    def base_cube_name(self) -> str | None:
        return f"{self.target_object}_cube" if self.target_object else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "arm": self.arm,
            "skill": self.skill,
            "object_color": self.object_color,
            "target_zone": self.target_zone,
            "target_object": self.target_object,
            "slot": self.slot,
            "subtask_prompt": self.subtask_prompt,
            "expected_state": self.expected_state,
        }


@dataclass
class TaskPlan:
    """Ordered sequence of verifiable subgoal steps."""

    instruction: str
    steps: list[SubgoalStep]
    model_used: str = ""
    latency_s: float = 0.0
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "model_used": self.model_used,
            "latency_s": round(self.latency_s, 3),
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class VerificationResult:
    """Structured outcome from the VLM subgoal verifier."""

    satisfied: bool
    confidence: float = 0.0
    failure_mode: str = "none"
    reason: str = ""
    latency_s: float = 0.0
    model_used: str = ""
    raw_text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "satisfied": self.satisfied,
            "confidence": float(self.confidence),
            "failure_mode": self.failure_mode,
            "reason": self.reason,
            "latency_s": round(self.latency_s, 3),
            "model_used": self.model_used,
        }
