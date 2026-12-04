"""Core protocol and data structures for pluggable physical robot skills."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

SkillStatus = Literal["ok", "failed", "timeout", "precondition_failed"]


@dataclass(frozen=True)
class SkillSpec:
    """Declarative tool specification exposed to the VLM Agent (OpenAI tool-calling compatible)."""

    name: str
    description: str
    parameters: dict[str, Any]
    default_timeout_steps: int = 100

    def to_openai_tool(self) -> dict[str, Any]:
        """Export as a standard OpenAI/Paratera `tools` function schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_prompt_line(self) -> str:
        props = self.parameters.get("properties", {})
        req = set(self.parameters.get("required", []))
        sig = ", ".join(
            f"{k}{'' if k in req else '?'}: {v.get('type', 'any')}"
            for k, v in props.items()
        )
        return f"- `{self.name}({sig})`: {self.description}"


@dataclass
class SkillCall:
    """Concrete invocation of a registered physical skill."""

    name: str
    arm: str = "right"
    target_xy: tuple[float, float] | None = None
    prompt: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arm": self.arm,
            "target_xy": [round(self.target_xy[0], 4), round(self.target_xy[1], 4)] if self.target_xy else None,
            "prompt": self.prompt,
            "params": self.params,
        }


@dataclass
class SkillResult:
    """Structured Tool Observation returned to the VLM Agent after a skill finishes or fails."""

    call: SkillCall
    status: SkillStatus
    steps_used: int = 0
    trigger_event: str | None = None
    verified: bool = False
    failure_mode: str = "none"
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.verified

    def to_dict(self) -> dict[str, Any]:
        return {
            "call": self.call.to_dict(),
            "status": self.status,
            "steps_used": self.steps_used,
            "trigger_event": self.trigger_event,
            "verified": self.verified,
            "failure_mode": self.failure_mode,
            "reason": self.reason,
        }


class PhysicalSkill(ABC):
    """Abstract base class for a modular, spatially parameterized physical robot skill.

    Every new skill (e.g. `pick`, `place`, `stack`, `push_to_center`, `handoff`, `retract`)
    implements this interface and registers itself with `SkillRegistry`.
    """

    @property
    @abstractmethod
    def spec(self) -> SkillSpec:
        """Return declarative name, description, and JSON-Schema parameters for the VLM."""

    @property
    def name(self) -> str:
        return self.spec.name

    def check_preconditions(self, call: SkillCall, obs: dict[str, Any]) -> tuple[bool, str]:
        """Optional fast kinematic/workspace guard run before executing the skill.

        Returns `(is_valid, reason_if_invalid)`. Catching unreachable targets at t=0
        prevents wasting hundreds of steps on futile retries.
        """
        return True, ""

    def reset(self) -> None:
        """Reset episode-level internal state (e.g. chunk caches)."""

    def start(self, call: SkillCall, obs: dict[str, Any]) -> None:
        """Prepare skill state for a new `SkillCall` invocation."""

    def clear_cache(self) -> None:
        """Clear any cached action chunks."""

    @abstractmethod
    def step(self, obs: dict[str, Any]) -> np.ndarray:
        """Return a single 20 Hz target joint action `(12,)` (or `(6,)`) float32."""

    def get_action(self, obs: dict[str, Any], horizon: int = 16) -> np.ndarray:
        """Return a `(horizon, action_dim)` float32 action chunk for `dummy_eval.py`."""
        act = self.step(obs)
        return np.repeat(act[None, :], horizon, axis=0).astype(np.float32)

    def check_local_done(self, obs: dict[str, Any], steps_in_skill: int) -> str | None:
        """Optional deterministic completion trigger (e.g., for `retract` or fixed-step tools).

        Return a non-None event string if the skill finished locally without needing VLM
        verification; return `None` to defer completion detection to `EventTriggeredMonitor`.
        """
        return None
