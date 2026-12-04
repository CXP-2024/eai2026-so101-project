"""Dynamic SkillRegistry for registering, inspecting, and dispatching physical skills."""

from __future__ import annotations

from typing import Iterable

from eai_so101.skills.base import PhysicalSkill, SkillSpec


class SkillRegistry:
    """Central registry mapping skill names to `PhysicalSkill` implementations."""

    def __init__(self, skills: Iterable[PhysicalSkill] = ()) -> None:
        self._skills: dict[str, PhysicalSkill] = {}
        self._aliases: dict[str, str] = {}
        for sk in skills:
            self.register(sk)

    def register(self, skill: PhysicalSkill, aliases: Iterable[str] = ()) -> None:
        """Register a `PhysicalSkill` under its canonical name and optional aliases."""
        name = skill.name.lower().strip()
        self._skills[name] = skill
        for alias in aliases:
            self._aliases[alias.lower().strip()] = name

    def resolve_name(self, name: str) -> str:
        key = name.lower().strip()
        if key in self._skills:
            return key
        if key in self._aliases:
            return self._aliases[key]
        raise KeyError(
            f"Unknown skill {name!r}. Registered skills: {sorted(self._skills.keys())} "
            f"(aliases: {sorted(self._aliases.keys())})"
        )

    def get(self, name: str) -> PhysicalSkill:
        return self._skills[self.resolve_name(name)]

    def has(self, name: str) -> bool:
        key = name.lower().strip()
        return key in self._skills or key in self._aliases

    def list_names(self) -> list[str]:
        return list(self._skills.keys())

    def list_specs(self) -> list[SkillSpec]:
        return [sk.spec for sk in self._skills.values()]

    def reset_all(self) -> None:
        for sk in self._skills.values():
            sk.reset()

    def clear_all_caches(self) -> None:
        for sk in self._skills.values():
            sk.clear_cache()

    def to_openai_tools(self) -> list[dict]:
        """Return OpenAI/Paratera-compatible `tools` list for native function calling."""
        return [sk.spec.to_openai_tool() for sk in self._skills.values()]

    def render_prompt_block(self) -> str:
        """Render a concise markdown tool catalog for VLM system prompts."""
        lines = ["AVAILABLE PHYSICAL SKILLS (TOOLS):"]
        for sk in self._skills.values():
            lines.append(sk.spec.to_prompt_line())
        return "\n".join(lines)
