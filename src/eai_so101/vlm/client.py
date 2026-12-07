"""Paratera OpenAI-compatible VLM client with DeepSeek-V4-Flash probing, fallback, and telemetry."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Sequence

import cv2
import httpx
import numpy as np


DEFAULT_BASE_URL = "https://llmapi.paratera.com/v1"
DEFAULT_PREFERRED_MODEL = "DeepSeek-V4-Flash"
DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = (
    "DeepSeek-V4-Flash",
    "GLM-4.5V",
    "Qwen3.5-Plus",
    "GLM-4V-Flash",
    "Qwen3.6-Plus",
)


def read_api_key_file(path: str | Path) -> str:
    """Read the active API key from a text file, ignoring blank lines and `#` comments."""
    lines = [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return lines[-1] if lines else ""


def resolve_paratera_api_key(explicit_key: str | None = None) -> str:
    """Locate Paratera API key from explicit arg, env var, or known local secret paths."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_name in ("PARA_API_KEY", "PARATERA_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    candidates = [
        Path("/root/paratera_key"),
        Path("/root/.para_api_key"),
        Path.home() / ".para_api_key",
        Path.home() / ".ssh" / "para_api_key",
        Path(r"C:\Users\Administrator\.ssh\para_api_key"),
    ]
    for p in candidates:
        try:
            if p.is_file():
                txt = read_api_key_file(p)
                if txt:
                    return txt
        except OSError:
            continue
    raise RuntimeError(
        "Paratera API key not found. Set PARA_API_KEY or place key at /root/.para_api_key "
        "or ~/.ssh/para_api_key."
    )


def encode_rgb_jpeg_b64(rgb: np.ndarray, max_side: int = 480, quality: int = 85) -> str:
    """Resize RGB image if larger than `max_side` and encode as base64 data URI."""
    img = np.asarray(rgb, dtype=np.uint8)
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image for VLM request.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_json_payload(text: str) -> dict[str, Any] | list[Any]:
    """Robustly parse JSON object/array from VLM response text."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty VLM response text")

    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if fence_match:
        raw = fence_match.group(1).strip()

    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Find outermost {...} or [...]
    obj_start = raw.find("{")
    arr_start = raw.find("[")
    if obj_start == -1 and arr_start == -1:
        raise ValueError(f"No JSON delimiters found in VLM output: {raw[:200]!r}")

    if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
        start, open_ch, close_ch = obj_start, "{", "}"
    else:
        start, open_ch, close_ch = arr_start, "[", "]"

    depth = 0
    in_str = False
    esc = False
    end = -1
    for i in range(start, len(raw)):
        ch = raw[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

    candidate = raw[start:end] if end != -1 else raw[start:]
    candidate_clean = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        return json.loads(candidate_clean)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(candidate_clean)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
        raise ValueError(f"Could not parse JSON from VLM response: {candidate[:240]!r}")


def _model_extra_params(model: str) -> dict[str, Any]:
    """Low-latency non-thinking parameters per Paratera model family."""
    m = model.lower()
    if m.startswith("qwen3.5") or m.startswith("qwen3.6") or "qwen3" in m:
        return {"enable_thinking": False}
    if m.startswith("glm-4.5v") or m.startswith("glm-4.6v"):
        return {"thinking": {"type": "disabled"}}
    return {}


@dataclass
class VLMTelemetry:
    """Aggregated call metrics for benchmarking & API cost tracking."""

    preferred_model: str = DEFAULT_PREFERRED_MODEL
    active_model: str = DEFAULT_PREFERRED_MODEL
    total_calls: int = 0
    failed_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    latencies_s: list[float] = field(default_factory=list)
    probe_history: list[dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self.total_calls = 0
        self.failed_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.latencies_s.clear()

    def summary(self) -> dict[str, Any]:
        lats = self.latencies_s
        return {
            "preferred_model": self.preferred_model,
            "active_model": self.active_model,
            "total_calls": self.total_calls,
            "failed_calls": self.failed_calls,
            "mean_latency_s": round(sum(lats) / len(lats), 3) if lats else 0.0,
            "p95_latency_s": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "probe_history": list(self.probe_history),
        }


class ParateraVLMClient:
    """OpenAI-compatible multimodal client with automatic model probing and fallback."""

    def __init__(
        self,
        preferred_model: str = DEFAULT_PREFERRED_MODEL,
        fallback_chain: Sequence[str] = DEFAULT_FALLBACK_CHAIN,
        allow_fallback: bool = True,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        timeout_s: float = 25.0,
        max_image_side: int = 480,
        jpeg_quality: int = 85,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = resolve_paratera_api_key(api_key)
        self.preferred_model = preferred_model
        chain = [preferred_model] + [m for m in fallback_chain if m != preferred_model]
        self.fallback_chain = tuple(chain) if allow_fallback else (preferred_model,)
        self.allow_fallback = allow_fallback
        self.timeout_s = timeout_s
        self.max_image_side = max_image_side
        self.jpeg_quality = jpeg_quality
        self.telemetry = VLMTelemetry(
            preferred_model=preferred_model,
            active_model=preferred_model,
        )
        self._http = httpx.Client(
            timeout=timeout_s,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        self._lock = threading.Lock()
        self._probed_models: set[str] = set()

    def close(self) -> None:
        self._http.close()

    def reset_telemetry(self) -> None:
        self.telemetry.reset()

    def _post_chat(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            **_model_extra_params(model),
        }
        resp = self._http.post(f"{self.base_url}/chat/completions", json=payload)
        if resp.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {resp.status_code} for model={model}: {resp.text[:260]}",
                request=resp.request,
                response=resp,
            )
        return resp.json()

    def chat_vision(
        self,
        system_prompt: str,
        user_text: str,
        images: Sequence[tuple[str, np.ndarray]] | Sequence[np.ndarray],
        max_tokens: int = 512,
        temperature: float = 0.0,
        model_override: str | None = None,
    ) -> tuple[str, str, float]:
        """Send multimodal chat completion request.

        Args:
            images: Either raw RGB arrays or `(caption, rgb_array)` pairs.

        Returns:
            `(response_text, model_used, latency_s)`
        """
        content: list[dict[str, Any]] = []
        for item in images:
            if isinstance(item, tuple) and len(item) == 2:
                caption, rgb = item
                if caption:
                    content.append({"type": "text", "text": str(caption)})
            else:
                rgb = item
            uri = encode_rgb_jpeg_b64(rgb, max_side=self.max_image_side, quality=self.jpeg_quality)
            content.append({"type": "image_url", "image_url": {"url": uri}})
        content.append({"type": "text", "text": user_text})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        if model_override is not None:
            candidates = (model_override,)
        elif self.allow_fallback:
            start_idx = (
                self.fallback_chain.index(self.telemetry.active_model)
                if self.telemetry.active_model in self.fallback_chain
                else 0
            )
            candidates = self.fallback_chain[start_idx:]
        else:
            candidates = (self.preferred_model,)

        last_err: Exception | None = None
        for model in candidates:
            for attempt in range(2):
                t0 = time.perf_counter()
                try:
                    data = self._post_chat(model, messages, max_tokens=max_tokens, temperature=temperature)
                    dt = time.perf_counter() - t0
                    usage = data.get("usage") or {}
                    with self._lock:
                        self.telemetry.total_calls += 1
                        self.telemetry.latencies_s.append(dt)
                        self.telemetry.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                        self.telemetry.total_completion_tokens += int(usage.get("completion_tokens", 0))
                        if model_override is None:
                            self.telemetry.active_model = model
                        if model not in self._probed_models:
                            self._probed_models.add(model)
                            self.telemetry.probe_history.append(
                                {"model": model, "status": "ok", "latency_s": round(dt, 3)}
                            )
                    msg = data["choices"][0]["message"]
                    text = msg.get("content") or ""
                    return text, model, dt
                except httpx.HTTPStatusError as e:
                    dt = time.perf_counter() - t0
                    last_err = e
                    code = e.response.status_code
                    body = e.response.text[:220]
                    is_no_deploy = ("No deployments available" in body) or (code in (400, 404))
                    with self._lock:
                        if model not in self._probed_models:
                            self._probed_models.add(model)
                            self.telemetry.probe_history.append(
                                {
                                    "model": model,
                                    "status": f"http_{code}",
                                    "detail": body,
                                    "latency_s": round(dt, 3),
                                }
                            )
                    if is_no_deploy:
                        # Skip immediately to next fallback model without retrying missing deployment
                        break
                    if code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(0.8)
                        continue
                    break
                except Exception as e:
                    dt = time.perf_counter() - t0
                    last_err = e
                    if attempt == 0:
                        time.sleep(0.5)
                        continue
                    with self._lock:
                        if model not in self._probed_models:
                            self._probed_models.add(model)
                            self.telemetry.probe_history.append(
                                {
                                    "model": model,
                                    "status": "error",
                                    "detail": str(e)[:180],
                                    "latency_s": round(dt, 3),
                                }
                            )
                    break

        with self._lock:
            self.telemetry.failed_calls += 1
        raise RuntimeError(f"All VLM candidate models failed ({candidates}). Last error: {last_err}")

    def chat_vision_json(
        self,
        system_prompt: str,
        user_text: str,
        images: Sequence[tuple[str, np.ndarray]] | Sequence[np.ndarray],
        max_tokens: int = 512,
        temperature: float = 0.0,
        model_override: str | None = None,
    ) -> tuple[dict[str, Any] | list[Any], str, float, str]:
        """Call `chat_vision` and parse JSON output (with one JSON-repair retry on format errors)."""
        raw, model_used, dt = self.chat_vision(
            system_prompt=system_prompt,
            user_text=user_text,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            model_override=model_override,
        )
        try:
            parsed = extract_json_payload(raw)
            return parsed, model_used, dt, raw
        except ValueError:
            repair_text = (
                user_text
                + "\nIMPORTANT: Return ONLY valid JSON matching the schema. Do not include commentary."
            )
            raw2, model_used2, dt2 = self.chat_vision(
                system_prompt=system_prompt,
                user_text=repair_text,
                images=images,
                max_tokens=max_tokens,
                temperature=0.0,
                model_override=model_used,
            )
            parsed2 = extract_json_payload(raw2)
            return parsed2, model_used2, dt + dt2, raw2
