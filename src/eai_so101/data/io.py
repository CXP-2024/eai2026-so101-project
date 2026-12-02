"""Fast pickle-free trajectory I/O supporting both legacy raw-uint8 and JPEG-packed `.npz` episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _encode_rgb_seq_to_jpg(frames: np.ndarray, quality: int = 92) -> tuple[np.ndarray, np.ndarray]:
    """Pack a `(T, H, W, 3)` uint8 RGB sequence into flat JPEG bytes + `(T+1,)` offsets."""
    chunks: list[np.ndarray] = []
    offsets = np.zeros(len(frames) + 1, dtype=np.int64)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    cursor = 0
    for i, rgb in enumerate(frames):
        bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, params)
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode frame {i}")
        flat = buf.reshape(-1)
        chunks.append(flat)
        cursor += int(flat.size)
        offsets[i + 1] = cursor
    packed = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    return packed, offsets


def save_episode_npz(
    path: str | Path,
    payload: dict[str, Any],
    jpeg_quality: int = 92,
) -> Path:
    """Save episode dictionary to `.npz`, optionally JPEG-packing `image_*` arrays without pickle."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    has_images = False

    for k, v in payload.items():
        arr = np.asarray(v)
        if k.startswith("image_") and arr.ndim == 4 and arr.shape[-1] == 3 and jpeg_quality > 0:
            has_images = True
            packed, offsets = _encode_rgb_seq_to_jpg(arr, quality=jpeg_quality)
            out[f"{k}_jpg_bytes"] = packed
            out[f"{k}_jpg_offsets"] = offsets
        else:
            out[k] = arr

    if has_images and jpeg_quality > 0:
        out["image_encoding"] = np.asarray("jpeg")
        np.savez(out_path, **out)
    else:
        np.savez_compressed(out_path, **out)
    return out_path


def available_image_views(npz_obj: Any) -> list[str]:
    """Return image view names (`front`, `wrist`, `left_wrist`, `right_wrist`) present in an npz."""
    views: list[str] = []
    keys = list(npz_obj.files)
    for k in keys:
        if k.startswith("image_") and k.endswith("_jpg_bytes"):
            views.append(k[len("image_") : -len("_jpg_bytes")])
        elif k.startswith("image_") and not k.endswith("_jpg_offsets") and k != "image_encoding":
            view = k[len("image_") :]
            if f"image_{view}_jpg_bytes" not in keys:
                views.append(view)
    return sorted(set(views))


def decode_episode_frame(npz_obj: Any, view: str, index: int) -> np.ndarray:
    """Decode single `(H, W, 3)` uint8 RGB frame `index` for camera `view`."""
    jpg_key = f"image_{view}_jpg_bytes"
    off_key = f"image_{view}_jpg_offsets"
    if jpg_key in npz_obj and off_key in npz_obj:
        offsets = npz_obj[off_key]
        start, end = int(offsets[index]), int(offsets[index + 1])
        buf = npz_obj[jpg_key][start:end]
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode JPEG frame {index} for view '{view}'")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raw_key = f"image_{view}"
    if raw_key in npz_obj:
        return np.asarray(npz_obj[raw_key][index], dtype=np.uint8)
    raise KeyError(f"View '{view}' not found in episode keys: {list(npz_obj.files)}")


def decode_episode_frames(npz_obj: Any, view: str) -> np.ndarray:
    """Decode all frames `(T, H, W, 3)` uint8 RGB for camera `view`."""
    jpg_key = f"image_{view}_jpg_bytes"
    off_key = f"image_{view}_jpg_offsets"
    if jpg_key in npz_obj and off_key in npz_obj:
        buf = npz_obj[jpg_key]
        offsets = npz_obj[off_key]
        T = int(len(offsets) - 1)
        frames = [
            cv2.cvtColor(cv2.imdecode(buf[int(offsets[t]) : int(offsets[t + 1])], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for t in range(T)
        ]
        return np.stack(frames, axis=0) if frames else np.zeros((0, 480, 640, 3), dtype=np.uint8)
    raw_key = f"image_{view}"
    if raw_key in npz_obj:
        return np.asarray(npz_obj[raw_key], dtype=np.uint8)
    raise KeyError(f"View '{view}' not found in episode keys: {list(npz_obj.files)}")


def episode_num_steps(npz_obj: Any) -> int:
    return int(npz_obj["action"].shape[0])


def load_episode_arrays(path: str | Path, decode_images: bool = False) -> dict[str, Any]:
    """Load non-image metadata/arrays (and optionally decoded images) into memory."""
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {}
        for k in data.files:
            if k.startswith("image_"):
                continue
            arr = data[k]
            if arr.ndim == 0:
                out[k] = arr.item()
            else:
                out[k] = arr
        if decode_images:
            for view in available_image_views(data):
                out[f"image_{view}"] = decode_episode_frames(data, view)
        return out
