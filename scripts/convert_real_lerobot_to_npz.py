"""Convert official LeRobot v3.0 real SO-101 datasets (lift, stack, sort) to JPEG-packed .npz cache."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import tyro

from eai_so101.data.io import save_episode_npz


def _decode_mp4_frames(mp4_path: Path, width: int = 640, height: int = 480) -> np.ndarray:
    """Decode all RGB24 frames from an AV1/H264 MP4 using ffmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n_frames = len(raw) // (height * width * 3)
    return raw[: n_frames * height * width * 3].reshape(n_frames, height, width, 3)


def _convert_task(real_root: Path, out_root: Path, task: str, jpeg_quality: int = 92) -> dict[str, Any]:
    t0 = time.time()
    tdir = real_root / task
    out_dir = out_root / task
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((tdir / "meta/info.json").read_text(encoding="utf-8"))
    fps = int(info.get("fps", 30))
    tasks_tbl = pq.read_table(tdir / "meta/tasks.parquet").to_pydict()
    task_prompts = tasks_tbl.get("__index_level_0__", [f"{task} task"])
    default_prompt = str(task_prompts[0])

    # Load all episode metadata rows
    ep_meta_rows: list[dict[str, Any]] = []
    for ef in sorted((tdir / "meta/episodes").rglob("*.parquet")):
        etbl = pq.read_table(ef)
        n = etbl.num_rows
        cols = etbl.column_names
        for i in range(n):
            ep_meta_rows.append({c: etbl[c][i].as_py() for c in cols})
    ep_meta_rows.sort(key=lambda r: int(r["episode_index"]))

    # Load all parquet data files indexed by (chunk_index, file_index)
    data_cache: dict[tuple[int, int], dict[str, Any]] = {}
    for df in sorted((tdir / "data").rglob("*.parquet")):
        chunk_idx = int(df.parent.name.split("-")[-1])
        file_idx = int(df.stem.split("-")[-1])
        dtbl = pq.read_table(df)
        ep_ids = np.asarray(dtbl["episode_index"].to_pylist(), dtype=np.int64)
        states = np.asarray(dtbl["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(dtbl["action"].to_pylist(), dtype=np.float32)
        data_cache[(chunk_idx, file_idx)] = {"ep_ids": ep_ids, "state": states, "action": actions}

    # Determine camera keys
    vid_root = tdir / "videos"
    cam_keys = sorted([d.name for d in vid_root.iterdir() if d.is_dir()])
    # Group episodes by video file so we decode each MP4 exactly once
    vid_cache: dict[tuple[str, int, int], np.ndarray] = {}

    def _get_vid(cam_key: str, c_idx: int, f_idx: int) -> np.ndarray:
        key = (cam_key, c_idx, f_idx)
        if key not in vid_cache:
            mp4 = vid_root / cam_key / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.mp4"
            vid_cache[key] = _decode_mp4_frames(mp4, 640, 480)
        return vid_cache[key]

    manifest_eps: list[dict[str, Any]] = []
    # Track cumulative frame cursor per (cam_key, chunk, file)
    vid_cursor: dict[tuple[str, int, int], int] = {}

    for row in ep_meta_rows:
        ep_idx = int(row["episode_index"])
        ep_len = int(row["length"])
        dc = int(row["data/chunk_index"])
        df = int(row["data/file_index"])
        d_blk = data_cache[(dc, df)]
        mask = d_blk["ep_ids"] == ep_idx
        st = d_blk["state"][mask]
        ac = d_blk["action"][mask]
        assert len(st) == ep_len, f"{task} ep {ep_idx}: state len {len(st)} != {ep_len}"

        prompt = str(row["tasks"][0]) if row.get("tasks") else default_prompt
        mode = "dual_arm" if ac.shape[1] == 12 else "single_arm"
        if mode == "dual_arm":
            left_arm = st[:, :6]
            right_arm = st[:, 6:12]
        else:
            left_arm = np.zeros((ep_len, 6), dtype=np.float32)
            right_arm = st[:, :6]

        payload: dict[str, Any] = {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "action": ac,
            "subtask": np.asarray([prompt] * ep_len),
            "arm": np.asarray(["dual" if mode == "dual_arm" else "right"] * ep_len),
            "prompt": np.asarray(prompt),
            "fps": np.asarray(fps, dtype=np.int64),
            "episode_index": np.asarray(ep_idx, dtype=np.int64),
        }

        for ck in cam_keys:
            vc = int(row[f"videos/{ck}/chunk_index"])
            vf = int(row[f"videos/{ck}/file_index"])
            frames = _get_vid(ck, vc, vf)
            vkey = (ck, vc, vf)
            cur = vid_cursor.get(vkey, 0)
            t_from = float(row.get(f"videos/{ck}/from_timestamp", cur / fps))
            s_idx = int(round(t_from * fps))
            # Prefer timestamp-aligned slice if valid, else sequential cursor
            if s_idx + ep_len <= len(frames):
                ep_frames = frames[s_idx : s_idx + ep_len]
                vid_cursor[vkey] = s_idx + ep_len
            else:
                ep_frames = frames[cur : cur + ep_len]
                vid_cursor[vkey] = cur + ep_len
            assert len(ep_frames) == ep_len, f"{task} ep {ep_idx} {ck}: frames {len(ep_frames)} != {ep_len}"
            short_cam = ck.split(".")[-1]  # front, wrist, left_wrist, right_wrist
            payload[f"image_{short_cam}"] = ep_frames

        ep_file = out_dir / f"episode_{ep_idx:04d}.npz"
        save_episode_npz(ep_file, payload, jpeg_quality=jpeg_quality)
        manifest_eps.append({"episode_idx": ep_idx, "num_steps": ep_len, "prompt": prompt, "file": ep_file.name})

    # Free decoded video RAM before next task
    vid_cache.clear()
    elapsed = time.time() - t0
    summary = {
        "task": task,
        "mode": "dual_arm" if task == "sort" else "single_arm",
        "fps": fps,
        "num_episodes": len(manifest_eps),
        "total_frames": sum(e["num_steps"] for e in manifest_eps),
        "prompt": default_prompt,
        "elapsed_sec": round(elapsed, 2),
        "episodes": manifest_eps,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[REAL->{task.upper():5s}] converted {len(manifest_eps)} eps ({summary['total_frames']} frames) in {elapsed:.1f}s -> {out_dir}", flush=True)
    return summary


def main(
    real_root: str = "data/real_dataset/eai",
    out_root: str = "data/real_trajectories",
    tasks: tuple[str, ...] = ("lift", "stack", "sort"),
    jpeg_quality: int = 92,
) -> None:
    for t in tasks:
        _convert_task(Path(real_root), Path(out_root), t, jpeg_quality=jpeg_quality)


if __name__ == "__main__":
    tyro.cli(main)
