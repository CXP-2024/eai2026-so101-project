"""Encode rollout GIFs into web-friendly MP4 (H.264) + WebM (VP9) loops and a JPEG poster.

Rollout GIFs from the evaluation scripts are 3-27 MB each, which is too heavy for a
project page. This script re-encodes them to ~0.2-2 MB clips that autoplay muted.

Usage (from the repository root):

    python site/scripts/encode_media.py --out site/public/media \
        outputs/eval/act_lift_seed0_ok.gif:track1_lift \
        outputs/eval/act_sort_seed0_ok.gif:track1_sort

Each argument is ``<input.gif>:<output-stem>``. Outputs are
``<stem>.mp4``, ``<stem>.webm`` and ``<stem>.jpg`` (poster, first frame).
Existing outputs are never overwritten unless ``--force`` is given.

ffmpeg is taken from $FFMPEG, then PATH, then the ``imageio-ffmpeg`` wheel.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg() -> str:
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it, set $FFMPEG, or `pip install imageio-ffmpeg`.")


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-2000:])
        raise SystemExit(f"ffmpeg failed: {' '.join(cmd[:6])} ...")


def encode(ffmpeg: str, src: Path, stem: str, out: Path, force: bool, width: int) -> None:
    targets = {ext: out / f"{stem}.{ext}" for ext in ("mp4", "webm", "jpg")}
    if not force and any(p.exists() for p in targets.values()):
        print(f"skip {stem}: output exists (use --force to replace)")
        return
    scale = f"scale='min({width},iw)':-2:flags=lanczos"
    base = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src)]
    run(base + [
        "-vf", f"{scale},format=yuv420p", "-c:v", "libx264", "-preset", "slow",
        "-crf", "24", "-movflags", "+faststart", "-an", str(targets["mp4"]),
    ])
    run(base + [
        "-vf", f"{scale},format=yuv420p", "-c:v", "libvpx-vp9", "-b:v", "0",
        "-crf", "36", "-row-mt", "1", "-an", str(targets["webm"]),
    ])
    run(base + ["-vf", scale, "-frames:v", "1", "-q:v", "3", str(targets["jpg"])])
    sizes = ", ".join(f"{p.suffix[1:]} {p.stat().st_size / 1024:.0f} KB" for p in targets.values())
    print(f"{stem}: {sizes}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+", help="<input.gif>:<output-stem>")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--width", type=int, default=960, help="max output width in px")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.items:
        src_str, _, stem = item.rpartition(":")
        src = Path(src_str)
        if not src.is_file() or not stem:
            raise SystemExit(f"bad item {item!r}: expected <existing.gif>:<stem>")
        encode(ffmpeg, src, stem, args.out, args.force, args.width)


if __name__ == "__main__":
    main()
