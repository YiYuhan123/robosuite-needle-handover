#!/usr/bin/env python3
"""Extract ForceP2 + RL handover keyframes and contact sheets for FINAL_REPORT.md.

Reads the already-rendered MP4 videos under ``out/`` and generates:
1. ``demo/media/forceps_rl_wide_sheet.png``     (2x3 wide-angle sequence)
2. ``demo/media/forceps_rl_closeup_sheet.png``  (2x3 close-up needle sequence)
3. ``demo/media/forceps_rl_handover.png``       (1x2 close-up + wide dual-grasp snapshot)

Usage:
    cd /home/tiger/Documents/robosuite
    .venv/bin/python scripts/make_report_figures.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WIDE_VIDEO = ROOT / "out" / "curved_needle_real_forceps_rl_wide_opposed_seed0.mp4"
CLOSE_VIDEO = ROOT / "out" / "curved_needle_real_forceps_rl_opposed_seed0.mp4"
MEDIA_DIR = ROOT / "demo" / "media"

# Timestamps (seconds) aligned to the 36 s ForceP2 + RL handover videos:
# descend/grasp0 -> lift0/present -> RL approach -> both-grasp -> release0 -> lift1
STAGE_TIMES = [
    (9.5, "1. Arm0 Grasp"),
    (16.0, "2. Lift & Present"),
    (26.0, "3. RL Approach"),
    (31.0, "4. Dual ForceP2 Hold"),
    (33.0, "5. Arm0 Release"),
    (35.5, "6. Arm1 Lift"),
]


def _read_frames_at_times(video_path: Path, times_sec: Iterable[float]) -> list[np.ndarray]:
    """Read RGB frames closest to each timestamp (in seconds)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    reader = imageio.get_reader(str(video_path), "ffmpeg")
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps") or 20.0)
        n_frames = reader.count_frames()
        frames = []
        for t in times_sec:
            idx = int(round(t * fps))
            idx = max(0, min(n_frames - 1, idx))
            frames.append(reader.get_data(idx))
        return frames
    finally:
        reader.close()


def _annotate(img: Image.Image, text: str) -> Image.Image:
    """Draw a compact dark banner with white label at the top-left of a tile."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    pad_x, pad_y = 10, 6
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([0, 0, tw + 2 * pad_x, th + 2 * pad_y], fill=(20, 24, 30))
    draw.text((pad_x, pad_y), text, fill=(245, 245, 245), font=font)
    return out


def make_grid(frames: list[np.ndarray], labels: list[str], cols: int = 3, tile_w: int = 640) -> Image.Image:
    """Arrange labeled frames into a tight grid image."""
    tiles = []
    for arr, label in zip(frames, labels):
        im = Image.fromarray(arr)
        tile_h = int(round(im.height * (tile_w / im.width)))
        im = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        tiles.append(_annotate(im, label))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    canvas = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas.paste(tile, (c * tw, r * th))
    return canvas


def main():
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    times = [t for t, _ in STAGE_TIMES]
    labels = [lbl for _, lbl in STAGE_TIMES]

    wide_frames = _read_frames_at_times(WIDE_VIDEO, times)
    wide_sheet = make_grid(wide_frames, labels, cols=3, tile_w=640)
    wide_out = MEDIA_DIR / "forceps_rl_wide_sheet.png"
    wide_sheet.save(wide_out)
    print(f"Saved {wide_out}")

    close_frames = _read_frames_at_times(CLOSE_VIDEO, times)
    close_sheet = make_grid(close_frames, labels, cols=3, tile_w=640)
    close_out = MEDIA_DIR / "forceps_rl_closeup_sheet.png"
    close_sheet.save(close_out)
    print(f"Saved {close_out}")

    # Side-by-side dual-ForceP2 handover snapshot (t = 30.5 s: both jaws holding needle)
    handover_frames = [
        _read_frames_at_times(CLOSE_VIDEO, [30.5])[0],
        _read_frames_at_times(WIDE_VIDEO, [30.5])[0],
    ]
    handover_img = make_grid(
        handover_frames,
        ["Close-up: Dual ForceP2 Pinch (24 mm / 0.30 mm Needle)", "Wide View: Lifted Bases & 0.60 m Shafts"],
        cols=2,
        tile_w=640,
    )
    handover_out = MEDIA_DIR / "forceps_rl_handover.png"
    handover_img.save(handover_out)
    print(f"Saved {handover_out}")


if __name__ == "__main__":
    main()
