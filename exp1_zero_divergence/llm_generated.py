#!/usr/bin/env python3
"""
LLM-generated implementation written solely from spec.txt using a distinct
declarative/dataclass architecture and helper decomposition.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class SceneConfig:
    size: Tuple[int, int] = (720, 720)
    total_frames: int = 75
    origin: Tuple[int, int] = (360, 360)
    amp: int = 210
    freq_x: float = 3.0
    freq_y: float = 2.0
    phase_shift: float = math.pi * 0.5
    grid_step: int = 60
    sample_count: int = 300
    bg_rgb: Tuple[int, int, int] = (16, 22, 34)
    grid_rgb: Tuple[int, int, int] = (34, 46, 68)
    ring_rgb: Tuple[int, int, int] = (64, 92, 132)
    curve_rgb: Tuple[int, int, int] = (56, 212, 198)
    guide_rgb: Tuple[int, int, int] = (240, 96, 122)
    dot_fill: Tuple[int, int, int] = (255, 196, 64)
    dot_edge: Tuple[int, int, int] = (255, 255, 255)


def evaluate_lissajous(cfg: SceneConfig, t_max: float) -> List[Tuple[int, int]]:
    ox, oy = cfg.origin
    return [
        (
            round(ox + cfg.amp * math.sin(cfg.freq_x * (t_max * i / cfg.sample_count) + cfg.phase_shift)),
            round(oy + cfg.amp * math.sin(cfg.freq_y * (t_max * i / cfg.sample_count))),
        )
        for i in range(cfg.sample_count + 1)
    ]


def render_frame_from_spec(cfg: SceneConfig, idx: int) -> Image.Image:
    im = Image.new("RGB", cfg.size, cfg.bg_rgb)
    ctx = ImageDraw.Draw(im)
    w, h = cfg.size
    ox, oy = cfg.origin

    # Grid lines
    for coord in range(0, w + 1, cfg.grid_step):
        ctx.line(((coord, 0), (coord, h)), fill=cfg.grid_rgb, width=1)
        ctx.line(((0, coord), (w, coord)), fill=cfg.grid_rgb, width=1)

    # Reference circle
    r = cfg.amp
    ctx.ellipse((ox - r, oy - r, ox + r, oy + r), outline=cfg.ring_rgb, width=2)

    # Curve + guides + dot
    pts = evaluate_lissajous(cfg, 2.0 * math.pi * idx / cfg.total_frames)
    ctx.line(pts, fill=cfg.curve_rgb, width=4)
    ex, ey = pts[-1]
    ctx.line(((ex, oy), (ex, ey)), fill=cfg.guide_rgb, width=2)
    ctx.line(((ox, ey), (ex, ey)), fill=cfg.guide_rgb, width=2)
    ctx.ellipse((ex - 10, ey - 10, ex + 10, ey + 10), fill=cfg.dot_fill, outline=cfg.dot_edge, width=2)
    return im


def generate_all_frames():
    cfg = SceneConfig()
    return [render_frame_from_spec(cfg, i) for i in range(cfg.total_frames)]
