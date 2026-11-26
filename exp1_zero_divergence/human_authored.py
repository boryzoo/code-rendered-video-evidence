#!/usr/bin/env python3
"""
Human-style imperative implementation of the deterministic Lissajous animation
defined in spec.txt (classic procedural graphics loop style).
"""

import math
from PIL import Image, ImageDraw

WIDTH = 720
HEIGHT = 720
NUM_FRAMES = 75
CX = 360
CY = 360
RADIUS = 210


def draw_single_frame(frame_idx):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (16, 22, 34))
    pen = ImageDraw.Draw(canvas)

    # 1. Background grid (60px spacing)
    grid_color = (34, 46, 68)
    for pos in range(0, WIDTH + 1, 60):
        pen.line([(pos, 0), (pos, HEIGHT)], fill=grid_color, width=1)
        pen.line([(0, pos), (WIDTH, pos)], fill=grid_color, width=1)

    # 2. Central reference circle
    pen.ellipse(
        [CX - RADIUS, CY - RADIUS, CX + RADIUS, CY + RADIUS],
        outline=(64, 92, 132),
        width=2,
    )

    # 3. Lissajous curve trail up to current phase
    theta_end = 2.0 * math.pi * (frame_idx / float(NUM_FRAMES))
    trail_points = []
    steps = 300
    for s in range(steps + 1):
        th = theta_end * (s / float(steps))
        px = CX + RADIUS * math.sin(3.0 * th + math.pi / 2.0)
        py = CY + RADIUS * math.sin(2.0 * th)
        trail_points.append((round(px), round(py)))

    if len(trail_points) >= 2:
        pen.line(trail_points, fill=(56, 212, 198), width=4)

    # 4. Guide lines and tracer dot
    cur_x, cur_y = trail_points[-1]
    pen.line([(cur_x, CY), (cur_x, cur_y)], fill=(240, 96, 122), width=2)
    pen.line([(CX, cur_y), (cur_x, cur_y)], fill=(240, 96, 122), width=2)
    pen.ellipse(
        [cur_x - 10, cur_y - 10, cur_x + 10, cur_y + 10],
        fill=(255, 196, 64),
        outline=(255, 255, 255),
        width=2,
    )
    return canvas


def generate_all_frames():
    return [draw_single_frame(k) for k in range(NUM_FRAMES)]
