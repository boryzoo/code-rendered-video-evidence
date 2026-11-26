#!/usr/bin/env python3
"""
Group B (Agent-Coded Deterministic Rendering) — Scene 1: Christmas Gift Box ("MERRY XMAS")
Pure procedural 2D vector/pixel-art motion graphics rendered deterministically via Python (PIL + NumPy)
and piped directly to FFmpeg. Zero external image/video assets.
Output: 1250x1250 @ 25fps, 140 frames (5.60s).
"""

import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# Output specs matching Scene 1
W, H = 1250, 1250
SS = 2  # 2x supersampling for crisp vector anti-aliasing
SW, SH = W * SS, H * SS
FPS = 25
N_FRAMES = 140

# Exact color palette
BG_GREEN = (35, 82, 53)
CREAM = (247, 245, 224)
DARK_RED = (142, 16, 25)
BRIGHT_RED = (198, 36, 46)
RIBBON_GOLD = (196, 217, 99)
LIME = (197, 218, 102)
MID_GREEN = (41, 107, 61)
STAR_YELLOW = (244, 202, 46)
OUTLINE_DARK = (32, 68, 44)

# 5x5 Pixel font definitions for MERRY XMAS
PIXEL_FONT = {
    "M": [
        "10001",
        "11011",
        "10101",
        "10001",
        "10001",
    ],
    "E": [
        "11110",
        "10000",
        "11100",
        "10000",
        "11110",
    ],
    "R": [
        "11110",
        "10001",
        "11110",
        "10010",
        "10001",
    ],
    "Y": [
        "10001",
        "01010",
        "00100",
        "00100",
        "00100",
    ],
    "X": [
        "10001",
        "01010",
        "00100",
        "01010",
        "10001",
    ],
    "A": [
        "01110",
        "10001",
        "11111",
        "10001",
        "10001",
    ],
    "S": [
        "01111",
        "10000",
        "01110",
        "00001",
        "11110",
    ],
}


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t, s=1.70158):
    t = clamp(t)
    t1 = t - 1.0
    return 1.0 + t1 * t1 * ((s + 1.0) * t1 + s)


def ease_in_out_cubic(t):
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_bounce(t):
    t = clamp(t)
    n1, d1 = 7.5625, 2.75
    if t < 1 / d1:
        return n1 * t * t
    elif t < 2 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    elif t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    else:
        t -= 2.625 / d1
        return n1 * t * t + 0.984375


def transform_pt(x, y, cx, cy, sx=1.0, sy=1.0, rot=0.0, dx=0.0, dy=0.0):
    px = x * sx
    py = y * sy
    c, s = math.cos(rot), math.sin(rot)
    rx = px * c - py * s
    ry = px * s + py * c
    return (cx + rx + dx, cy + ry + dy)


def draw_poly(draw, pts, cx, cy, sx=1.0, sy=1.0, rot=0.0, dx=0.0, dy=0.0, fill=None, outline=None, width=1):
    tpts = [transform_pt(x, y, cx, cy, sx, sy, rot, dx, dy) for (x, y) in pts]
    if fill is not None:
        draw.polygon(tpts, fill=fill)
    if outline is not None:
        draw.line(tpts + [tpts[0]], fill=outline, width=width, joint="curve")


def draw_isometric_box_body(draw, cx, cy, scale=1.0, sx=1.0, sy=1.0, rot=0.0, dx=0.0, dy=0.0, show_inside=False):
    """Draw the lower isometric gift box with stepped diagonal stripes and vertical ribbons."""
    S = scale * SS
    hw = 280 * S   # half width
    dy_iso = 105 * S  # isometric vertical offset
    bh = 300 * S   # body height

    # Vertices relative to box center (0, 0) = middle of front vertical edge
    top_f = (0, -bh * 0.45)
    top_l = (-hw, -bh * 0.45 - dy_iso)
    top_r = (hw, -bh * 0.45 - dy_iso)
    top_b = (0, -bh * 0.45 - 2 * dy_iso)

    bot_f = (0, bh * 0.55)
    bot_l = (-hw, bh * 0.55 - dy_iso)
    bot_r = (hw, bh * 0.55 - dy_iso)

    # Inside of open box (dark red interior)
    if show_inside:
        draw_poly(draw, [top_f, top_l, top_b, top_r], cx, cy, sx, sy, rot, dx, dy,
                  fill=DARK_RED, outline=CREAM, width=max(2, int(6 * S)))

    # Left face (cream base)
    draw_poly(draw, [top_l, top_f, bot_f, bot_l], cx, cy, sx, sy, rot, dx, dy, fill=CREAM)
    # Right face (cream base)
    draw_poly(draw, [top_f, top_r, bot_r, bot_f], cx, cy, sx, sy, rot, dx, dy, fill=CREAM)

    # Pixel-stepped diagonal dark red stripes on left and right faces
    cols = 10
    rows = 10
    for face in (-1, 1):
        for ci in range(cols):
            for ri in range(rows):
                if ((ci + ri) % 4) in (0, 1):
                    u0, u1 = ci / cols, (ci + 1) / cols
                    v0, v1 = ri / rows, (ri + 1) / rows
                    if face == -1:
                        def p(u, v):
                            x = -hw * (1 - u)
                            y = (-bh * 0.45 - dy_iso * (1 - u)) + v * bh
                            return (x, y)
                    else:
                        def p(u, v):
                            x = hw * u
                            y = (-bh * 0.45 - dy_iso * u) + v * bh
                            return (x, y)
                    quad = [p(u0, v0), p(u1, v0), p(u1, v1), p(u0, v1)]
                    draw_poly(draw, quad, cx, cy, sx, sy, rot, dx, dy, fill=DARK_RED)

    # Vertical red ribbons with gold trim on left and right faces
    for face in (-1, 1):
        u_mid = 0.5
        rw = 0.17
        for (u0, u1, col) in [
            (u_mid - rw * 0.62, u_mid + rw * 0.62, RIBBON_GOLD),
            (u_mid - rw * 0.48, u_mid + rw * 0.48, BRIGHT_RED),
        ]:
            if face == -1:
                def p(u, v):
                    return (-hw * (1 - u), (-bh * 0.45 - dy_iso * (1 - u)) + v * bh)
            else:
                def p(u, v):
                    return (hw * u, (-bh * 0.45 - dy_iso * u) + v * bh)
            draw_poly(draw, [p(u0, 0), p(u1, 0), p(u1, 1), p(u0, 1)],
                      cx, cy, sx, sy, rot, dx, dy, fill=col)

    # Crisp cream outlines
    lw = max(2, int(7 * S))
    draw_poly(draw, [top_l, top_f, bot_f, bot_l], cx, cy, sx, sy, rot, dx, dy, outline=CREAM, width=lw)
    draw_poly(draw, [top_f, top_r, bot_r, bot_f], cx, cy, sx, sy, rot, dx, dy, outline=CREAM, width=lw)


def draw_isometric_lid_and_bow(draw, cx, cy, scale=1.0, sx=1.0, sy=1.0, rot=0.0, dx=0.0, dy=0.0, bow_bob=0.0):
    """Draw the red isometric gift box lid with pixel-flower dots and double ribbon bow."""
    S = scale * SS
    hw = 294 * S
    dy_iso = 109 * S
    bh = 300 * S
    lh = 92 * S  # lid skirt height

    top_f = (0, -bh * 0.45 - lh * 0.65)
    top_l = (-hw, top_f[1] - dy_iso)
    top_r = (hw, top_f[1] - dy_iso)
    top_b = (0, top_f[1] - 2 * dy_iso)

    bot_f = (0, top_f[1] + lh)
    bot_l = (-hw, top_l[1] + lh)
    bot_r = (hw, top_r[1] + lh)

    # Lid skirts (left and right)
    draw_poly(draw, [top_l, top_f, bot_f, bot_l], cx, cy, sx, sy, rot, dx, dy, fill=DARK_RED)
    draw_poly(draw, [top_f, top_r, bot_r, bot_f], cx, cy, sx, sy, rot, dx, dy, fill=DARK_RED)
    # Lid top diamond
    draw_poly(draw, [top_f, top_l, top_b, top_r], cx, cy, sx, sy, rot, dx, dy, fill=DARK_RED)

    # Small cream diamond dots on lid top
    for iu in (0.2, 0.4, 0.6, 0.8):
        for iv in (0.2, 0.4, 0.6, 0.8):
            if abs(iu - 0.5) < 0.12 or abs(iv - 0.5) < 0.12:
                continue
            def tp(u, v):
                x = (u - v) * hw
                y = top_f[1] - (u + v) * dy_iso
                return (x, y)
            d = 0.045
            dot = [tp(iu - d, iv), tp(iu, iv - d), tp(iu + d, iv), tp(iu, iv + d)]
            draw_poly(draw, dot, cx, cy, sx, sy, rot, dx, dy, fill=CREAM)

    # Cross ribbons on lid top & skirt
    rw = 0.17
    for (u0, u1, col) in [(0.5 - rw * 0.6, 0.5 + rw * 0.6, RIBBON_GOLD),
                          (0.5 - rw * 0.46, 0.5 + rw * 0.46, BRIGHT_RED)]:
        def tp(u, v):
            return ((u - v) * hw, top_f[1] - (u + v) * dy_iso)
        # Strip along u
        draw_poly(draw, [tp(u0, 0), tp(u1, 0), tp(u1, 1), tp(u0, 1)], cx, cy, sx, sy, rot, dx, dy, fill=col)
        # Strip along v
        draw_poly(draw, [tp(0, u0), tp(1, u0), tp(1, u1), tp(0, u1)], cx, cy, sx, sy, rot, dx, dy, fill=col)
        # Skirt continuations
        # Left skirt
        p_tl0, p_tl1 = tp(0, u0), tp(0, u1)
        draw_poly(draw, [p_tl0, p_tl1, (p_tl1[0], p_tl1[1] + lh), (p_tl0[0], p_tl0[1] + lh)],
                  cx, cy, sx, sy, rot, dx, dy, fill=col)
        # Right skirt
        p_tr0, p_tr1 = tp(u0, 0), tp(u1, 0)
        draw_poly(draw, [p_tr0, p_tr1, (p_tr1[0], p_tr1[1] + lh), (p_tr0[0], p_tr0[1] + lh)],
                  cx, cy, sx, sy, rot, dx, dy, fill=col)

    # Crisp cream outlines on lid
    lw = max(2, int(7 * S))
    draw_poly(draw, [top_f, top_l, top_b, top_r], cx, cy, sx, sy, rot, dx, dy, outline=CREAM, width=lw)
    draw_poly(draw, [top_l, top_f, bot_f, bot_l], cx, cy, sx, sy, rot, dx, dy, outline=CREAM, width=lw)
    draw_poly(draw, [top_f, top_r, bot_r, bot_f], cx, cy, sx, sy, rot, dx, dy, outline=CREAM, width=lw)

    # Ribbon bow on top center of lid
    by = top_f[1] - dy_iso - 12 * S
    bb = bow_bob * S
    for side in (-1, 1):
        # Back tall loop
        loop_pts = []
        steps = 20
        for i in range(steps + 1):
            ang = math.pi * i / steps
            px = side * (160 * math.sin(ang) + 55 * (1 - math.cos(ang))) * S
            py = by - (155 * math.sin(ang) + 45 * math.sin(2 * ang) + bb) * S
            loop_pts.append((px, py))
        for i in range(steps, -1, -1):
            ang = math.pi * i / steps
            px = side * (120 * math.sin(ang) + 35 * (1 - math.cos(ang))) * S
            py = by - (95 * math.sin(ang) + 25 * math.sin(2 * ang) + bb * 0.7) * S
            loop_pts.append((px, py))
        draw_poly(draw, loop_pts, cx, cy, sx, sy, rot, dx, dy,
                  fill=BRIGHT_RED, outline=RIBBON_GOLD, width=max(2, int(5 * S)))

        # Front lower loop
        floop = []
        for i in range(steps + 1):
            ang = math.pi * i / steps
            px = side * (195 * math.sin(ang)) * S
            py = by + (35 * math.cos(ang) - 40 * math.sin(ang) - bb * 0.35) * S
            floop.append((px, py))
        for i in range(steps, -1, -1):
            ang = math.pi * i / steps
            px = side * (145 * math.sin(ang)) * S
            py = by + (10 * math.cos(ang) - 10 * math.sin(ang) - bb * 0.25) * S
            floop.append((px, py))
        draw_poly(draw, floop, cx, cy, sx, sy, rot, dx, dy,
                  fill=BRIGHT_RED, outline=RIBBON_GOLD, width=max(2, int(5 * S)))

    # Center bow knot
    knot = [(-38 * S, by - 18 * S), (38 * S, by - 18 * S), (44 * S, by + 24 * S), (-44 * S, by + 24 * S)]
    draw_poly(draw, knot, cx, cy, sx, sy, rot, dx, dy,
              fill=BRIGHT_RED, outline=RIBBON_GOLD, width=max(2, int(5 * S)))


def draw_burst_ribbons(draw, cx, cy, prog, sway):
    """Draw the curved festive ribbons bursting upward from the open gift box."""
    if prog <= 0.0:
        return
    p = ease_out_back(prog, s=1.15)
    # Each ribbon: (end_x, end_y, ctrl_x, ctrl_y, width_top, color)
    ribbons = [
        (-340, -560, -210, -240, 120, LIME),
        (-160, -580, -110, -260, 105, MID_GREEN),
        (-20, -610, -10, -300, 105, DARK_RED),
        (140, -590, 95, -270, 110, BRIGHT_RED),
        (330, -550, 210, -240, 125, LIME),
        (-260, -340, -170, -140, 85, BRIGHT_RED),
        (250, -350, 175, -145, 85, DARK_RED),
    ]
    origin_y = cy + 165 * SS
    for idx, (ex, ey, kx, ky, wt, col) in enumerate(ribbons):
        s_off = math.sin(sway * 2.2 + idx * 0.9) * 14 * SS
        x0, y0 = cx + (idx - 3) * 16 * SS, origin_y
        x1, y1 = cx + kx * SS * p + s_off * 0.5, origin_y + ky * SS * p
        x2, y2 = cx + ex * SS * p + s_off, origin_y + ey * SS * p

        left_edge, right_edge = [], []
        steps = 18
        for i in range(steps + 1):
            u = i / steps
            # Quadratic Bezier
            bx = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * x1 + u ** 2 * x2
            by = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * y1 + u ** 2 * y2
            # Tangent
            tx = 2 * (1 - u) * (x1 - x0) + 2 * u * (x2 - x1)
            ty = 2 * (1 - u) * (y1 - y0) + 2 * u * (y2 - y1)
            tlen = math.hypot(tx, ty) + 1e-6
            nx, ny = -ty / tlen, tx / tlen
            w_cur = (12 + wt * (u ** 0.85)) * SS * 0.5 * clamp(prog * 1.4)
            left_edge.append((bx + nx * w_cur, by + ny * w_cur))
            right_edge.append((bx - nx * w_cur, by - ny * w_cur))

        poly = left_edge + list(reversed(right_edge))
        draw.polygon(poly, fill=col)
        draw.line(poly + [poly[0]], fill=OUTLINE_DARK, width=max(2, 3 * SS))


def draw_pixel_text(draw, text, cx, cy, cell_size, prog, y_offset=0.0):
    """Draw chunky pixel-art text with subtle dark outline."""
    if prog <= 0.0:
        return
    scale = ease_out_back(prog, s=1.45)
    cs = cell_size * SS * scale
    gap = cs * 1.15
    total_w = len(text) * (5 * cs) + (len(text) - 1) * gap
    start_x = cx - total_w * 0.5
    start_y = cy + y_offset * SS - 2.5 * cs
    lw = max(2, int(3.5 * SS))

    for li, ch in enumerate(text):
        grid = PIXEL_FONT[ch]
        lx = start_x + li * (5 * cs + gap)
        for r, row in enumerate(grid):
            for c, val in enumerate(row):
                if val == "1":
                    x0 = lx + c * cs
                    y0 = start_y + r * cs
                    draw.rectangle([x0, y0, x0 + cs, y0 + cs], fill=CREAM, outline=OUTLINE_DARK, width=lw)


def draw_star(draw, x, y, r_out, r_in, rot, color):
    pts = []
    for i in range(10):
        ang = rot + i * math.pi / 5.0
        r = r_out if i % 2 == 0 else r_in
        pts.append((x + r * math.cos(ang), y + r * math.sin(ang)))
    draw.polygon(pts, fill=color)


def draw_confetti(draw, cx, cy, t_since_pop):
    """Draw deterministic flying stars, dots, and zig-zag streamers."""
    if t_since_pop <= 0.0:
        return
    p = ease_out_cubic(clamp(t_since_pop / 1.4))
    fade = clamp(1.0 - max(0.0, t_since_pop - 1.3) / 1.0)
    if fade <= 0.02:
        return

    # Deterministic particle table: (kind, angle_deg, dist, size, spin)
    particles = [
        ("star", -148, 520, 26, 2.1),
        ("star", -28, 490, 24, -1.8),
        ("star", 152, 460, 22, 1.4),
        ("star", 32, 470, 24, -2.0),
        ("dot", 164, 480, 18, 0.0),
        ("dot", -42, 420, 14, 0.0),
        ("dot", 120, 410, 13, 0.0),
        ("zig", -22, 540, 32, 0.8),
        ("star", -115, 510, 18, 2.5),
        ("star", 55, 515, 19, -1.5),
    ]
    oy = cy + 80 * SS
    for kind, ang_d, dist, sz, spin in particles:
        ang = math.radians(ang_d)
        r = dist * SS * p
        px = cx + math.cos(ang) * r
        py = oy + math.sin(ang) * r + 45 * SS * (t_since_pop ** 2) * 0.15
        s = sz * SS * (0.4 + 0.6 * fade)
        if kind == "star":
            draw_star(draw, px, py, s, s * 0.45, spin * t_since_pop, STAR_YELLOW)
        elif kind == "dot":
            draw.ellipse([px - s, py - s, px + s, py + s], fill=STAR_YELLOW)
        elif kind == "zig":
            pts = []
            for k in range(7):
                zx = px + (k - 3) * s * 0.42
                zy = py + (s * 0.35 if k % 2 == 0 else -s * 0.35)
                pts.append((zx, zy))
            draw.line(pts, fill=STAR_YELLOW, width=max(3, int(s * 0.35)))


def render_frame(frame_idx):
    t = frame_idx / FPS
    img = Image.new("RGB", (SW, SH), BG_GREEN)
    draw = ImageDraw.Draw(img)
    cx, cy = SW * 0.5, SH * 0.52

    if t < 0.08:
        # Initial solid background beat (matching AE opening)
        pass
    elif t < 2.60:
        # Phase 1: Drop in (0.08 -> 0.55) + idle bow bounce & anticipation wobble (0.55 -> 2.60)
        if t < 0.55:
            u = (t - 0.08) / 0.47
            b = ease_out_bounce(u)
            dy = -(1.0 - b) * 760 * SS
            # Squash on impact
            impact = math.exp(-((u - 0.52) * 9.0) ** 2) * 0.10
            sx = 1.0 + impact
            sy = 1.0 - impact
            rot = 0.0
            bow_bob = 12 * math.sin(u * math.pi * 2)
        else:
            dy = 0.0
            t_idle = t - 0.55
            # Gentle wobble building up before 2.60
            wob_env = clamp((t - 1.50) / 1.05)
            rot = math.sin(t_idle * 16.0) * 0.045 * wob_env
            squash = math.sin(t_idle * 12.0) * 0.03 * wob_env
            sx = 1.0 + squash
            sy = 1.0 - squash
            bow_bob = 14.0 * math.sin(t_idle * 5.2)

        draw_isometric_box_body(draw, cx, cy, scale=1.0, sx=sx, sy=sy, rot=rot, dx=0.0, dy=dy, show_inside=False)
        draw_isometric_lid_and_bow(draw, cx, cy, scale=1.0, sx=sx, sy=sy, rot=rot, dx=0.0, dy=dy, bow_bob=bow_bob)
    else:
        # Phase 2: Lid pops off (2.60 -> 3.15), box shrinks/drops, ribbons & MERRY XMAS burst out
        t_pop = t - 2.60
        shrink = ease_in_out_cubic(clamp(t_pop / 0.45))
        box_scale = 1.0 - 0.34 * shrink
        box_dy = 255 * SS * shrink
        box_cy = cy + box_dy

        # Draw burst ribbons behind box front rim, emerging from open box
        rib_prog = clamp((t_pop - 0.12) / 0.48)
        draw_burst_ribbons(draw, cx, cy, rib_prog, t_pop)

        # Draw open gift box body (in front of ribbon roots)
        draw_isometric_box_body(draw, cx, box_cy, scale=box_scale, show_inside=True)

        # Flying lid (only visible while leaving screen 2.60 -> 3.15)
        if t_pop < 0.58:
            lu = ease_out_cubic(t_pop / 0.58)
            lid_dy = -lu * 920 * SS
            lid_dx = lu * 90 * SS
            lid_rot = -lu * 0.55
            draw_isometric_lid_and_bow(draw, cx, cy, scale=1.0 - 0.15 * lu,
                                       rot=lid_rot, dx=lid_dx, dy=lid_dy, bow_bob=25 * lu)

        # Pixel text "MERRY" and "XMAS" popping out
        text_prog = clamp((t_pop - 0.18) / 0.42)
        bob = math.sin(max(0.0, t_pop - 0.6) * 2.8) * 6.0 if t_pop > 0.6 else 0.0
        draw_pixel_text(draw, "MERRY", cx, cy - 295 * SS, cell_size=31, prog=text_prog, y_offset=bob)
        draw_pixel_text(draw, "XMAS", cx, cy - 105 * SS, cell_size=31, prog=clamp((t_pop - 0.24) / 0.42), y_offset=-bob * 0.7)

        # Confetti particles
        draw_confetti(draw, cx, cy, t_pop - 0.16)

    # Downsample 2x -> 1x with Lanczos for crisp anti-aliased vector edges
    return img.resize((W, H), Image.Resampling.LANCZOS)


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("动效1_code.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for f in range(N_FRAMES):
        frame_img = render_frame(f)
        proc.stdin.write(frame_img.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Rendered {N_FRAMES} frames -> {out_path}")


if __name__ == "__main__":
    main()
