#!/usr/bin/env python3
"""
Group B (Agent-Coded Deterministic Rendering) — Scene 2: 3D Translucent Glowing Cube with "K"
Pure procedural 3D ray-box glass shader + extruded 3D serif "K" + Gaussian bloom,
rendered deterministically in Python (NumPy + SciPy + PIL) and piped to FFmpeg.
Zero external image/video assets.
Output: 1920x1080 @ 25fps, 151 frames (6.04s).
"""

import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

W, H = 1920, 1080
FPS = 25
N_FRAMES = 151


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out_back(t, s=1.25):
    t = clamp(t)
    t1 = t - 1.0
    return 1.0 + t1 * t1 * ((s + 1.0) * t1 + s)


def build_background():
    """Vertical deep-purple to midnight-navy gradient matching Scene 2."""
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    top = np.array([72.0, 0.0, 96.0], dtype=np.float32) / 255.0
    mid = np.array([34.0, 0.0, 74.0], dtype=np.float32) / 255.0
    bot = np.array([5.0, 2.0, 48.0], dtype=np.float32) / 255.0
    bg = np.where(
        y < 0.55,
        top * (1.0 - y / 0.55) + mid * (y / 0.55),
        mid * (1.0 - (y - 0.55) / 0.45) + bot * ((y - 0.55) / 0.45),
    )
    return np.broadcast_to(bg, (H, W, 3)).copy()


def build_serif_k_mask(size=512):
    """Render a crisp white serif 'K' alpha mask procedurally (system serif font or vector fallback)."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Times.ttc",
    ]
    font = None
    for fp in font_candidates:
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, int(size * 0.84))
                break
            except Exception:
                pass
    if font is not None:
        bbox = draw.textbbox((0, 0), "K", font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ox = (size - tw) * 0.5 - bbox[0]
        oy = (size - th) * 0.5 - bbox[1]
        draw.text((ox, oy), "K", fill=255, font=font)
    else:
        # Pure vector serif K fallback
        s = size
        draw.rectangle([s * 0.22, s * 0.14, s * 0.36, s * 0.86], fill=255)
        draw.polygon([(s * 0.36, s * 0.46), (s * 0.68, s * 0.14), (s * 0.80, s * 0.14), (s * 0.45, s * 0.50)], fill=255)
        draw.polygon([(s * 0.42, s * 0.44), (s * 0.82, s * 0.86), (s * 0.67, s * 0.86), (s * 0.36, s * 0.52)], fill=255)
        # Serifs
        for (x0, y0, x1, y1) in [
            (0.16, 0.14, 0.42, 0.19),
            (0.16, 0.81, 0.42, 0.86),
            (0.60, 0.14, 0.84, 0.19),
            (0.62, 0.81, 0.86, 0.86),
        ]:
            draw.rectangle([s * x0, s * y0, s * x1, s * y1], fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


def rot_matrix(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return Rz @ Rx @ Ry


def render_frame(frame_idx, bg, k_mask, roi_x, roi_y, roi_slice):
    t = frame_idx / FPS
    frame = bg.copy()
    if t < 0.06:
        return (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Entrance pop-in (0.06 -> 0.55)
    if t < 0.55:
        u = (t - 0.06) / 0.49
        scale = 0.08 + 0.92 * ease_out_back(u, s=1.15)
    else:
        scale = 1.0

    # Smooth 360-degree rotation around Y + subtle tilt on X/Z
    t_rot = max(0.0, t - 0.35) / (6.04 - 0.35)
    yaw = t_rot * 2.0 * math.pi
    pitch = 0.42 * math.cos(yaw) + 0.18 * math.sin(yaw * 2.0)
    roll = 0.08 * math.sin(yaw)

    R = rot_matrix(pitch, yaw, roll)
    # Inverse rotation (object space)
    R_inv = R.T

    # Camera setup: camera at (0, 0, cam_z) looking at origin
    cam_z = 4.65
    fov_scale = 1.65 * scale

    # Rays in world space for ROI pixels
    H_r, W_r = roi_x.shape
    dx = roi_x / fov_scale
    dy = roi_y / fov_scale
    dz = np.full_like(dx, -1.0)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    rd_w = np.stack([dx * inv_len, dy * inv_len, dz * inv_len], axis=-1)  # (Hr, Wr, 3)
    ro_w = np.array([0.0, 0.0, cam_z], dtype=np.float32)

    # Transform ray into cube local space (cube is [-1, 1]^3)
    ro = ro_w @ R_inv.T
    rd = np.einsum("hwj,ij->hwi", rd_w, R_inv)

    # Ray-box slab intersection
    inv_rd = np.where(np.abs(rd) > 1e-6, 1.0 / np.where(np.abs(rd) > 1e-6, rd, 1.0), 1e6)
    t1 = (-1.0 - ro) * inv_rd
    t2 = (1.0 - ro) * inv_rd
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)

    t_near = np.max(tmin, axis=-1)
    t_far = np.min(tmax, axis=-1)
    hit = (t_far > t_near) & (t_far > 0.0)

    roi_bg = frame[roi_slice]
    if not np.any(hit):
        return (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Hit positions on front & back faces in local space
    p_near = ro + rd * t_near[..., None]
    p_far = ro + rd * t_far[..., None]

    # Front face normal in local space
    abs_p = np.abs(p_near)
    max_axis = np.argmax(abs_p, axis=-1)
    n_local = np.zeros_like(p_near)
    for ax in range(3):
        m = (max_axis == ax)
        n_local[m, ax] = np.sign(p_near[m, ax])

    # Fresnel & edge proximity on front and back faces
    ndotv = np.clip(-np.sum(n_local * rd, axis=-1), 0.0, 1.0)
    fresnel = (1.0 - ndotv) ** 2.2

    # Distance to nearest cube edge on front face
    sorted_abs = np.sort(abs_p, axis=-1)  # smallest, middle, largest (~1)
    edge_prox_front = np.clip((sorted_abs[..., 1] - 0.84) / 0.16, 0.0, 1.0) ** 1.8

    sorted_abs_b = np.sort(np.abs(p_far), axis=-1)
    edge_prox_back = np.clip((sorted_abs_b[..., 1] - 0.86) / 0.14, 0.0, 1.0) ** 2.0

    # Iridescent blue / violet / magenta glass color field
    # Smooth directional phase across cube coordinates
    phase = 0.5 + 0.5 * np.sin(p_near[..., 0] * 1.9 - p_near[..., 1] * 1.6 + p_near[..., 2] * 1.2)
    diag_dark = np.exp(-((p_near[..., 0] + p_near[..., 1] * 0.85) ** 2) * 2.2)

    col_blue = np.array([0.14, 0.08, 1.00], dtype=np.float32)
    col_magenta = np.array([0.88, 0.16, 0.96], dtype=np.float32)
    col_violet = np.array([0.45, 0.10, 0.95], dtype=np.float32)

    glass_col = (
        col_blue * (1.0 - phase[..., None])
        + col_magenta * (phase[..., None] * 0.72)
        + col_violet * 0.28
    )
    # Darken diagonal refractive band slightly like AE glass shader
    glass_col = glass_col * (0.42 + 0.58 * (1.0 - 0.65 * diag_dark[..., None]))

    # Add luminous magenta-white specular along cube edges & Fresnel rim
    rim_col = np.array([0.92, 0.42, 1.00], dtype=np.float32)
    edge_glow = (0.75 * edge_prox_front + 0.35 * edge_prox_back + 0.55 * fresnel)[..., None]
    glass_col = glass_col + rim_col * edge_glow * 0.85

    # Optical thickness for translucency
    thickness = np.clip((t_far - t_near) * 0.45, 0.0, 1.0)
    glass_alpha = np.where(hit, np.clip(0.50 + 0.38 * fresnel + 0.22 * thickness, 0.0, 0.94), 0.0)

    # Render extruded 3D white serif 'K' inside the cube (slices z in [-0.11, +0.11])
    msz = k_mask.shape[0]
    k_alpha = np.zeros((H_r, W_r), dtype=np.float32)
    k_shade = np.zeros((H_r, W_r), dtype=np.float32)

    # Intersect ray with K's local z-planes
    n_slices = 9
    z_planes = np.linspace(-0.10, 0.10, n_slices, dtype=np.float32)
    # Sort planes front-to-back along ray direction rd[..., 2]
    rd_z_safe = np.where(np.abs(rd[..., 2]) > 1e-4, rd[..., 2], 1e-4)
    for si, zp in enumerate(z_planes):
        tz = (zp - ro[2]) / rd_z_safe
        in_cube = hit & (tz > t_near) & (tz < t_far)
        if not np.any(in_cube):
            continue
        px = ro[0] + rd[..., 0] * tz
        py = ro[1] + rd[..., 1] * tz
        # Map local [-0.72, 0.72] -> [0, msz-1]
        u = ((px / 0.72) * 0.5 + 0.5) * (msz - 1)
        v = ((-py / 0.72) * 0.5 + 0.5) * (msz - 1)
        valid = in_cube & (u >= 0) & (u < msz - 1) & (v >= 0) & (v < msz - 1)
        if not np.any(valid):
            continue
        ui = np.clip(u, 0, msz - 2).astype(np.int32)
        vi = np.clip(v, 0, msz - 2).astype(np.int32)
        sample = k_mask[vi, ui] * valid
        # Brighter on front/back faces, slightly shaded grey-white on extrusion side
        is_cap = (si == 0) or (si == n_slices - 1)
        shade_val = 1.0 if is_cap else 0.86
        better = sample > k_alpha
        k_shade = np.where(better, shade_val, k_shade)
        k_alpha = np.maximum(k_alpha, sample)

    # Composite layers: background -> back glass -> 3D white K -> front glass highlight
    out = roi_bg * (1.0 - glass_alpha[..., None] * 0.75) + glass_col * (glass_alpha[..., None] * 0.75)
    k_col = np.array([1.0, 0.99, 1.0], dtype=np.float32) * k_shade[..., None]
    out = out * (1.0 - k_alpha[..., None]) + k_col * k_alpha[..., None]
    # Subtle front glass sheen over the K
    front_sheen = np.where(hit, (0.22 * fresnel + 0.16 * edge_prox_front), 0.0)[..., None]
    out = out + glass_col * front_sheen

    # Soft optical bloom (additive Gaussian glow on bright areas)
    bright = np.clip(out - roi_bg, 0.0, 1.5)
    bloom = np.empty_like(bright)
    for c in range(3):
        bloom[..., c] = gaussian_filter(bright[..., c], sigma=14.0)
    out = out + bloom * 0.55

    frame[roi_slice] = np.clip(out, 0.0, 1.0)
    return (frame * 255.0).astype(np.uint8)


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("动效2_code.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg = build_background()
    k_mask = build_serif_k_mask(512)

    # Tight centered ROI around cube (1020x1020) so we render native 1080p fast
    roi_h, roi_w = 1020, 1020
    y0 = (H - roi_h) // 2
    x0 = (W - roi_w) // 2
    roi_slice = (slice(y0, y0 + roi_h), slice(x0, x0 + roi_w))

    yy, xx = np.mgrid[y0:y0 + roi_h, x0:x0 + roi_w].astype(np.float32)
    # Normalized screen coords centered at (W/2, H/2), normalized by H/2
    roi_x = (xx - W * 0.5) / (H * 0.5)
    roi_y = -(yy - H * 0.5) / (H * 0.5)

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
        rgb = render_frame(f, bg, k_mask, roi_x, roi_y, roi_slice)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Rendered {N_FRAMES} frames -> {out_path}")


if __name__ == "__main__":
    main()
