#!/usr/bin/env python3
"""
Experiment 2 Preprocessing: Scene-Matched Codec & Container Normalization.
Strips all container metadata (-map_metadata -1) and audio (-an), enforces
identical resolution, frame rate (25 fps), H.264 encoder, CRF 18, and yuv420p
within each scene so detectors cannot cheat via container or bitrate artifacts.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP2 = ROOT / "实验2_三路对照"
NORM_DIR = EXP2 / "videos_normalized"

SCENE_SPECS = {
    "scene1": {"w": 720, "h": 720, "fps": 25},
    "scene2": {"w": 1280, "h": 720, "fps": 25},
}


def normalize_one(src: Path, dst: Path, w: int, h: int, fps: int):
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Center-crop/scale cleanly to exact target dimensions without black bars
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},fps={fps}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-vf", vf,
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-map_metadata", "-1",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    print(f"[OK] {src.name} -> {dst.relative_to(EXP2)} ({w}x{h}@{fps}fps)")


def discover_inputs():
    items = []
    # Group A: Human AE
    a_dir = ROOT / "人工AE视频" / "动效提供"
    if (a_dir / "动效1.mp4").exists():
        items.append(("scene1", "A_AE", a_dir / "动效1.mp4"))
    if (a_dir / "动效2.mp4").exists():
        items.append(("scene2", "A_AE", a_dir / "动效2.mp4"))

    # Group B: Agent-Coded
    b_dir = EXP2 / "B组_代码渲染"
    if (b_dir / "动效1_code.mp4").exists():
        items.append(("scene1", "B_Code", b_dir / "动效1_code.mp4"))
    if (b_dir / "动效2_code.mp4").exists():
        items.append(("scene2", "B_Code", b_dir / "动效2_code.mp4"))

    # Group C: Pixel Diffusion (auto-discover any mp4/mov in C组_扩散视频)
    c_dir = EXP2 / "C组_扩散视频"
    if c_dir.exists():
        for p in sorted(c_dir.iterdir()):
            if p.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
                continue
            name_low = p.name.lower()
            if "1" in name_low or "xmas" in name_low or "gift" in name_low or "礼盒" in p.name:
                scene = "scene1"
            elif "2" in name_low or "cube" in name_low or "k" in name_low or "魔方" in p.name:
                scene = "scene2"
            else:
                print(f"[SKIP] Cannot infer scene1/scene2 from filename: {p.name}")
                continue
            tag = f"C_Diff_{p.stem}"
            items.append((scene, tag, p))
    return items


def main():
    items = discover_inputs()
    for scene, group_tag, src in items:
        spec = SCENE_SPECS[scene]
        dst = NORM_DIR / f"{scene}__{group_tag}.mp4"
        normalize_one(src, dst, spec["w"], spec["h"], spec["fps"])
    print(f"Total normalized videos: {len(items)}")


if __name__ == "__main__":
    main()
