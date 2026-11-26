#!/usr/bin/env python3
"""
Experiment 1: Constructive Zero-Divergence Verification Script.

Demonstrates that two textually distinct source programs (human_authored.py vs.
llm_generated.py) passed through the same deterministic renderer produce:
  1. Bit-for-bit identical raw RGB frames (100% SHA-256 match, L1 = L2 = 0)
  2. Zero statistical divergence (TV = 0, JSD = 0 => Bayes-optimal classifier accuracy = 0.50)
  3. Bit-for-bit identical deterministic MP4 files & decoded video frames
"""

import difflib
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

import human_authored
import llm_generated

FPS = 25
W, H = 720, 720


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_deterministic_mp4(frames, out_path: Path):
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-threads", "1",
        "-x264-params", "deterministic=1",
        "-map_metadata", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for im in frames:
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {ret}")


def decode_mp4_frame_hashes(mp4_path: Path):
    cmd = [
        "ffmpeg", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    frame_bytes = W * H * 3
    n = len(raw) // frame_bytes
    return [sha256_bytes(raw[i * frame_bytes:(i + 1) * frame_bytes]) for i in range(n)]


def main():
    root = Path(__file__).resolve().parent
    out_dir = root / "output"
    out_dir.mkdir(exist_ok=True)

    # 1. Source code textual divergence
    src_h = (root / "human_authored.py").read_text(encoding="utf-8")
    src_l = (root / "llm_generated.py").read_text(encoding="utf-8")
    seq_ratio = difflib.SequenceMatcher(None, src_h, src_l).ratio()
    lines_h = set(line.strip() for line in src_h.splitlines() if line.strip() and not line.strip().startswith("#"))
    lines_l = set(line.strip() for line in src_l.splitlines() if line.strip() and not line.strip().startswith("#"))
    jaccard_lines = len(lines_h & lines_l) / max(1, len(lines_h | lines_l))

    # 2. Render both frame sequences
    frames_h = human_authored.generate_all_frames()
    frames_l = llm_generated.generate_all_frames()
    assert len(frames_h) == len(frames_l)
    n_frames = len(frames_h)

    raw_matches = 0
    max_l1 = 0.0
    max_l2 = 0.0
    sample_hashes = []

    for idx, (fh, fl) in enumerate(zip(frames_h, frames_l)):
        bh, bl = fh.tobytes(), fl.tobytes()
        hh, hl = sha256_bytes(bh), sha256_bytes(bl)
        if hh == hl:
            raw_matches += 1
        arr_h = np.asarray(fh, dtype=np.float64)
        arr_l = np.asarray(fl, dtype=np.float64)
        diff = np.abs(arr_h - arr_l)
        max_l1 = max(max_l1, float(diff.mean()))
        max_l2 = max(max_l2, float(np.sqrt((diff ** 2).mean())))
        if idx in (0, 24, 49, 74):
            sample_hashes.append({"frame": idx, "human_sha256": hh, "llm_sha256": hl, "exact_match": hh == hl})

    # 3. Deterministic MP4 encoding & verification
    mp4_h = out_dir / "human_authored.mp4"
    mp4_l = out_dir / "llm_generated.mp4"
    encode_deterministic_mp4(frames_h, mp4_h)
    encode_deterministic_mp4(frames_l, mp4_l)

    mp4_hash_h = sha256_bytes(mp4_h.read_bytes())
    mp4_hash_l = sha256_bytes(mp4_l.read_bytes())
    dec_h = decode_mp4_frame_hashes(mp4_h)
    dec_l = decode_mp4_frame_hashes(mp4_l)
    dec_matches = sum(a == b for a, b in zip(dec_h, dec_l))

    # 4. Summary report
    tv_distance = 0.0 if raw_matches == n_frames else None
    bayes_upper_bound = 0.5 * (1.0 + tv_distance) if tv_distance is not None else None

    results = {
        "n_frames": n_frames,
        "resolution": f"{W}x{H}",
        "fps": FPS,
        "source_code_similarity_ratio": round(seq_ratio, 4),
        "source_code_line_jaccard": round(jaccard_lines, 4),
        "raw_rgb_sha256_exact_matches": f"{raw_matches}/{n_frames}",
        "max_frame_l1_error": max_l1,
        "max_frame_l2_error": max_l2,
        "mp4_container_sha256_human": mp4_hash_h,
        "mp4_container_sha256_llm": mp4_hash_l,
        "mp4_container_bit_identical": mp4_hash_h == mp4_hash_l,
        "decoded_mp4_frame_matches": f"{dec_matches}/{len(dec_h)}",
        "total_variation_distance": tv_distance,
        "js_divergence": 0.0 if raw_matches == n_frames else None,
        "bayes_optimal_accuracy_upper_bound": bayes_upper_bound,
        "sample_frame_hashes": sample_hashes,
    }

    (out_dir / "exp1_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
