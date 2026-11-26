#!/usr/bin/env python3
"""
Experiment 2 White-Box Signal Baselines (Zero Black-Box Dependencies):
  1. 2D FFT Radially Averaged Power Spectrum (RAPS): high-freq energy ratio & log-log slope beta
  2. 8x8 Block DCT-II AC coefficients: near-zero sparsity & excess kurtosis
  3. 1st/2nd-order temporal pixel residuals & static-background shimmer energy

Also computes pairwise distribution distances (1D Wasserstein, Jensen-Shannon)
and per-frame ROC-AUC across Group A (Human AE), Group B (Agent-Coded), and
Group C (Pixel Diffusion, whenever present).
"""

import json
import subprocess
from pathlib import Path
import numpy as np
from scipy.fft import dctn
from scipy.stats import kurtosis, wasserstein_distance, mannwhitneyu
from scipy.spatial.distance import jensenshannon

EXP2 = Path(__file__).resolve().parents[1]
NORM_DIR = EXP2 / "videos_normalized"
OUT_DIR = EXP2 / "results"


def probe_dims(mp4_path: Path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    w, h = map(int, out.split("x"))
    return w, h


def load_luma_frames(mp4_path: Path):
    """Decode video to float32 grayscale (Y) frames in [0, 1]."""
    w, h = probe_dims(mp4_path)
    cmd = [
        "ffmpeg", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "gray", "-"
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    n = len(raw) // (w * h)
    arr = np.frombuffer(raw[: n * w * h], dtype=np.uint8).reshape(n, h, w)
    return arr.astype(np.float32) / 255.0


def compute_fft_raps_metrics(frame: np.ndarray):
    h, w = frame.shape
    f = frame - frame.mean()
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(f * wy * wx))) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    rmax = min(cy, cx)
    mask = rr < rmax
    tbin = np.bincount(rr[mask], weights=spec[mask], minlength=rmax)
    nr = np.bincount(rr[mask], minlength=rmax)
    raps = tbin / np.maximum(nr, 1)

    # High-frequency log-power ratio (r >= 0.5 * rmax)
    log_raps = np.log1p(raps)
    hf_ratio = float(log_raps[rmax // 2:].sum() / (log_raps[1:].sum() + 1e-12))

    # Power-law slope beta: log S(r) ~ a - beta * log r over r in [8, 0.85*rmax]
    r_idx = np.arange(8, int(rmax * 0.85))
    y_val = np.log(raps[r_idx] + 1e-12)
    x_val = np.log(r_idx.astype(np.float64))
    slope = -float(np.polyfit(x_val, y_val, 1)[0])
    return hf_ratio, slope


def compute_dct8_metrics(frame: np.ndarray):
    h, w = frame.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    blocks = frame[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
    dct_b = dctn(blocks, type=2, axes=(2, 3), norm="ortho")
    # Flatten AC coefficients (exclude DC [0,0])
    flat = dct_b.reshape(-1, 64)[:, 1:]
    ac_abs = np.abs(flat)
    sparsity = float((ac_abs < 0.01).mean())
    kurt = float(kurtosis(flat.ravel(), fisher=True, bias=False))
    return sparsity, kurt


def compute_temporal_metrics(frames: np.ndarray):
    # Skip first 5 and last 5 frames to avoid fade-ins and I2V boundary frames
    if len(frames) > 20:
        f = frames[5:-5]
    else:
        f = frames
    d1 = np.abs(f[1:] - f[:-1])  # (T-1, H, W)
    d2 = np.abs(f[2:] - 2.0 * f[1:-1] + f[:-2])  # (T-2, H, W)

    d1_per_frame = d1.mean(axis=(1, 2))
    d2_per_frame = d2.mean(axis=(1, 2))

    # Static background shimmer: pixels in bottom 40% temporal std
    t_std = f.std(axis=0)
    thresh = np.quantile(t_std, 0.40)
    static_mask = t_std <= max(thresh, 1e-6)
    shimmer_per_frame = d1[:, static_mask].mean(axis=1)
    return d1_per_frame, d2_per_frame, shimmer_per_frame


def auroc_from_scores(pos_scores, neg_scores):
    u, _ = mannwhitneyu(pos_scores, neg_scores, alternative="two-sided")
    auc = float(u / (len(pos_scores) * len(neg_scores)))
    return max(auc, 1.0 - auc)


def js_dist_1d(x, y, bins=20):
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    if hi - lo < 1e-12:
        return 0.0
    hx, _ = np.histogram(x, bins=bins, range=(lo, hi), density=False)
    hy, _ = np.histogram(y, bins=bins, range=(lo, hi), density=False)
    px = (hx + 1e-6) / (hx.sum() + bins * 1e-6)
    py = (hy + 1e-6) / (hy.sum() + bins * 1e-6)
    return float(jensenshannon(px, py) ** 2)  # JS divergence


def analyze_video(mp4_path: Path):
    frames = load_luma_frames(mp4_path)
    # Interior frames (skip first/last 5)
    interior = frames[5:-5] if len(frames) > 20 else frames
    # Sample 24 evenly spaced interior frames for spatial metrics
    idxs = np.linspace(0, len(interior) - 1, min(24, len(interior)), dtype=int)

    hf_list, slope_list, sparse_list, kurt_list = [], [], [], []
    for i in idxs:
        hf, sl = compute_fft_raps_metrics(interior[i])
        sp, ku = compute_dct8_metrics(interior[i])
        hf_list.append(hf)
        slope_list.append(sl)
        sparse_list.append(sp)
        kurt_list.append(ku)

    d1, d2, shimmer = compute_temporal_metrics(frames)
    return {
        "n_frames": int(len(frames)),
        "fft_hf_ratio": hf_list,
        "fft_slope_beta": slope_list,
        "dct_ac_sparsity": sparse_list,
        "dct_ac_kurtosis": kurt_list,
        "temp_d1": d1.tolist(),
        "temp_d2": d2.tolist(),
        "static_shimmer": shimmer.tolist(),
        "summary": {
            "fft_hf_ratio_mean": float(np.mean(hf_list)),
            "fft_slope_beta_mean": float(np.mean(slope_list)),
            "dct_ac_sparsity_mean": float(np.mean(sparse_list)),
            "dct_ac_kurtosis_mean": float(np.mean(kurt_list)),
            "temp_d1_mean": float(np.mean(d1)),
            "temp_d2_mean": float(np.mean(d2)),
            "static_shimmer_mean": float(np.mean(shimmer)),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(NORM_DIR.glob("*.mp4"))
    if not mp4s:
        raise RuntimeError(f"No normalized videos found in {NORM_DIR}. Run normalize_videos.py first.")

    per_video = {}
    for p in mp4s:
        print(f"Analyzing {p.name} ...")
        per_video[p.stem] = analyze_video(p)

    # Pairwise comparisons within each scene
    scenes = sorted(set(k.split("__")[0] for k in per_video))
    comparisons = {}
    metrics = ["fft_hf_ratio", "fft_slope_beta", "dct_ac_sparsity", "temp_d2", "static_shimmer"]

    for sc in scenes:
        keys = [k for k in per_video if k.startswith(sc + "__")]
        comparisons[sc] = {}
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                pair_name = f"{k1.split('__', 1)[1]}_vs_{k2.split('__', 1)[1]}"
                comparisons[sc][pair_name] = {}
                for m in metrics:
                    v1 = np.asarray(per_video[k1][m], dtype=np.float64)
                    v2 = np.asarray(per_video[k2][m], dtype=np.float64)
                    comparisons[sc][pair_name][m] = {
                        "mean_1": round(float(v1.mean()), 6),
                        "mean_2": round(float(v2.mean()), 6),
                        "wasserstein_1d": round(float(wasserstein_distance(v1, v2)), 6),
                        "js_divergence": round(js_dist_1d(v1, v2), 6),
                        "frame_auroc": round(auroc_from_scores(v1, v2), 4),
                    }

    report = {
        "summaries": {k: v["summary"] for k, v in per_video.items()},
        "pairwise_comparisons": comparisons,
    }
    out_json = OUT_DIR / "whitebox_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved white-box results -> {out_json}")
    print(json.dumps(report["summaries"], indent=2))


if __name__ == "__main__":
    main()
