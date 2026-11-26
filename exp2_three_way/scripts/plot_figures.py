#!/usr/bin/env python3
"""
Generate publication-ready arXiv figures for Experiment 2:
  - fig1_visual_and_whitebox.pdf / .png:
      Top row: Visual side-by-side frames of Scene 1 & Scene 2 across A (Human AE), B (Agent Code), C (Pixel Diffusion)
      Bottom row: White-box signal metrics (Static Background Shimmer, 8x8 DCT AC Sparsity, 2nd-Order Temporal Residual)
  - fig2_detectors_comparison.pdf / .png:
      Left/Mid: 3 Frame-level Public AI Detectors (UnivFD, Organika SDXL, Ateeqq SigLIP) showing failure modes
      Right: Our re-implementation of the training-free D3 statistic (X-CLIP 2nd-Order Volatility)
"""

import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

EXP2 = Path(__file__).resolve().parents[1]
NORM_DIR = EXP2 / "videos_normalized"
RES_DIR = EXP2 / "results"
FIG_DIR = EXP2 / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

COL_A = "#2B6CB0"  # Human AE (blue)
COL_B = "#2F855A"  # Agent Code (green)
COL_C = "#C53030"  # Pixel Diffusion (red)


def extract_frame_pil(mp4_path: Path, ts: float):
    tmp = FIG_DIR / f"_tmp_{mp4_path.stem}.png"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(ts), "-i", str(mp4_path), "-vframes", "1", str(tmp)],
        check=True, stderr=subprocess.DEVNULL,
    )
    im = Image.open(tmp).convert("RGB")
    tmp.unlink(missing_ok=True)
    return im


def make_fig1(wb):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = wb["summaries"]
    k1_a = "scene1__A_AE"
    k1_b = "scene1__B_Code"
    k1_c = [k for k in s if k.startswith("scene1__C_")][0]
    k2_a = "scene2__A_AE"
    k2_b = "scene2__B_Code"
    k2_c = [k for k in s if k.startswith("scene2__C_")][0]

    fig = plt.figure(figsize=(12.2, 6.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.25], hspace=0.34)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.18)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.32)

    # Top row: 6 representative frames (Scene 1 A/B/C, Scene 2 A/B/C)
    frame_specs = [
        (k1_a, 4.2, "S1 · A: Human AE"),
        (k1_b, 4.2, "S1 · B: Agent Code"),
        (k1_c, 4.5, "S1 · C: Diffusion"),
        (k2_a, 0.7, "S2 · A: Human AE"),
        (k2_b, 0.7, "S2 · B: Agent Code"),
        (k2_c, 0.4, "S2 · C: Diffusion"),
    ]
    border_cols = [COL_A, COL_B, COL_C, COL_A, COL_B, COL_C]
    for idx, ((k, ts, title), bcol) in enumerate(zip(frame_specs, border_cols)):
        ax = fig.add_subplot(gs_top[0, idx])
        im = extract_frame_pil(NORM_DIR / f"{k}.mp4", ts)
        ax.imshow(im)
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=bcol, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(bcol)
            sp.set_linewidth(1.8)

    # Bottom row: 3 white-box grouped bar charts
    metrics = [
        ("static_shimmer_mean", "Static Background Shimmer (L1)", 1000.0, "×10⁻³ pixel L1 (0 = exact lock)"),
        ("dct_ac_sparsity_mean", "8×8 DCT AC Sparsity", 1.0, "Fraction |AC| < 0.01"),
        ("temp_d2_mean", "2nd-Order Temporal Residual (d₂)", 1000.0, "×10⁻³ pixel acceleration"),
    ]
    x = np.arange(2)
    w = 0.24
    for m_idx, (mkey, mtitle, scale, ylabel) in enumerate(metrics):
        ax = fig.add_subplot(gs_bot[0, m_idx])
        va = [s[k1_a][mkey] * scale, s[k2_a][mkey] * scale]
        vb = [s[k1_b][mkey] * scale, s[k2_b][mkey] * scale]
        vc = [s[k1_c][mkey] * scale, s[k2_c][mkey] * scale]

        b1 = ax.bar(x - w, va, w, label="A: Human AE", color=COL_A, edgecolor="white", linewidth=0.6)
        b2 = ax.bar(x, vb, w, label="B: Agent Code", color=COL_B, edgecolor="white", linewidth=0.6)
        b3 = ax.bar(x + w, vc, w, label="C: Pixel Diffusion", color=COL_C, edgecolor="white", linewidth=0.6)

        ax.set_title(mtitle, fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Scene 1\n(2D Vector)", "Scene 2\n(3D Lit Glass)"])
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        if mkey == "dct_ac_sparsity_mean":
            ax.set_ylim(0.84, 1.01)

        # Value labels
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                txt = "0.00" if (mkey == "static_shimmer_mean" and h == 0) else (f"{h:.3f}" if scale == 1.0 else f"{h:.2f}")
                ax.annotate(
                    txt,
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2.5),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.2,
                )
        if m_idx == 0:
            ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.suptitle("Experiment 2: Visual Alignment & White-Box Signal Signatures (A: Human AE vs. B: Agent Code vs. C: Pixel Diffusion)",
                 fontsize=11.2, fontweight="bold", y=0.98)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig1_visual_and_whitebox.{ext}"
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig1_visual_and_whitebox.png'}")


def make_fig2(det):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = det["detectors"]
    keys = list(d["Ateeqq_siglip"].keys())
    k1_a = "scene1__A_AE"
    k1_b = "scene1__B_Code"
    k1_c = [k for k in keys if k.startswith("scene1__C_")][0]
    k2_a = "scene2__A_AE"
    k2_b = "scene2__B_Code"
    k2_c = [k for k in keys if k.startswith("scene2__C_")][0]

    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.7), gridspec_kw={"wspace": 0.42})
    x = np.arange(2)
    w = 0.25

    frame_dets = [
        ("UnivFD_clip", "UnivFD (CVPR'23)\nCLIP ViT-L/14", "Mean P(AI)"),
        ("Organika_sdxl", "Organika (HF)\nSwin SDXL Detector", "Mean P(AI)"),
        ("Ateeqq_siglip", "Ateeqq (HF)\nSigLIP AI-vs-Human", "Mean P(AI)"),
    ]

    for idx, (dkey, title, ylabel) in enumerate(frame_dets):
        ax = axes[idx]
        sub = d[dkey]
        va = [sub[k1_a]["mean_p_ai"], sub[k2_a]["mean_p_ai"]]
        vb = [sub[k1_b]["mean_p_ai"], sub[k2_b]["mean_p_ai"]]
        vc = [sub[k1_c]["mean_p_ai"], sub[k2_c]["mean_p_ai"]]
        ea = [sub[k1_a]["std_p_ai"], sub[k2_a]["std_p_ai"]]
        eb = [sub[k1_b]["std_p_ai"], sub[k2_b]["std_p_ai"]]
        ec = [sub[k1_c]["std_p_ai"], sub[k2_c]["std_p_ai"]]

        b1 = ax.bar(x - w, va, w, yerr=ea, capsize=2.5, label="A: Human AE", color=COL_A, error_kw={"lw": 0.8})
        b2 = ax.bar(x, vb, w, yerr=eb, capsize=2.5, label="B: Agent Code", color=COL_B, error_kw={"lw": 0.8})
        b3 = ax.bar(x + w, vc, w, yerr=ec, capsize=2.5, label="C: Pixel Diffusion", color=COL_C, error_kw={"lw": 0.8})

        ax.axhline(0.5, color="#718096", linestyle=":", linewidth=1.0)
        ax.set_ylim(0.0, 1.15)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Scene 1", "Scene 2"])
        ax.set_ylabel(ylabel if idx == 0 else "")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        for bars, errs in ((b1, ea), (b2, eb), (b3, ec)):
            for bar, er in zip(bars, errs):
                h = bar.get_height()
                top_y = min(h + er, 1.03)
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, top_y),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.0)
        if idx == 0:
            ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel 4: D3 Video-level 2nd-order volatility (lower = diffusion AI)
    ax = axes[3]
    sub = d["D3_xclip"]
    va = [sub[k1_a]["d3_volatility"], sub[k2_a]["d3_volatility"]]
    vb = [sub[k1_b]["d3_volatility"], sub[k2_b]["d3_volatility"]]
    vc = [sub[k1_c]["d3_volatility"], sub[k2_c]["d3_volatility"]]
    b1 = ax.bar(x - w, va, w, color=COL_A)
    b2 = ax.bar(x, vb, w, color=COL_B)
    b3 = ax.bar(x + w, vc, w, color=COL_C)
    ax.set_title("D3 statistic (our re-impl.)\nX-CLIP 2nd-Order Volatility", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Scene 1", "Scene 2"])
    ax.set_ylabel("Volatility (lower = diffusion)", fontsize=8.5)
    ax.set_ylim(0.0, 0.22)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=7.0)

    fig.suptitle("Public AI Detectors on Human-Made (A), Code-Rendered (B), and Diffusion (C) Clips",
                 fontsize=11.0, fontweight="bold", y=1.03)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"fig2_detectors_comparison.{ext}"
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig2_detectors_comparison.png'}")


def main():
    wb = json.loads((RES_DIR / "whitebox_results.json").read_text(encoding="utf-8"))
    det = json.loads((RES_DIR / "detector_results.json").read_text(encoding="utf-8"))
    make_fig1(wb)
    make_fig2(det)


if __name__ == "__main__":
    main()
