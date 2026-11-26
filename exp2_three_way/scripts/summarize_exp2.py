#!/usr/bin/env python3
"""
Generate a clean Markdown summary table combining Experiment 2 white-box
and public AI detector results for direct use in the paper.
"""

import json
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

RES_DIR = Path(__file__).resolve().parents[1] / "results"


def auroc(a, b):
    u, _ = mannwhitneyu(a, b, alternative="two-sided")
    v = float(u / (len(a) * len(b)))
    return max(v, 1.0 - v)


def main():
    wb = json.loads((RES_DIR / "whitebox_results.json").read_text(encoding="utf-8"))
    det = json.loads((RES_DIR / "detector_results.json").read_text(encoding="utf-8"))

    lines = ["# 实验 2：三路可控对照评测结果汇总\n"]
    lines.append("## 一、白盒底层信号指标（编码归一化后，剔除首尾 5 帧）\n")
    lines.append("| 样本 | 2D FFT 高频比 | FFT 斜率 β | 8×8 DCT AC 稀疏度 | DCT 峰度 | 一阶帧差 d1 | 二阶时间加速度 d2 | 静止背景抖动 Shimmer |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, s in wb["summaries"].items():
        lines.append(
            f"| `{name}` | {s['fft_hf_ratio_mean']:.4f} | {s['fft_slope_beta_mean']:.3f} | "
            f"{s['dct_ac_sparsity_mean']:.4f} | {s['dct_ac_kurtosis_mean']:.1f} | "
            f"{s['temp_d1_mean']:.5f} | {s['temp_d2_mean']:.5f} | **{s['static_shimmer_mean']:.6f}** |"
        )

    lines.append("\n## 二、公开 AI 检测器评测结果\n")
    lines.append("| 样本 | Ateeqq (SigLIP) P(AI) | Organika (Swin SDXL) P(AI) | D3 (X-CLIP) 二阶波动率 | D3 二阶残差均值 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    ateeqq = det["detectors"]["Ateeqq_siglip"]
    organika = det["detectors"]["Organika_sdxl"]
    d3 = det["detectors"]["D3_xclip"]
    for name in wb["summaries"].keys():
        a_s = ateeqq[name]
        o_s = organika[name]
        d_s = d3[name]
        lines.append(
            f"| `{name}` | {a_s['mean_p_ai']:.4f} ± {a_s['std_p_ai']:.4f} | "
            f"{o_s['mean_p_ai']:.4f} ± {o_s['std_p_ai']:.4f} | "
            f"{d_s['d3_volatility']:.5f} | {d_s['d2_mean']:.5f} |"
        )

    lines.append("\n## 三、帧级检测器组间区分度（AUROC，0.50 = 随机猜测）\n")
    lines.append("| 场景 | 对比组 | Ateeqq AUROC | Organika AUROC | 静止抖动 Shimmer AUROC | DCT 稀疏度 AUROC |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for sc in ("scene1", "scene2"):
        keys = [k for k in wb["summaries"] if k.startswith(sc + "__")]
        k_a = [k for k in keys if "__A_" in k][0]
        k_b = [k for k in keys if "__B_" in k][0]
        k_c = [k for k in keys if "__C_" in k][0]
        for label, x, y in [("A (AE) vs B (Code)", k_a, k_b), ("A (AE) vs C (Diffusion)", k_a, k_c), ("B (Code) vs C (Diffusion)", k_b, k_c)]:
            pair_key = f"{x.split('__', 1)[1]}_vs_{y.split('__', 1)[1]}"
            pw = wb["pairwise_comparisons"][sc][pair_key]
            auc_at = auroc(ateeqq[x]["per_frame"], ateeqq[y]["per_frame"])
            auc_or = auroc(organika[x]["per_frame"], organika[y]["per_frame"])
            lines.append(
                f"| `{sc}` | {label} | {auc_at:.4f} | {auc_or:.4f} | "
                f"**{pw['static_shimmer']['frame_auroc']:.4f}** | {pw['dct_ac_sparsity']['frame_auroc']:.4f} |"
            )

    out_md = RES_DIR / "exp2_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
