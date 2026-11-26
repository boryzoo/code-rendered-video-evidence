# Code-Rendered Video Evidence: Reproduction Materials

Reproduction code, data, and figures for the paper:

> **The Evidence Is Not in the Pixels: Code-Rendered AI Video and the Limits of Artifact-Based Detection and Labeling**
> Bo Zou, 2026. arXiv: *link to be added after submission*

The paper argues that when a large language model writes code and a weight-free deterministic engine renders the pixels, AI involvement leaves no generator trace in the finished video. This repository contains the two experiments that support that claim.

## Contents

```
exp1_zero_divergence/     Experiment 1: two structurally distinct programs, bit-identical output
  spec.txt                  natural-language specification of the animation
  human_authored.py         Implementation H (imperative reference implementation; see note below)
  llm_generated.py          Implementation M (declarative implementation)
  verify_zero_divergence.py renders both, compares sources, frames, and MP4 hashes
  output/                   rendered MP4s and exp1_results.json
exp2_three_way/           Experiment 2: human (A) vs. code-rendered (B) vs. diffusion (C)
  src/                      Group B rendering scripts (render_scene1.py, render_scene2.py)
  scripts/                  normalization, white-box metrics, detector evaluation, plotting
  videos_normalized/        the six normalized clips used in all measurements
  results/                  whitebox_results.json, detector_results.json
  figures/                  Figure 1 and Figure 2 of the paper (PNG and PDF)
```

**Note on Experiment 1 file names.** The file names `human_authored.py` and `llm_generated.py` are historical. Both programs were written by an LLM agent (Gemini 4 Neon, in the Antigravity environment) within a single session, with naming, structure, and style deliberately kept apart. The paper refers to them as Implementation H (imperative reference implementation) and Implementation M (declarative implementation) and discloses this design choice in Section 4.1. The argument requires only two structurally distinct programs with identical output.

**Note on Experiment 2 labels.** Keys in `results/*.json` for Group C still carry the original local file names (e.g. `scene1__C_Diff_动效1_即梦模仿`); they refer to `scene1__C_Diff.mp4` and `scene2__C_Diff.mp4` in `videos_normalized/`. `scripts/normalize_videos.py` documents how the normalized clips were produced from the original local folders, which are not included.

## Reproducing

Experiments used two Python environments (see the two requirements files). FFmpeg 8.1.1 with libx264 r3222 was used for encoding.

```bash
# Experiment 1 (environment 1)
pip install -r requirements-base.txt
cd exp1_zero_divergence && python3 verify_zero_divergence.py

# Experiment 2 white-box metrics and figures (environment 1)
cd ../exp2_three_way
python3 scripts/eval_whitebox.py
python3 scripts/plot_figures.py

# Experiment 2 detectors (environment 2)
pip install -r requirements-detectors.txt
python3 scripts/eval_detectors.py   # Ateeqq, Organika, D3 re-implementation
python3 scripts/run_univfd.py       # UnivFD (downloads the official linear head)
```

Bit-exact MP4 hashes in Experiment 1 depend on the FFmpeg/x264 build; the raw-frame hashes do not. `exp2_three_way/src/render_scene2.py` loads the macOS font `Times New Roman Bold.ttf` (with a vector fallback), so re-rendering Group B on other systems may differ slightly at the pixel level. All measurements in the paper use the provided normalized clips.

## External models (not redistributed)

| Detector | Source | Revision |
| :--- | :--- | :--- |
| Ateeqq | https://huggingface.co/Ateeqq/ai-vs-human-image-detector | `60e82406916921b823616bee33397baab38af3f0` |
| Organika | https://huggingface.co/Organika/sdxl-detector | `b37fede8562cb72b89ec201c0987f96ba21b518a` |
| UnivFD | backbone `openai/clip-vit-large-patch14` + official head from https://github.com/WisconsinAIVision/UniversalFakeDetect | backbone `32bd64288804d66eefd0ccbe215aa642df71cc41`; head SHA-256 `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847` |
| D3 (our re-implementation) | method: https://github.com/Zig-HS/D3; backbone `microsoft/xclip-base-patch16` | backbone `d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6` |

D3 is **our re-implementation of the training-free D3 statistic**, not the official code.

## Provenance of materials

- Experiment code (Experiments 1 and 2) was written by Gemini 4 Neon in the Antigravity environment.
- Group A clips are existing After Effects works by a professional motion designer, included with the permission of the rights holder.
- Group C clips were generated with Jimeng 2.0 (VIP mode) in November 2026 from text prompts plus reference frames of the Group A clips. The prompts are listed in Appendix B of the paper.

## License

- Code: MIT (see `LICENSE`).
- Results, figures, and the Group B clips: CC BY 4.0 (see `LICENSE-DATA`).
- Group A clips (third-party human work) and Group C clips (generated with a commercial service) are provided for research reproduction only and are **not** covered by CC BY 4.0.
