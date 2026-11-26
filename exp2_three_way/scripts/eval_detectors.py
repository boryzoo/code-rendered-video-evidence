#!/usr/bin/env python3
"""
Experiment 2 Public AI Detector Evaluation (runs in conda env `cosyvoice`, Apple M1 MPS/CPU):
  1. Ateeqq/ai-vs-human-image-detector (SigLIP, frame-level AI vs Human probability)
  2. Organika/sdxl-detector (Swin, frame-level modern diffusion detector)
  3. D3 (ICCV 2025, training-free 2nd-order temporal feature volatility via microsoft/xclip-base-patch16)

Evaluates every normalized video in `exp2_three_way/videos_normalized/`, skipping the first & last
5 frames so fade-ins and I2V reference frames do not bias scores.
"""

import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoModel, AutoProcessor

EXP2 = Path(__file__).resolve().parents[1]
NORM_DIR = EXP2 / "videos_normalized"
OUT_DIR = EXP2 / "results"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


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


def load_rgb_frames(mp4_path: Path, n_sample: int = 20):
    w, h = probe_dims(mp4_path)
    cmd = [
        "ffmpeg", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    n_total = len(raw) // (w * h * 3)
    arr = np.frombuffer(raw[: n_total * w * h * 3], dtype=np.uint8).reshape(n_total, h, w, 3)
    # Skip boundary frames (first/last 5)
    interior = arr[5:-5] if n_total > 20 else arr
    idxs = np.linspace(0, len(interior) - 1, min(n_sample, len(interior)), dtype=int)
    return [Image.fromarray(interior[i]) for i in idxs]


def find_ai_label_index(id2label: dict) -> int:
    for k, v in id2label.items():
        vl = str(v).lower()
        if any(tok in vl for tok in ("ai", "fake", "artificial", "generated", "sdxl")):
            return int(k)
    return 0


@torch.no_grad()
def run_hf_image_detector(model_id: str, video_frames: dict):
    print(f"\n[Detector] Loading {model_id} on {DEVICE} ...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).to(DEVICE).eval()
    ai_idx = find_ai_label_index(model.config.id2label)
    print(f"  id2label={model.config.id2label} -> ai_idx={ai_idx}")

    scores = {}
    for name, frames in video_frames.items():
        probs = []
        for im in frames:
            inputs = processor(images=im, return_tensors="pt").to(DEVICE)
            logits = model(**inputs).logits
            p_ai = torch.softmax(logits, dim=-1)[0, ai_idx].item()
            probs.append(float(p_ai))
        scores[name] = {
            "mean_p_ai": round(float(np.mean(probs)), 4),
            "std_p_ai": round(float(np.std(probs)), 4),
            "max_p_ai": round(float(np.max(probs)), 4),
            "per_frame": [round(x, 4) for x in probs],
        }
        print(f"  {name}: mean P(AI) = {scores[name]['mean_p_ai']:.4f} +/- {scores[name]['std_p_ai']:.4f}")
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return scores


@torch.no_grad()
def run_d3_xclip(video_frames: dict, model_id: str = "microsoft/xclip-base-patch16"):
    """
    Training-free D3 (ICCV 2025) second-order temporal feature volatility:
    Extract L2-normalized frame embeddings e_t via X-CLIP vision encoder,
    compute 1st-order cosine step d1_t = ||e_{t+1} - e_t||_2 and
    2nd-order temporal acceleration volatility = std(d1_{t+1} - d1_t) / (mean(d1) + eps)
    as well as raw 2nd-order feature residual ||e_{t+1} - 2 e_t + e_{t-1}||_2.
    """
    print(f"\n[Detector] Loading D3 backbone {model_id} on {DEVICE} ...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
    vision = model.vision_model

    scores = {}
    image_proc = processor.image_processor
    n_req = getattr(model.config.vision_config, "num_frames", 8)
    for name, frames in video_frames.items():
        # Sample exact multiple of n_req (16 frames = 2 clips of 8)
        target_n = n_req * 2
        idxs = np.linspace(0, len(frames) - 1, target_n, dtype=int)
        sub_frames = [frames[i] for i in idxs]
        inputs = image_proc(images=sub_frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(DEVICE)
        if pixel_values.ndim == 5:
            pixel_values = pixel_values.reshape(-1, *pixel_values.shape[-3:])
        out = vision(pixel_values=pixel_values)
        emb = out.pooler_output
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
        E = emb.cpu().numpy()  # (16, D)
        d1_vec = E[1:] - E[:-1]
        d2_vec = E[2:] - 2.0 * E[1:-1] + E[:-2]
        d1_norm = np.linalg.norm(d1_vec, axis=-1)
        d2_norm = np.linalg.norm(d2_vec, axis=-1)
        vol = float(np.std(d1_norm[1:] - d1_norm[:-1]))
        rel_vol = float(vol / (np.mean(d1_norm) + 1e-8))
        scores[name] = {
            "d1_mean": round(float(np.mean(d1_norm)), 5),
            "d2_mean": round(float(np.mean(d2_norm)), 5),
            "d3_volatility": round(vol, 5),
            "d3_rel_volatility": round(rel_vol, 5),
        }
        print(f"  {name}: D3 volatility={vol:.5f}, d2_mean={scores[name]['d2_mean']:.5f}")
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return scores


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(NORM_DIR.glob("*.mp4"))
    if not mp4s:
        raise RuntimeError(f"No normalized videos in {NORM_DIR}. Run normalize_videos.py first.")

    video_frames = {}
    for p in mp4s:
        video_frames[p.stem] = load_rgb_frames(p, n_sample=20)

    results = {
        "device": DEVICE,
        "detectors": {
            "Ateeqq_siglip": run_hf_image_detector("Ateeqq/ai-vs-human-image-detector", video_frames),
            "Organika_sdxl": run_hf_image_detector("Organika/sdxl-detector", video_frames),
            "D3_xclip": run_d3_xclip(video_frames),
        },
    }
    out_json = OUT_DIR / "detector_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detector results -> {out_json}")


if __name__ == "__main__":
    main()
