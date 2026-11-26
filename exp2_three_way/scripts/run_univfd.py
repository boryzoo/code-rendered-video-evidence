#!/usr/bin/env python3
"""
Add UnivFD (CVPR 2023, Ojha et al., CLIP ViT-L/14 + pretrained linear probe)
to Experiment 2 detector_results.json.
"""

import json
import subprocess
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

EXP2 = Path(__file__).resolve().parents[1]
NORM_DIR = EXP2 / "videos_normalized"
OUT_DIR = EXP2 / "results"
WEIGHTS_PATH = OUT_DIR / "univfd_fc_weights.pth"
WEIGHTS_URL = "https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def probe_dims(mp4_path: Path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(mp4_path)
    ]
    w, h = map(int, subprocess.check_output(cmd, text=True).strip().split("x"))
    return w, h


def load_rgb_frames(mp4_path: Path, n_sample: int = 20):
    w, h = probe_dims(mp4_path)
    raw = subprocess.check_output(
        ["ffmpeg", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stderr=subprocess.DEVNULL,
    )
    n_total = len(raw) // (w * h * 3)
    arr = np.frombuffer(raw[: n_total * w * h * 3], dtype=np.uint8).reshape(n_total, h, w, 3)
    interior = arr[5:-5] if n_total > 20 else arr
    idxs = np.linspace(0, len(interior) - 1, min(n_sample, len(interior)), dtype=int)
    return [Image.fromarray(interior[i]) for i in idxs]


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS_PATH.exists():
        print(f"Downloading UnivFD linear probe -> {WEIGHTS_PATH}")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)

    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    fc = torch.nn.Linear(768, 1)
    fc.load_state_dict(state)
    fc = fc.to(DEVICE).eval()

    model_id = "openai/clip-vit-large-patch14"
    print(f"Loading {model_id} on {DEVICE} ...")
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()

    scores = {}
    for p in sorted(NORM_DIR.glob("*.mp4")):
        frames = load_rgb_frames(p, n_sample=20)
        probs = []
        for im in frames:
            inputs = processor(images=im, return_tensors="pt").to(DEVICE)
            # UnivFD uses unnormalized penultimate CLIP ViT-L/14 image features (768-dim)
            feats = model.get_image_features(**inputs)
            logit = fc(feats).squeeze().item()
            p_ai = float(1.0 / (1.0 + np.exp(-logit)))
            probs.append(p_ai)
        scores[p.stem] = {
            "mean_p_ai": round(float(np.mean(probs)), 4),
            "std_p_ai": round(float(np.std(probs)), 4),
            "max_p_ai": round(float(np.max(probs)), 4),
            "per_frame": [round(x, 4) for x in probs],
        }
        print(f"  {p.stem}: UnivFD mean P(AI) = {scores[p.stem]['mean_p_ai']:.4f} +/- {scores[p.stem]['std_p_ai']:.4f}")

    det_json = OUT_DIR / "detector_results.json"
    data = json.loads(det_json.read_text(encoding="utf-8"))
    data["detectors"]["UnivFD_clip"] = scores
    det_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated {det_json} with UnivFD_clip")


if __name__ == "__main__":
    main()
