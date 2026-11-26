# Experiment 1: Constructive Zero-Divergence Instance

Two structurally distinct programs implement the same specification (`spec.txt`) and are rendered through the same deterministic pipeline (Pillow + FFmpeg bit-exact H.264).

- `human_authored.py`: Implementation H, an imperative, loop-based reference implementation. (The file name is historical; see below.)
- `llm_generated.py`: Implementation M, a declarative implementation built from dataclasses and small functions.
- `verify_zero_divergence.py`: renders both and compares source similarity, raw RGB frame SHA-256 hashes, pixel L1/L2 error, MP4 container SHA-256, and decoded-frame hashes.

Both programs were written by Gemini 4 Neon (Antigravity) within a single session, with naming, structure, and style deliberately kept apart. They were not written blind to each other. The argument needs only two structurally distinct programs with identical output.

## Run

```bash
python3 verify_zero_divergence.py
```

## Results (`output/exp1_results.json`)

- Source character similarity 0.094; line-set Jaccard 0.0556
- Raw RGB frames: 75/75 identical SHA-256; max L1/L2 error 0.0
- MP4 containers: byte-identical (SHA-256 `92a3e0078c628846cb93e71f9c1e7d83a282801f25fa04d712385f07fbb33fb9`); decoded frames 75/75 identical
- TV = 0, JSD = 0; Bayes-optimal pixel-only classifier accuracy 0.5
