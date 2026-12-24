"""Predict the fracture type of one or more X-ray crops with the final model (v2: 5 ConvNeXt-T fold models, 8-view TTA).

    python src/predict.py path/to/crop.png [more.png ...]
    python src/predict.py --weights models/M6_final_v2_ensemble --tta 8 crop.png
    python src/predict.py --example 4        # 4 crops from the external FracAtlas folder (never used for training/selection)

Input: a square greyscale (or colour, converted to greyscale) crop around the region of interest, as produced in
preprocessing; it is resized to 224 x 224 with the preprocessing rule (area down, cubic up). The script reads no test-split
data and computes no metrics; it only prints the class probabilities.
Two-stage reading (as in the reports): stage 1 fracture if P(fracture) = 1 - P(no_fracture) >= 0.5; stage 2 = most
likely fracture type. Research prototype - not for clinical use. Runs on GPU if available, otherwise on CPU (slower).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402

DEFAULT_WEIGHTS = C.ROOT / "models" / "M6_final_v2_ensemble"


def find_weights(arg):
    cands = [Path(arg)] if arg else [DEFAULT_WEIGHTS]
    for c in cands:
        if c.is_dir() and sorted(c.glob("*.pt")):
            return sorted(c.glob("*.pt"))
    raise FileNotFoundError("No *.pt checkpoints found; download them from the GitHub release (see README.md) or pass --weights <folder with the final-model .pt files>.")


def load_crop(path, size=224):
    g = np.asarray(Image.open(path).convert("L"))
    if g.shape[0] != g.shape[1]:                       # centre-crop to a square, as the preprocessing crops are square
        s = min(g.shape); y0, x0 = (g.shape[0] - s) // 2, (g.shape[1] - s) // 2
        g = g[y0:y0 + s, x0:x0 + s]
    if g.shape[0] != size:
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA if g.shape[0] > size else cv2.INTER_CUBIC)
    return g


@torch.no_grad()
def predict(paths, weights, tta=8):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(np.stack([load_crop(p) for p in paths]))[:, None].to(dev).float().div_(255)
    probs = 0
    for w in weights:
        model, norm, _ = load_checkpoint(w, dev)
        p = 0
        views = C.tta_views(X, tta)
        for v in views:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = p + F.softmax(model(C.normalize(v, norm)).float(), 1)
        probs = probs + (p / len(views)).cpu().numpy()
        del model
    return probs / len(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--weights", default="", help="folder with the final-model .pt files")
    ap.add_argument("--tta", type=int, default=8, choices=[1, 2, 4, 8])
    ap.add_argument("--example", type=int, default=0, help="predict N crops from the external FracAtlas folder")
    a = ap.parse_args()
    paths = list(a.images)
    if a.example:
        ext = C.PROCESSED / "external_fracatlas"
        if not ext.exists():
            ap.error("the FracAtlas example crops are missing: create them with notebooks/00_crop_generation.ipynb, or pass your own image")
        paths += sorted((ext / "fracture").glob("*.png"))[: (a.example + 1) // 2] + sorted((ext / "no_fracture").glob("*.png"))[: a.example // 2]
    if not paths:
        ap.error("give image paths or --example N")
    weights = find_weights(a.weights)
    print(f"{len(weights)} model(s), TTA x{a.tta}")
    probs = predict(paths, weights, a.tta)
    for path, p in zip(paths, probs):
        pf = 1 - p[C.NORMAL_IDX]
        top = np.argsort(p)[::-1]
        types = [i for i in top if i != C.NORMAL_IDX]
        stage1 = "fracture" if pf >= 0.5 else "no fracture"
        print(f"\n{Path(path).name}: stage 1 = {stage1} (P(fracture) = {pf:.3f}); most likely type = {C.CLASSES[types[0]]}")
        print("   top-2: " + ", ".join(f"{C.CLASSES[i]} {p[i]:.3f}" for i in top[:2]))
        print("   all:   " + ", ".join(f"{c} {p[i]:.3f}" for i, c in enumerate(C.CLASSES)))


if __name__ == "__main__":
    main()
