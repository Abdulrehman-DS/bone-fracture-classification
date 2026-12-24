"""Shared paths, class definitions, data caching and GPU augmentation for the bone-fracture project.

All experiments import from this module so that every model sees
exactly the same split membership, label encoding and preprocessing.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTRACTED = DATA / "extracted"
PROCESSED = EXTRACTED / "processed"          # preprocessing output (224x224 PNG crops + manifest)
RAW = EXTRACTED / "raw"                      # Roboflow export (train/valid/test with YOLO labels)
CACHE = DATA / "cache"
RUNS = ROOT / "runs"                         # one folder per experiment (history, metrics, checkpoint)
MODELS = ROOT / "models"

CLASSES = ["comminuted", "greenstick", "oblique", "spiral", "transverse", "no_fracture"]
NORMAL_IDX = CLASSES.index("no_fracture")
SPLITS = ["train", "val", "test"]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(PROCESSED / "manifest.csv")
    m["label"] = m["cls"].map({c: i for i, c in enumerate(CLASSES)})
    return m


def _render(gray: np.ndarray, x0: int, y0: int, side: int, size: int) -> np.ndarray:
    """Exactly the preprocessing rendering rule (area interpolation down, cubic up)."""
    patch = gray[y0:y0 + side, x0:x0 + side]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(patch, (size, size), interpolation=interp)


def build_cache(size: int = 224, from_raw: bool | None = None) -> Path:
    """Cache all 7,394 crops as one uint8 array (N, size, size) plus labels/split/group.

    size == 224 reads the preprocessing PNGs as-is when they are available. Any other size re-renders every crop from the raw
    Roboflow image with the *same* crop rectangle recorded in manifest.csv, so split membership and
    crop geometry are identical; only the pixel resolution changes.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"crops_{size}.npz"
    if out.exists():
        return out
    m = load_manifest()
    from_raw = (size != 224 or not (PROCESSED / "train").exists()) if from_raw is None else from_raw
    imgs = np.zeros((len(m), size, size), dtype=np.uint8)
    if not from_raw:
        for i, p in enumerate(m.out_path):
            imgs[i] = np.asarray(Image.open(PROCESSED / p).convert("L"))
    else:
        raw_split = {"train": "train", "valid": "valid", "test": "test"}
        for path, g in m.groupby(["orig_split", "file"]):
            src = RAW / raw_split[path[0]] / "images" / path[1]
            gray = np.asarray(Image.open(src).convert("L"))
            for idx, r in g.iterrows():
                imgs[idx] = _render(gray, int(r.x0), int(r.y0), int(r.side), size)
    np.savez(out, images=imgs, labels=m.label.values.astype(np.int64), split=np.array(m.split.tolist(), dtype="U8"),
             group=m.group.values.astype(np.int64), crop_id=np.array(m.crop_id.tolist(), dtype="U32"),
             side=m.side.values.astype(np.int64))
    return out


def load_cache(size: int = 224) -> dict:
    d = np.load(build_cache(size), allow_pickle=False)
    d = {k: d[k] for k in d.files}
    d["quarantined"] = quarantine_mask(d["crop_id"])
    return d


QUARANTINE = RUNS / "leakage_audit" / "quarantine.csv"


def merged_groups(groups: np.ndarray, min_inliers: int = 20) -> np.ndarray:
    """Preprocessing duplicate groups, additionally merged along every audit-confirmed duplicate pair, so that
    cross-validation folds never separate two copies of the same radiograph."""
    vp = pd.read_csv(RUNS / "leakage_audit" / "verified_pairs.csv")
    vp = vp[vp.inliers >= min_inliers]
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(vp.q_group, vp.r_group):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    return np.array([find(int(g)) for g in groups])


def cv_folds(d: dict, k: int = 5, seed: int = 42) -> np.ndarray:
    """Fold index (0..k-1) for every train+val crop (-1 for test), stratified by class, grouped by merged group."""
    from sklearn.model_selection import StratifiedGroupKFold
    pool = np.isin(d["split"], ["train", "val"])
    g = merged_groups(d["group"])
    fold = np.full(len(pool), -1)
    idx = np.where(pool)[0]
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, hold) in enumerate(sgkf.split(idx, d["labels"][idx], g[idx])):
        fold[idx[hold]] = f
    return fold


def quarantine_mask(crop_ids: np.ndarray) -> np.ndarray:
    """True for val/test crops whose source radiograph is a verified duplicate of a training radiograph
    (see audit_leakage.py / audit_verify.py). These are excluded from the cleaned val/test sets."""
    if not QUARANTINE.exists():
        raise FileNotFoundError("run src/audit_leakage.py and src/audit_verify.py first")
    q = set(pd.read_csv(QUARANTINE).crop_id)
    return np.array([c in q for c in crop_ids])


def load_external(size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """FracAtlas external check set (binary: 1 = fracture, 0 = no fracture). Never used for training."""
    ext = PROCESSED / "external_fracatlas"
    xs, ys = [], []
    for lab, sub in [(1, "fracture"), (0, "no_fracture")]:
        for p in sorted((ext / sub).glob("*.png")):
            g = np.asarray(Image.open(p).convert("L"))
            if g.shape[0] != size:
                g = cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC if size > g.shape[0] else cv2.INTER_AREA)
            xs.append(g)
            ys.append(lab)
    return np.stack(xs), np.array(ys)


# ----------------------------------------------------------------------------------------------
# Preprocessing helpers
# ----------------------------------------------------------------------------------------------
def apply_clahe(images: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return np.stack([c.apply(im) for im in images])


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 (N,H,W) -> float tensor (N,1,H,W) in [0,1] (kept on CPU, pinned)."""
    return torch.from_numpy(images).unsqueeze(1)


def normalize(x: torch.Tensor, mode: str, train_mean: float = 0.51754, train_std: float = 0.30184) -> torch.Tensor:
    """x: float (B,1,H,W) in [0,1]. 'imagenet' replicates to 3 channels with ImageNet statistics."""
    if mode == "imagenet":
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x.expand(-1, 3, -1, -1) - mean) / std
    if mode == "dataset":
        return (x - train_mean) / train_std
    raise ValueError(mode)


# ----------------------------------------------------------------------------------------------
# Batched GPU augmentation (training split only)
# ----------------------------------------------------------------------------------------------
class GPUAugment:
    """Geometric + photometric augmentation applied to a whole batch on the GPU.

    Geometry: rotation, isotropic scale, small translation, horizontal and vertical flips. Rotating or
    flipping turns the bone and the fracture line together, so the angle of the line relative to the
    bone (which defines transverse / oblique / spiral) is preserved. Borders use reflection-free
    'border' padding (edge replication), as in preprocessing, to avoid drawing fake bone edges.
    Photometric: brightness, contrast, gamma, Gaussian noise, Gaussian blur; optional random erasing.
    """

    def __init__(self, level: str = "strong"):
        self.level = level
        self.rot90 = False
        if level == "light":       # the baseline policy
            self.rot, self.scale, self.trans, self.vflip = 15.0, (0.9, 1.1), 0.0, False
            self.bc, self.gamma, self.noise, self.blur, self.erase = 0.15, 0.0, 0.0, 0.0, 0.0
        elif level == "strong":
            # exact 90-degree rotations + both flips cover every orientation without the smeared corners a
            # large continuous rotation creates; a small continuous rotation adds in-between angles
            self.rot, self.scale, self.trans, self.vflip, self.rot90 = 20.0, (0.85, 1.2), 0.06, True, True
            self.bc, self.gamma, self.noise, self.blur, self.erase = 0.25, 0.25, 0.03, 0.2, 0.25
        elif level == "none":
            self.rot = None
        else:
            raise ValueError(level)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot is None:
            return x
        B, _, H, W = x.shape
        dev = x.device
        if self.rot90:
            k = torch.randint(0, 4, (B,), device=dev)
            x = torch.where((k == 1).view(B, 1, 1, 1), x.rot90(1, (2, 3)), x)
            x = torch.where((k == 2).view(B, 1, 1, 1), x.rot90(2, (2, 3)), x)
            x = torch.where((k == 3).view(B, 1, 1, 1), x.rot90(3, (2, 3)), x)
        ang = (torch.rand(B, device=dev) * 2 - 1) * self.rot * np.pi / 180
        s = torch.empty(B, device=dev).uniform_(*self.scale)
        fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0) if self.vflip else torch.ones(B, device=dev)
        tx = (torch.rand(B, device=dev) * 2 - 1) * self.trans * 2
        ty = (torch.rand(B, device=dev) * 2 - 1) * self.trans * 2
        cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
        theta = torch.stack([torch.stack([cos * fx, -sin * fy, tx], 1), torch.stack([sin * fx, cos * fy, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # photometric (on [0,1] intensities)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.bc
        b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.bc * 0.5
        x = ((x - m) * c + m + b).clamp(0, 1)
        if self.gamma:
            g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * self.gamma)
            x = x.clamp_min(1e-6) ** g
        if self.blur:
            sel = torch.rand(B, device=dev) < self.blur
            if sel.any():
                k = torch.tensor([1., 4., 6., 4., 1.], device=dev)
                k = (k[:, None] * k[None, :]) / 256
                xb = F.conv2d(F.pad(x[sel], (2, 2, 2, 2), mode="replicate"), k.view(1, 1, 5, 5))
                x[sel] = xb
        if self.noise:
            x = x + torch.randn_like(x) * self.noise * torch.rand(B, 1, 1, 1, device=dev)
        x = x.clamp(0, 1)
        if self.erase:
            sel = torch.nonzero(torch.rand(B, device=dev) < self.erase).flatten().tolist()
            for i in sel:
                eh, ew = int(H * np.random.uniform(0.1, 0.3)), int(W * np.random.uniform(0.1, 0.3))
                y0, x0 = np.random.randint(0, H - eh), np.random.randint(0, W - ew)
                x[i, :, y0:y0 + eh, x0:x0 + ew] = torch.rand(1, device=dev)
        return x


def mix_batch(x: torch.Tensor, y: torch.Tensor, num_classes: int, mixup: float, cutmix: float, prob: float):
    """Mixup / CutMix (one of the two, chosen at random) with soft targets."""
    yt = F.one_hot(y, num_classes).float()
    if prob <= 0 or np.random.rand() > prob:
        return x, yt
    perm = torch.randperm(x.size(0), device=x.device)
    use_cut = cutmix > 0 and (mixup <= 0 or np.random.rand() < 0.5)
    if use_cut:
        lam = np.random.beta(cutmix, cutmix)
        H, W = x.shape[2:]
        rh, rw = int(H * np.sqrt(1 - lam)), int(W * np.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1 = np.clip(cy - rh // 2, 0, H), np.clip(cy + rh // 2, 0, H)
        x0, x1 = np.clip(cx - rw // 2, 0, W), np.clip(cx + rw // 2, 0, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    else:
        lam = np.random.beta(mixup, mixup)
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * yt + (1 - lam) * yt[perm]


def tta_views(x: torch.Tensor, n: int) -> list[torch.Tensor]:
    """Deterministic test-time views: identity, flips, 90-degree rotations (all label-preserving)."""
    views = [x, x.flip(3), x.flip(2), x.rot90(1, (2, 3)), x.rot90(3, (2, 3)), x.rot90(2, (2, 3)),
             x.flip(3).rot90(1, (2, 3)), x.flip(3).rot90(3, (2, 3))]
    return views[:max(1, n)]


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
