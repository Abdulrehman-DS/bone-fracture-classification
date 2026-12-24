"""Rotation/flip-invariant near-duplicate audit across the train / val / test splits.

The preprocessing grouped images by MD5, original upload name and a 256-bit difference hash. A difference
hash is not rotation invariant, so a rotated or flipped copy of the same radiograph uploaded under a
different name could still cross splits. Here every *source radiograph* is embedded with an
ImageNet-pretrained network under all 8 dihedral transforms; for each val/test image we take the
maximum cosine similarity to any training image over the 8 views.

Outputs (runs/leakage_audit/): cross_split_pairs.csv, summary.json, top_pairs.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

import common as C

OUT = C.RUNS / "leakage_audit"


@torch.no_grad()
def embed(model, imgs, dev, views):
    out = []
    for i in range(0, len(imgs), 64):
        x = torch.from_numpy(imgs[i:i + 64]).to(dev).float().div(255).unsqueeze(1)
        vs = C.tta_views(x, 8) if views == 8 else [x]
        e = torch.stack([F.normalize(model(C.normalize(v, "imagenet")).float(), dim=1) for v in vs], 1)
        out.append(e.cpu())
    return torch.cat(out)  # (N, V, D)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    m = C.load_manifest()
    # one row per source radiograph, with the split its crops were assigned to
    src = m.groupby(["orig_split", "file"]).agg(split=("split", "first"), group=("group", "first"),
                                                 original_name=("original_name", "first")).reset_index()
    assert (m.groupby(["orig_split", "file"]).split.nunique() == 1).all()
    imgs = np.stack([np.asarray(Image.open(C.RAW / r.orig_split / "images" / r.file).convert("L").resize((224, 224)))
                     for r in src.itertuples()])
    model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0).to(dev).eval()
    E = embed(model, imgs, dev, 8)                      # (N, 8, D)
    ref = E[:, 0]                                       # canonical view
    split = src.split.values
    rows = []
    tr_idx = np.where(split == "train")[0]
    for s in ("val", "test"):
        q_idx = np.where(split == s)[0]
        sims = torch.einsum("qvd,nd->qvn", E[q_idx], ref[tr_idx]).amax(1)   # (Q, Ntrain)
        best, arg = sims.max(1)
        for qi, (b, a) in enumerate(zip(best.tolist(), arg.tolist())):
            rows.append(dict(query_split=s, query_file=src.file.iloc[q_idx[qi]], query_name=src.original_name.iloc[q_idx[qi]],
                             train_file=src.file.iloc[tr_idx[a]], train_name=src.original_name.iloc[tr_idx[a]],
                             cosine=b, q=q_idx[qi], t=tr_idx[a]))
    # within-split baseline: similarity between *different groups* inside the training split
    df = pd.DataFrame(rows).sort_values("cosine", ascending=False)
    df.drop(columns=["q", "t"]).to_csv(OUT / "cross_split_pairs.csv", index=False)
    summary = {"source_radiographs": int(len(src)),
               "per_split": src.split.value_counts().to_dict(),
               "thresholds": {str(t): {s: int(((df.query_split == s) & (df.cosine >= t)).sum()) for s in ("val", "test")}
                              for t in (0.90, 0.93, 0.95, 0.97, 0.99)}}
    C.save_json(summary, OUT / "summary.json")
    print(summary)

    import matplotlib.pyplot as plt
    top = df.head(16)
    fig, axes = plt.subplots(4, 8, figsize=(16, 8.5))
    for k, r in enumerate(top.itertuples()):
        ax1, ax2 = axes.flat[2 * k], axes.flat[2 * k + 1]
        ax1.imshow(imgs[r.q], cmap="gray"); ax2.imshow(imgs[r.t], cmap="gray")
        ax1.set_title(f"{r.query_split}: {r.query_name[:14]}\ncos={r.cosine:.3f}", fontsize=7)
        ax2.set_title(f"train: {r.train_name[:14]}", fontsize=7)
        ax1.axis("off"); ax2.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "top_pairs.png", dpi=110)


if __name__ == "__main__":
    main()
