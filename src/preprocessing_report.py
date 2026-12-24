"""Tables and figures for the preprocessing / data-preparation report.

Recomputes everything from data/extracted (preprocessing crops + manifest) and runs/leakage_audit.
Outputs: reports/figures/m3/*.png, reports/tables/m3/*.csv, reports/tables/m3/summary.json
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C
from plotstyle import apply_style, PALETTE

FIG = C.ROOT / "reports" / "figures" / "m3"
TAB = C.ROOT / "reports" / "tables" / "m3"


def main():
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    m = C.load_manifest()
    d = C.load_cache(224)
    m["quarantined"] = d["quarantined"]
    cfg = json.loads((C.PROCESSED / "preprocessing_config.json").read_text())

    # ---- split tables (original and cleaned)
    full = m.pivot_table(index="cls", columns="split", values="crop_id", aggfunc="count").reindex(index=C.CLASSES, columns=C.SPLITS)
    clean = m[~m.quarantined].pivot_table(index="cls", columns="split", values="crop_id", aggfunc="count").reindex(index=C.CLASSES, columns=C.SPLITS)
    for t in (full, clean):
        t.loc["Total"] = t.sum()
        t["total"] = t.sum(1)
    full.to_csv(TAB / "split_counts_full.csv"); clean.to_csv(TAB / "split_counts_clean.csv")
    groups = m.groupby("split").group.nunique().reindex(C.SPLITS)
    radiographs = m.groupby("split").file.nunique().reindex(C.SPLITS)
    originals = m.groupby("split").original_name.nunique().reindex(C.SPLITS)

    # ---- shortcut audit (fracture vs no_fracture from non-fracture image statistics), grouped CV
    m["scale"] = m.side / np.minimum(m.img_w, m.img_h)
    feats = ["side", "scale", "crop_mean", "crop_std", "bright_frac"]
    y = (m.cls != "no_fracture").astype(int)
    cv = GroupKFold(5)
    auc_all = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), m[feats], y,
                              groups=m.group, cv=cv, scoring="roc_auc")
    rows = [("All five together", f"{auc_all.mean():.3f} ± {auc_all.std():.3f}")]
    single = {}
    for f in feats:
        a = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), m[[f]], y,
                            groups=m.group, cv=cv, scoring="roc_auc").mean()
        single[f] = max(a, 1 - a)
        rows.append((f, f"{single[f]:.3f}"))
    pd.DataFrame(rows, columns=["features", "roc_auc"]).to_csv(TAB / "shortcut_audit.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    for ax, f in zip(axes, ["side", "crop_mean", "crop_std", "bright_frac"]):
        for lab, sub, c in (("fracture", m[m.cls != "no_fracture"], PALETTE[0]), ("no_fracture", m[m.cls == "no_fracture"], PALETTE[1])):
            ax.hist(sub[f], bins=30, alpha=0.55, density=True, label=lab, color=c)
        ax.set_title(f)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "shortcut_audit.png"); plt.close(fig)

    # ---- sample crops per class
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(6, 6, figsize=(9, 9.4))
    for r, c in enumerate(C.CLASSES):
        idx = rng.choice(np.where((d["labels"] == r) & (d["split"] == "train"))[0], 6, replace=False)
        for k, i in enumerate(idx):
            ax = axes[r, k]; ax.imshow(d["images"][i], cmap="gray", vmin=0, vmax=255); ax.axis("off")
            if k == 0:
                ax.set_title(c, loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "sample_crops.png"); plt.close(fig)

    # ---- augmentation previews: light (baseline) and strong (final recipe)
    torch.manual_seed(0); np.random.seed(0)
    picks = [np.where((d["labels"] == r) & (d["split"] == "train"))[0][5] for r in range(6)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = C.to_tensor(d["images"][picks]).float().to(dev) / 255
    for level in ("light", "strong"):
        aug = C.GPUAugment(level)
        fig, axes = plt.subplots(6, 6, figsize=(9, 9.4))
        for k in range(6):
            xa = x if k == 0 else aug(x.clone())
            for r in range(6):
                ax = axes[r, k]; ax.imshow(xa[r, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1); ax.axis("off")
                if k == 0:
                    ax.set_title(f"{C.CLASSES[r]} (original)", loc="left", fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / f"augmentation_{level}.png"); plt.close(fig)
    # mixup / cutmix illustration
    xm = x[:4]
    yb = torch.arange(4).to(dev)
    np.random.seed(3)
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.3))
    for k, (mx, cm) in enumerate(((0.4, 0.0), (0.4, 0.0), (0.0, 1.0), (0.0, 1.0))):
        xx, tt = C.mix_batch(xm, yb, 6, mx, cm, 1.0)
        axes[k].imshow(xx[0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1); axes[k].axis("off")
        top = torch.topk(tt[0], 2)
        axes[k].set_title(("MixUp" if mx else "CutMix") + "\n" + ", ".join(f"{C.CLASSES[i][:6]} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())), fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "mixup_cutmix.png"); plt.close(fig)

    # ---- CLAHE preview
    cl = C.apply_clahe(d["images"][picks[:4]])
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.2))
    for k in range(4):
        axes[0, k].imshow(d["images"][picks[k]], cmap="gray"); axes[0, k].axis("off")
        axes[1, k].imshow(cl[k], cmap="gray"); axes[1, k].axis("off")
    axes[0, 0].set_title("original", loc="left", fontsize=8); axes[1, 0].set_title("CLAHE (clip 2.0, 8x8)", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "clahe_preview.png"); plt.close(fig)

    # ---- leakage audit: confirmed cross-split duplicate examples (source radiographs)
    vp = pd.read_csv(C.RUNS / "leakage_audit" / "verified_pairs.csv")
    dup = vp[vp.inliers >= 20].sort_values("inliers", ascending=False).drop_duplicates(["q_name", "r_name"])
    show = dup.drop_duplicates("q_name").head(6)
    src = {r.file: r.orig_split for r in m.itertuples()}
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.6))
    for k, r in enumerate(show.itertuples()):
        for row, f, nm, s in ((0, r.q_file, r.q_name, r.query_split), (1, r.r_file, r.r_name, r.ref_split)):
            ax = axes[row, k]
            ax.imshow(Image.open(C.RAW / src[f] / "images" / f).convert("L"), cmap="gray"); ax.axis("off")
            ax.set_title(f"{s}: {nm[:16]}" + (f"\n{r.inliers} SIFT inliers" if row == 0 else ""), fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "leakage_examples.png"); plt.close(fig)
    dup[["query_split", "ref_split", "q_name", "r_name", "cosine", "inliers"]].to_csv(TAB / "confirmed_duplicate_pairs.csv", index=False)

    # ---- crop size distribution by class
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.boxplot([m[m.cls == c].side for c in C.CLASSES], tick_labels=C.CLASSES, showfliers=False)
    ax.axhline(224, color=PALETTE[1], ls="--", lw=1); ax.text(6.4, 230, "224 px model input", ha="right", fontsize=7.5, color=PALETTE[1])
    ax.set_ylabel("Crop side in source image (px)"); ax.set_title("Crop size before resizing")
    fig.tight_layout(); fig.savefig(FIG / "crop_sizes.png"); plt.close(fig)

    summ = dict(n_crops=int(len(m)), n_source_radiographs=int(m.file.nunique()), n_groups=int(m.group.nunique()),
                largest_group_crops=int(m.groupby("group").size().max()),
                groups_per_split=groups.to_dict(), radiographs_per_split=radiographs.to_dict(), originals_per_split=originals.to_dict(),
                split_share_full={s: float(full.loc["Total", s] / full.loc["Total", "total"]) for s in C.SPLITS},
                quarantined=json.loads((C.RUNS / "leakage_audit" / "quarantine_summary.json").read_text()),
                shortcut_auc_all=float(auc_all.mean()), shortcut_auc_std=float(auc_all.std()), shortcut_single=single,
                train_mean=cfg["train_mean"], train_std=cfg["train_std"], class_weights=cfg["class_weights"],
                crops_side_median={c: float(m[m.cls == c].side.median()) for c in C.CLASSES},
                share_crops_upscaled=float((m.side < 224).mean()),
                fracture_side_median=float(m[m.cls != "no_fracture"].side.median()),
                normal_side_median=float(m[m.cls == "no_fracture"].side.median()))
    (TAB / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "quarantined"}, indent=1, default=float))
    print(full, clean, sep="\n\n")


if __name__ == "__main__":
    main()
