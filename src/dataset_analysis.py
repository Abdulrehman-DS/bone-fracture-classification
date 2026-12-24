"""Dataset analysis recomputed directly from the raw Roboflow export.

Outputs go to reports/figures/m2 and reports/tables/m2 (CSV + PNG), plus reports/tables/m2/summary.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

import common as C
from plotstyle import apply_style, PALETTE, CLASS_COLORS

FIG = C.ROOT / "reports" / "figures" / "m2"
TAB = C.ROOT / "reports" / "tables" / "m2"
FRACTURES = C.CLASSES[:5]


def name_class(orig):
    w = "".join(ch for ch in orig.lower().split("_")[0] if ch.isalpha())
    return w if w in FRACTURES else ""


def main():
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    names = yaml.safe_load((C.RAW / "data.yaml").read_text())["names"]
    img_rows, box_rows = [], []
    for split in ("train", "valid", "test"):
        for p in sorted((C.RAW / split / "images").iterdir()):
            im = Image.open(p)
            orig = p.name.split(".rf.")[0]
            rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
            gray_content = bool(np.abs(rgb[..., 0] - rgb[..., 1]).max() <= 10 and np.abs(rgb[..., 0] - rgb[..., 2]).max() <= 10)
            lab = C.RAW / split / "labels" / (p.stem + ".txt")
            boxes = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            img_rows.append(dict(split=split, file=p.name, original_name=orig, name_class=name_class(orig),
                                 origin="screenshot" if orig.lower().startswith("screenshot") else ("named by class" if name_class(orig) else "other"),
                                 width=im.width, height=im.height, format=im.format, mode=im.mode,
                                 kb=p.stat().st_size / 1024, md5=hashlib.md5(p.read_bytes()).hexdigest(),
                                 gray_content=gray_content, n_boxes=len(boxes),
                                 classes="|".join(sorted({names[int(b[0])] for b in boxes}))))
            for b in boxes:
                _, xc, yc, w, h = map(float, b)
                box_rows.append(dict(split=split, file=p.name, cls=names[int(b[0])], w_px=w * im.width,
                                     h_px=h * im.height, area_frac=w * h))
    imgs, boxes = pd.DataFrame(img_rows), pd.DataFrame(box_rows)
    imgs.to_csv(TAB / "images.csv", index=False)
    boxes.to_csv(TAB / "boxes.csv", index=False)

    # --- class distribution of boxes
    bc = boxes.cls.value_counts().reindex(FRACTURES)
    t1 = pd.DataFrame({"boxes": bc, "share_%": (100 * bc / bc.sum()).round(2),
                       "images_with_class": [imgs.classes.str.contains(c).sum() for c in FRACTURES]})
    t1.loc["Total"] = [bc.sum(), 100.0, len(imgs)]
    t1.to_csv(TAB / "boxes_per_class.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(FRACTURES, bc.values, color=[CLASS_COLORS[c] for c in FRACTURES])
    for i, v in enumerate(bc.values):
        ax.text(i, v + 15, f"{v:,}", ha="center", fontsize=9)
    ax.set_ylabel("Bounding boxes"); ax.set_title("Fracture boxes per class (all given splits)")
    fig.tight_layout(); fig.savefig(FIG / "boxes_per_class.png"); plt.close(fig)

    # --- boxes per image, given split, sizes
    bpi = imgs.n_boxes.value_counts().sort_index()
    pd.DataFrame({"images": bpi, "share_%": (100 * bpi / bpi.sum()).round(2)}).to_csv(TAB / "boxes_per_image.csv")
    gs = imgs.split.value_counts().reindex(["train", "valid", "test"])
    pd.DataFrame({"files": gs, "share_%": (100 * gs / gs.sum()).round(2)}).to_csv(TAB / "given_split.csv")
    sizes = imgs.assign(size=imgs.width.astype(str) + "x" + imgs.height.astype(str))["size"].value_counts()
    box_sz = boxes.groupby("cls").agg(median_w=("w_px", "median"), median_h=("h_px", "median"),
                                      median_area_pct=("area_frac", lambda s: 100 * s.median())).reindex(FRACTURES).round(1)
    box_sz.to_csv(TAB / "box_sizes.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    data = [np.sqrt(boxes[boxes.cls == c].area_frac) * 100 for c in FRACTURES]
    bp = ax.boxplot(data, tick_labels=FRACTURES, showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], FRACTURES):
        patch.set_facecolor(CLASS_COLORS[c]); patch.set_alpha(0.8)
    ax.set_ylabel("Box side, % of image side (sqrt of area)"); ax.set_title("Fracture box size by class")
    fig.tight_layout(); fig.savefig(FIG / "box_size_by_class.png"); plt.close(fig)

    # --- provenance and label consistency
    per_name = imgs.groupby("original_name").size()
    nc = imgs[imgs.name_class != ""]
    agree = nc.apply(lambda r: r.name_class in r.classes.split("|"), axis=1)
    lab = pd.DataFrame({"files": nc.groupby("name_class").size(),
                        "box_label_agrees": nc[agree].groupby("name_class").size(),
                        "box_label_disagrees": nc[~agree].groupby("name_class").size()}).reindex(FRACTURES).fillna(0).astype(int)
    lab.loc["Total"] = lab.sum()
    lab.to_csv(TAB / "name_vs_label.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(per_name.values, bins=np.arange(1, per_name.max() + 2) - 0.5, color=PALETTE[0])
    ax.set_xlabel("Exported files per original upload name"); ax.set_ylabel("Original names")
    ax.set_title(f"{len(imgs):,} files come from {len(per_name):,} original upload names")
    fig.tight_layout(); fig.savefig(FIG / "copies_per_original.png"); plt.close(fig)

    # --- example grid
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(5, 4, figsize=(7.2, 9))
    for r, c in enumerate(FRACTURES):
        pool = boxes[boxes.cls == c].file.unique()
        for k, f in enumerate(rng.choice(pool, 4, replace=False)):
            row = imgs[imgs.file == f].iloc[0]
            im = Image.open(C.RAW / row.split / "images" / f).convert("L")
            ax = axes[r, k]; ax.imshow(im, cmap="gray"); ax.axis("off")
            for b in boxes[boxes.file == f].itertuples():
                lb = [l.split() for l in (C.RAW / row.split / "labels" / (Path(f).stem + ".txt")).read_text().splitlines()]
            for l in lb:
                cls = names[int(l[0])]; xc, yc, w, h = [float(v) for v in l[1:5]]
                ax.add_patch(plt.Rectangle(((xc - w / 2) * im.width, (yc - h / 2) * im.height), w * im.width, h * im.height,
                                           fill=False, lw=1.2, ec="red" if cls == c else "yellow"))
            if k == 0:
                ax.set_title(c, loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "examples_per_class.png"); plt.close(fig)

    summ = dict(n_images=len(imgs), n_boxes=len(boxes), n_original_names=int(len(per_name)),
                max_files_per_name=int(per_name.max()), exact_md5_duplicate_pairs=int(imgs.md5.duplicated().sum()),
                n_sizes=int(len(sizes)), most_common_size=sizes.index[0], most_common_size_n=int(sizes.iloc[0]),
                all_square=bool((imgs.width == imgs.height).all()), all_gray_content=bool(imgs.gray_content.all()),
                formats=imgs.format.value_counts().to_dict(), modes=imgs["mode"].value_counts().to_dict(),
                multi_box_images=int((imgs.n_boxes > 1).sum()), multi_class_images=int(imgs.classes.str.contains("|", regex=False).sum()),
                origin=imgs.origin.value_counts().to_dict(), size_mb=float(imgs.kb.sum() * 1024 / 1e6),
                largest_to_smallest_class_ratio=float(bc.max() / bc.min()))
    (TAB / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=2, default=str))
    print(t1, lab, box_sz, sep="\n\n")


if __name__ == "__main__":
    main()
