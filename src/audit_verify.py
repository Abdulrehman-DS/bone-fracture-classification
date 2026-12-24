"""Geometric verification of cross-split duplicate candidates (second stage of the leakage audit).

Stage 1 (audit_leakage.py) ranks training radiographs by rotation/flip-invariant CNN-embedding
similarity. Here, for every validation/test radiograph, the top-K training candidates (and, for test,
the top-K validation candidates) are checked with SIFT keypoints + RANSAC: a pair is a *confirmed
duplicate* when a similarity transform (rotation, scale, translation; the query is also tried
mirrored) explains at least MIN_INLIERS keypoint matches. Such a pair shows the same radiograph.

Every val/test *duplicate group* (preprocessing group id) containing a confirmed duplicate of a
training image is quarantined, i.e. excluded from the cleaned validation and test sets.
Outputs: runs/leakage_audit/verified_pairs.csv, quarantine.csv, quarantine_summary.json
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

import common as C
from audit_leakage import embed

OUT = C.RUNS / "leakage_audit"
TOPK, MIN_INLIERS, SIDE = 8, 20, 512   # >=20 verified inliers: visually confirmed same radiograph
MIN_SCALE, MAX_SCALE, MIN_SPREAD = 0.4, 2.5, 25.0   # plausible re-crop/zoom range; inlier spread in px (of 512)


def sift_feats(gray, sift):
    g = cv2.resize(gray, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    kp, des = sift.detectAndCompute(g, None)
    return (np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)), des


def inliers(fa, fb, matcher):
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    good = []
    for pair in matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return len(good) // 4
    A, B = pa[[g.queryIdx for g in good]], pb[[g.trainIdx for g in good]]
    M, mask = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    if M is None or mask is None:
        return 0
    # Reject degenerate fits: an implausible scale (e.g. all matches collapsing onto one point, which
    # happens with repeated watermark text or markers) or inliers that are not spread over the image.
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    inl = mask.ravel().astype(bool)
    spread_a, spread_b = A[inl].std(0).min(), B[inl].std(0).min()
    if not (MIN_SCALE <= scale <= MAX_SCALE) or min(spread_a, spread_b) < MIN_SPREAD:
        return 0
    return int(inl.sum())


def main(reuse: bool = False):
    m = C.load_manifest()
    if reuse and (OUT / "verified_pairs.csv").exists():
        return make_quarantine(pd.read_csv(OUT / "verified_pairs.csv"), m)
    dev = torch.device("cuda")
    src = m.groupby(["orig_split", "file"]).agg(split=("split", "first"), group=("group", "first"),
                                                 original_name=("original_name", "first")).reset_index()
    grays = [np.asarray(Image.open(C.RAW / r.orig_split / "images" / r.file).convert("L")) for r in src.itertuples()]
    small = np.stack([cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA) for g in grays])
    model = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0).to(dev).eval()
    E = embed(model, small, dev, 8)
    sift = cv2.SIFT_create(nfeatures=1500)
    feats = [sift_feats(g, sift) for g in grays]
    feats_m = [sift_feats(np.ascontiguousarray(g[:, ::-1]), sift) for g in grays]   # mirrored
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    split = src.split.values
    rows = []
    for qs, rs in (("val", "train"), ("test", "train"), ("test", "val")):
        q_idx, r_idx = np.where(split == qs)[0], np.where(split == rs)[0]
        sims = torch.einsum("qvd,nd->qvn", E[q_idx], E[r_idx, 0]).amax(1)
        top = sims.topk(TOPK, dim=1)
        for qi, (vals, args) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            q = q_idx[qi]
            for cos, a in zip(vals, args):
                r = r_idx[a]
                n = max(inliers(feats[q], feats[r], matcher), inliers(feats_m[q], feats[r], matcher))
                rows.append(dict(query_split=qs, ref_split=rs, q_file=src.file[q], q_name=src.original_name[q],
                                 q_group=int(src.group[q]), r_file=src.file[r], r_name=src.original_name[r],
                                 r_group=int(src.group[r]), cosine=cos, inliers=n))
        print(qs, "vs", rs, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verified_pairs.csv", index=False)
    make_quarantine(df, m)


def make_quarantine(df, m):
    dup = df[df.inliers >= MIN_INLIERS]
    q_groups = set(dup[dup.ref_split == "train"].q_group)            # val/test groups duplicated in train
    tv_groups = set(dup[(dup.query_split == "test") & (dup.ref_split == "val")].q_group)
    m["quarantined"] = m.group.isin(q_groups) & m.split.isin(["val", "test"])
    m[m.quarantined][["crop_id", "cls", "split", "original_name", "group"]].to_csv(OUT / "quarantine.csv", index=False)
    summ = {"min_inliers": MIN_INLIERS, "topk": TOPK, "scale_range": [MIN_SCALE, MAX_SCALE], "min_spread_px": MIN_SPREAD,
            "confirmed_pairs": {f"{a}-{b}": int(((dup.query_split == a) & (dup.ref_split == b)).sum())
                                for a, b in (("val", "train"), ("test", "train"), ("test", "val"))},
            "quarantined_groups": len(q_groups), "test_groups_duplicated_in_val": len(tv_groups),
            "quarantined_crops": m[m.quarantined].groupby("split").size().to_dict(),
            "quarantined_crops_by_class": m[m.quarantined].groupby(["split", "cls"]).size().unstack(0).fillna(0).astype(int).to_dict(),
            "clean_counts": m[~m.quarantined].groupby(["split", "cls"]).size().unstack(0).to_dict()}
    C.save_json(summ, OUT / "quarantine_summary.json")
    print(summ)
    # inlier distribution: confirmed duplicates are far above the background
    print(df.inliers.describe(percentiles=[.5, .9, .95, .99, .995]))


if __name__ == "__main__":
    import sys
    main(reuse="--reuse" in sys.argv)
