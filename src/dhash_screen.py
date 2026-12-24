"""Near-duplicate screen, using the same 256-bit difference hash (dHash) as the preprocessing grouping.

Each raw Roboflow image is converted RGB -> greyscale, resized to 17x16 (bilinear) and hashed by comparing
horizontally adjacent pixels (256 bits), exactly as `dhash()` in the notebook `00_crop_generation.ipynb`.
Images whose hashes differ in at most NEAR_DUP_BITS = 20 bits are linked (union-find); exact MD5 copies are linked
too. The result reproduces the original figures (983 groups, 2,456 files, 12 groups spanning the given
splits). This is only a grouping aid: it does not detect rotated or mirrored copies (the leakage audit does).
Writes reports/tables/m2/dhash_screen.json.
"""
import hashlib
import json

import numpy as np
from PIL import Image

import common as C

NEAR_DUP_BITS = 20


def main():
    splits, md5, bits = [], [], []
    for sp in ["train", "valid", "test"]:
        for p in sorted((C.RAW / sp / "images").glob("*.jpg")):
            rgb = np.asarray(Image.open(p).convert("RGB"))
            gray = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("L"))
            small = np.asarray(Image.fromarray(gray).resize((17, 16), Image.BILINEAR), dtype=np.int16)
            bits.append((small[:, 1:] > small[:, :-1]).flatten())
            md5.append(hashlib.md5(p.read_bytes()).hexdigest())
            splits.append(sp)
    B = np.stack(bits).astype(np.int32)
    splits = np.array(splits)
    D = B @ (1 - B).T + (1 - B) @ B.T                       # pairwise Hamming distances
    parent = list(range(len(B)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    first = {}
    for i, h in enumerate(md5):
        union(first.setdefault(h, i), i)
    for i, j in zip(*np.where(np.triu(D <= NEAR_DUP_BITS, 1))):
        union(i, j)
    roots = np.array([find(i) for i in range(len(B))])
    ids, cnt = np.unique(roots, return_counts=True)
    multi = ids[cnt > 1]
    span = sum(len(set(splits[roots == r])) > 1 for r in multi)
    out = dict(n_images=int(len(B)), hash="dHash 256-bit (17x16 greyscale, bilinear), as in notebooks/00_crop_generation.ipynb",
               max_bits=NEAR_DUP_BITS, groups=int(len(multi)), files_in_groups=int(cnt[cnt > 1].sum()),
               groups_spanning_given_splits=int(span))
    C.save_json(out, C.ROOT / "reports" / "tables" / "m2" / "dhash_screen.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
