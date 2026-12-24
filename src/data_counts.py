"""Counts of files, pictures and groups used across the reports (writes reports/tables/data_counts.json).

Definitions:
* original upload names - distinct Roboflow 'original_name' prefixes (one per uploaded picture, before Roboflow copies)
* M3 duplicate groups    - groups formed in preprocessing (name + near-duplicate rules); a group never crosses splits
* merged groups          - M3 groups additionally merged along every audit-confirmed duplicate pair (leakage audit);
                           the best available estimate of independent pictures (residual undetected duplicates possible)
"""
import numpy as np

import common as C


def main():
    m = C.load_manifest()
    d = C.load_cache(224)
    mg = C.merged_groups(d["group"])
    out = dict(crops=int(len(m)), original_upload_names=int(m.original_name.nunique()), m3_duplicate_groups=int(m.group.nunique()),
               merged_groups=int(len(np.unique(mg))), splits={})
    for sp in C.SPLITS:
        k = d["split"] == sp
        q = k & ~d["quarantined"]
        out["splits"][sp] = dict(crops=int(k.sum()), groups=int(len(np.unique(d["group"][k]))), clean_crops=int(q.sum()),
                                 clean_groups=int(len(np.unique(d["group"][q]))), clean_merged_groups=int(len(np.unique(mg[q]))),
                                 original_names=int(m[m.split == sp].original_name.nunique()))
    t = (d["split"] == "test") & ~d["quarantined"]
    out["clean_test_healthy_crops"] = int((d["labels"][t] == C.NORMAL_IDX).sum())
    C.save_json(out, C.ROOT / "reports" / "tables" / "data_counts.json")
    print(out)


if __name__ == "__main__":
    main()
