"""One-time data setup: put the dataset into data/extracted/ (what src/common.py expects).

    python src/setup_data.py            # looks for the archives in data/raw and data/processed
    python src/setup_data.py --data-dir D:/somewhere

Archives:
  roboflow.zip                    Roboflow "Bone Fracture" v1 export (YOLOv8 format, CC BY 4.0)  -> data/extracted/raw
  bone_fracture_6class_224.zip    optional: crops, manifest and FracAtlas external crops, written by
                                  notebooks/00_crop_generation.ipynb                              -> data/extracted/processed
Without the optional archive, the manifest stored in data/processed/ is used and every crop is rendered from the raw
images with the rectangle recorded there. Only the FracAtlas external check needs the optional archive.
If a SHA256SUMS.txt file sits next to an archive, the archive is verified before extraction.
The 224-px crop cache (data/cache/crops_224.npz) is built automatically on first use.
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"roboflow.zip": ROOT / "data" / "extracted" / "raw",
           "bone_fracture_6class_224.zip": ROOT / "data" / "extracted" / "processed"}
CHECK = {"roboflow.zip": "data.yaml", "bone_fracture_6class_224.zip": "train"}
CROPS = "bone_fracture_6class_224.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def z_partial(dest: Path) -> bool:
    """A folder extracted by this script carries .extracted_ok; a folder without it but with content may be a broken run."""
    return (dest / ".extracting").exists()


def long_paths_enabled() -> bool:
    if sys.platform != "win32":
        return True
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            return winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def find(name: str, extra: list[Path]) -> Path | None:
    cands = extra + [ROOT / "data" / "raw", ROOT / "data" / "processed"]
    for d in cands:
        if (d / name).exists():
            return d / name
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, action="append", default=[], help="folder containing the archives")
    a = ap.parse_args()
    ok = True
    for name, dest in TARGETS.items():
        if (dest / ".extracted_ok").exists() or ((dest / CHECK[name]).exists() and not z_partial(dest)):
            print(f"[ok] {dest.relative_to(ROOT)} already extracted")
            continue
        z = find(name, a.data_dir)
        if z is None and name == CROPS:
            dest.mkdir(parents=True, exist_ok=True)
            for f in (ROOT / "data" / "processed").iterdir():
                if f.suffix in {".csv", ".json"}:
                    shutil.copy2(f, dest / f.name)
            print(f"[ok] {name} not found: crops will be rendered from the raw images with data/processed/manifest.csv")
            continue
        if z is None:
            print(f"[missing] {name}: place it in data/raw/ or pass --data-dir"); ok = False
            continue
        sums = z.parent / "SHA256SUMS.txt"
        if sums.exists():
            expected = {l.split()[1].lstrip("*"): l.split()[0] for l in sums.read_text().splitlines() if l.strip()}
            if name in expected and sha256(z) != expected[name]:
                print(f"[error] checksum mismatch for {z}"); ok = False
                continue
        with zipfile.ZipFile(z) as zf:
            longest = len(str(dest)) + 1 + max(len(m) for m in zf.namelist())
            if longest > 259 and not long_paths_enabled():
                print(f"[error] extracted paths would reach {longest} characters, above the Windows limit of 259. Move the "
                      f"submission folder closer to the drive root (its path must be at most about {len(str(ROOT)) - (longest - 259)} "
                      f"characters long for this folder), or enable Windows long paths, then run again.")
                ok = False
                continue
            dest.mkdir(parents=True, exist_ok=True)
            (dest / ".extracting").write_text(name)
            print(f"[extract] {z.name} -> {dest.relative_to(ROOT)}")
            for member in zf.namelist():                     # refuse paths that would escape the target folder
                if Path(member).is_absolute() or ".." in Path(member).parts:
                    raise ValueError(f"unsafe path in archive: {member}")
            zf.extractall(dest)
            (dest / ".extracted_ok").write_text(name)     # written only after a complete extraction
            (dest / ".extracting").unlink()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
