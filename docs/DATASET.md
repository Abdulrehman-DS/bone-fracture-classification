# Dataset

## Sources

| Dataset | Use | Listed licence |
|---|---|---|
| [Roboflow Universe, Bone Fracture v1](https://universe.roboflow.com/praktikum-tm-7/bone-fracture-jluxm-3dael) | Training, validation and test | CC BY 4.0 |
| [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) (Abedeen et al., 2023) | External fracture-presence check, 600 crops | CC BY 4.0 |

The Roboflow page does not document the hospitals, devices or annotators. Many files appear to be collected from the web, and some carry stock-photo watermarks or scanner text. For that reason this repository does not redistribute the images or the figures that show whole radiographs.

## Get the data

1. Download version 1 of the Roboflow dataset in YOLOv8 format and save it as `data/raw/roboflow.zip`.
2. Run `python src/setup_data.py`. It unpacks the images and copies `data/processed/manifest.csv` next to them.
3. The crops are rendered on first use from the rectangles in the manifest, so the split and the geometry match the original experiments.

The FracAtlas check needs its own crops. `notebooks/00_crop_generation.ipynb` downloads FracAtlas and writes them.

On Windows, some Roboflow file names are long. Keep the repository path short or enable long paths. `setup_data.py` reports the problem if it occurs.

## How the crops were made

- Each fracture box became one square crop with 20% context on each side. Crops containing more than 30% of a box of another class were dropped.
- Healthy-bone crops were cut from the same images, away from every box, and had to contain enough bone and edge detail.
- The split is stratified by class and grouped by duplicate group, so copies of one picture never fall into two splits.

| Class | Train | Validation | Test | Test after leakage removal |
|---|---|---|---|---|
| comminuted | 1,012 | 255 | 276 | 209 |
| greenstick | 805 | 259 | 188 | 160 |
| oblique | 830 | 212 | 164 | 138 |
| spiral | 723 | 96 | 204 | 124 |
| transverse | 826 | 134 | 204 | 169 |
| no_fracture | 806 | 185 | 215 | 155 |
| Total | 5,002 | 1,141 | 1,251 | 955 |

`runs/leakage_audit/quarantine.csv` lists the crops excluded from validation and test.

## Known problems

- About 421 independent pictures remain after merging confirmed duplicates. Patient identity is unknown.
- 1,003 files have a class in their name that differs from their box label.
- Healthy crops are smaller on average than fracture crops, which gives the model a partial shortcut.
