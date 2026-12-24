# Bone fracture type classification from X-ray crops

A PyTorch pipeline that classifies X-ray crops into five fracture types (comminuted, greenstick, oblique, spiral, transverse) or healthy bone. It covers dataset construction, a duplicate-leakage audit, transfer learning, cross-validated ensembling, label-noise cleaning and evaluation with confidence intervals.

This was a team project. It is a research prototype and is not for clinical use.

## Results

The test set has 955 crops from 59 independent pictures, after removing every picture that also appeared in training.

| Model | Six-class accuracy (95% CI) | Macro F1 | Fracture vs healthy | Calibration error |
|---|---|---|---|---|
| Small CNN from scratch | 43.6% (35 to 52) | 0.392 | 80.9% | 0.355 |
| Swin-T, fine-tuned | 66.8% (57 to 76) | 0.659 | 92.9% | 0.266 |
| Swin-T, regularised recipe | 64.5% (54 to 75) | 0.621 | 93.0% | 0.176 |
| ConvNeXt-T 5-fold ensemble (v1) | 63.2% (53 to 74) | 0.608 | 94.5% | 0.148 |
| **ConvNeXt-T 5-fold ensemble, cleaned labels (v2, final)** | **65.2% (55 to 75)** | **0.631** | **94.5%** | **0.181** |

The final model puts the true class in its top two answers 90.9% of the time, and it classified all 155 healthy test crops correctly.

The final model scores 1.6 points below the fine-tuned Swin-T, a difference that is not statistically significant (95% CI -9.4 to +5.5). We chose the final model on out-of-fold accuracy over 6,143 crops before reading its test score, and did not switch afterwards, because that would have turned the test set into a selection set.

![Accuracy of each model on the cleaned test set](reports/figures/m6/accuracy_progression.png)

## What we did

**Found and removed data leakage.** The public dataset looks large (4,872 files), but it comes from 483 uploads copied up to 38 times. Some copies were renamed, mirrored or re-cropped and sat in both training and test. An audit using ResNet-50 retrieval over 8 orientations, followed by SIFT and RANSAC verification, found 20 leaking picture groups. Removing their 296 test crops lowered our earlier model from 52.5% to 48.7%, a fairer estimate of its accuracy.

**Compared architectures under one protocol.** Seven pretrained backbones were fine-tuned with the same split, budget and stopping rule. The best one raised test accuracy by 23 points over the baseline (p < 0.001).

**Cleaned noisy labels without touching the evaluation.** Confident learning on out-of-fold predictions flagged 790 of 6,143 crops. They were removed from the training folds only. Out-of-fold accuracy rose from 77.0% to 80.4% (95% CI of the gain +1.5 to +5.5).

**Reported uncertainty at the picture level.** Confidence intervals resample whole pictures, not crops, because crops from one picture are not independent.

![Grad-CAM of one ensemble member on correct predictions](reports/figures/m6_v2/gradcam_v2_correct.png)

## Limitations

- **External data.** On 600 crops from FracAtlas, a dataset from other hospitals, the model finds only 52% of fractures.
- **Oblique fractures.** Recall is 24%. Most oblique test crops are predicted as transverse, and they come from only 10 pictures.
- **Small test set.** With 59 independent pictures, each accuracy is uncertain by about 10 points either way.
- **Test set read twice.** Errors of v1 on the test set partly motivated v2, so the v2 score is exploratory and v1 is the cleaner estimate. The 2.0-point gain is not significant (p = 0.39).
- **Shortcut.** Healthy crops are smaller on average. Crop size alone separates them from fractures with an AUC of about 0.70.
- **Labels and scope.** Source labels are web-sourced and not verified by clinicians. The model classifies crops and does not locate fractures in a full X-ray.

![Confusion matrix of the final model](reports/figures/m6_v2/final_v2_confusion.png)

## Run it

The project was developed with Python 3.12 and PyTorch 2.11 on an RTX 5070 (12 GB). Prediction also runs on a CPU.

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For a CPU-only machine, replace `cu128` with `cpu`.

**Predict.** Download the five checkpoints (531 MB) from the release, then pass a square crop around the region of interest:

```bash
gh release download v1.0 --repo Abdulrehman-DS/bone-fracture-classification --pattern "*.pt" --dir models/M6_final_v2_ensemble
python src/predict.py path/to/crop.png
```

**Explore the results.** The notebooks are saved with their outputs, so you can read them on GitHub. `notebooks/04_final_model.ipynb` also runs without the dataset or a GPU. Notebooks `01` to `03` need the dataset.

**Reproduce the training.** Get the dataset as described in [docs/DATASET.md](docs/DATASET.md), then run:

```bash
python src/setup_data.py
python src/run_queue.py experiments/phase_a.txt   # then phase_b, phase_c, phase_d
python src/select_final.py                        # freeze the v1 selection
python src/final_evaluation.py                    # first test read-out
python src/label_noise.py                         # flag suspicious labels
python src/run_queue.py experiments/phase_e1.txt  # then phase_e2
python src/oof_v2.py --freeze                     # freeze the v2 selection
python src/final_evaluation.py --v2               # second test read-out
```

Training needs an NVIDIA GPU. The final ensemble took about 78 minutes on an RTX 5070.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/` | `00` builds the crops, `01` audits them, `02` to `04` cover the baseline, the improvements and the final model |
| `src/` | Data loading, leakage audit, training, evaluation, statistics and figures |
| `experiments/` | The exact training commands, one run per line |
| `runs/` | Config, per-epoch history and validation predictions of all 49 training runs |
| `reports/` | Result tables, saved test predictions and figures |
| `data/processed/` | Manifest with the source file, split and crop rectangle of every crop |

Run names start with the development step: `m4` is the baseline, `m5` the improvements, `m6` the first ensemble and `m6v2` the label-cleaned candidates.

## Data credits

The images come from [Bone Fracture v1](https://universe.roboflow.com/praktikum-tm-7/bone-fracture-jluxm-3dael) on Roboflow Universe and from [FracAtlas](https://doi.org/10.1038/s41597-023-02432-4), both listed as CC BY 4.0. The images are not stored in this repository, apart from small examples inside the figures.
