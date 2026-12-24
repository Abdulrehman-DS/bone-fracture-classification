# Bone Fracture Classification from X-rays

A deep learning model that looks at a cropped X-ray image and answers two questions:

1. Is the bone fractured?
2. If so, which of five types is it: comminuted, greenstick, oblique, spiral or transverse?

**Tools:** Python, PyTorch, timm, scikit-learn, OpenCV

## Results

Tested on 955 images that were kept out of training:

| Question | Accuracy |
|---|---|
| Fractured or healthy? | **94.5%** |
| Which of the six classes? | **65.2%** |
| Is the right class in the top two guesses? | **90.9%** |

A small network trained from scratch, used as the starting point, reached 43.6% on the six classes.

![One correctly classified X-ray crop per class, with the regions the model focused on](docs/examples.png)

*One correct prediction per class. Warm colours show where one of the five models focused.*

## How it works

1. **Prepare the data.** Cut 7,394 crops from public X-ray images, including healthy bone.
2. **Remove duplicates.** Some test images were copies of training images, which makes a model look better than it is. 296 test crops were removed.
3. **Train.** Fine-tune pretrained models and compare seven of them under the same conditions.
4. **Clean the labels.** Remove 790 training crops whose labels looked wrong.
5. **Combine.** Average the predictions of five ConvNeXt models.

## Try it

```bash
git clone https://github.com/Abdulrehman-DS/bone-fracture-classification.git
cd bone-fracture-classification
pip install -r requirements.txt
gh release download v1.0 --pattern "*.pt" --dir models/M6_final_v2_ensemble
python src/predict.py path/to/xray_crop.png
```

It runs on a normal computer without a graphics card. The download step uses the [GitHub CLI](https://cli.github.com). You can also get the model files from the [release page](https://github.com/Abdulrehman-DS/bone-fracture-classification/releases/tag/v1.0) and put them in `models/M6_final_v2_ensemble/`.

## Limitations

- On X-rays from other hospitals, the model found only 52% of fractures.
- It often confuses oblique fractures with transverse ones.
- The test images come from only 59 different pictures, so the six-class accuracy could be about 10 points higher or lower.
- A single Swin-T model scored slightly higher on the six classes (66.8%). The difference is not statistically significant.

This is a research prototype, not a medical tool.

## Learn more

- [Technical details](docs/DETAILS.md): all models, statistics and training steps
- [Dataset](docs/DATASET.md): sources, preparation and known problems
- [Final model notebook](notebooks/04_final_model.ipynb): results and figures

Images: [Bone Fracture v1](https://universe.roboflow.com/praktikum-tm-7/bone-fracture-jluxm-3dael) (Roboflow) and [FracAtlas](https://doi.org/10.1038/s41597-023-02432-4), both listed as CC BY 4.0.
