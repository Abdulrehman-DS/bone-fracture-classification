# Final model weights

The final ensemble is five ConvNeXt-T models (`convnext_tiny.fb_in22k_ft_in1k` from timm), one per cross-validation fold. The checkpoints are release assets, not repository files. Put them in `models/M6_final_v2_ensemble/`.

| File | SHA-256 |
|---|---|
| `convnext_t_cl_cv_fold0.pt` | `b11031df5aa8e0d0d86805e023376bbb882cc1f7e63fc9eca0f6472576024595` |
| `convnext_t_cl_cv_fold1.pt` | `cfaf6838d712d36053db4d7635609f6a00b204ecdfb759989304400dd28bb073` |
| `convnext_t_cl_cv_fold2.pt` | `6ad3b109f432252e9ec7773974d57c004a3b48a8d7a6b2fa0952cb8dd6af4b60` |
| `convnext_t_cl_cv_fold3.pt` | `3ebffa2f35b686ca9486f5aa8c7fd732a9a845b58468e7a520974c6ba7754218` |
| `convnext_t_cl_cv_fold4.pt` | `5152c3fabc4a8b262f49a893b98c4239904eaf733d005ee18e0688c09ea0e970` |

Input is a 224 x 224 greyscale crop repeated over 3 channels with ImageNet normalisation. The prediction is the mean softmax of the five models, each averaged over 8 flips and rotations. `src/predict.py` does all of this.
