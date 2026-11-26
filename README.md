# Brain Tumor MRI Classification with a Vision Transformer (ViT)

A 4-class brain MRI classifier built with a **Vision Transformer implemented from scratch in TensorFlow/Keras**. Given an MRI slice, the model predicts one of: **glioma**, **meningioma**, **pituitary tumor**, or **no tumor**.

> **Disclaimer:** This is a learning project. It is not a medical device and must not be used for diagnosis.

---

## Highlights

- Custom ViT written with Keras layers: patch embedding, multi-head self-attention, transformer blocks, CLS token, and learnable position embeddings
- Trained from scratch (no pretrained weights) on about 4,500 images
- Evaluated on a held-out split **and** on the dataset's separate `Testing` folder
- Runs end to end on a Kaggle notebook with 2x Tesla T4 GPUs in about 12 minutes

---

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (Kaggle). It combines several public brain MRI collections and has two folders:

| Folder | Images | Per class |
|---|---|---|
| `Training` | 5,600 | 1,400 each (balanced) |
| `Testing` | 1,600 | 400 each |

Classes: `glioma`, `meningioma`, `notumor`, `pituitary`. Source images are 512x512 and are resized to 224x224.

The dataset is **not included** in this repository. Add it to a Kaggle notebook, or download it from the link above.

---

## Pipeline

1. **Load paths and labels:** walk the class folders and build a DataFrame of `image_path` and `label`.
2. **Explore:** check class balance (count plot) and view sample images.
3. **Encode labels:** `LabelEncoder` maps classes to 0-3 (glioma=0, meningioma=1, notumor=2, pituitary=3).
4. **Split the `Training` folder** (stratified): 80% train (4,480), 10% validation (560), 10% test (560).
5. **Build generators:** `ImageDataGenerator` with `rescale=1/255`, images resized to 224x224 RGB, batch size 16. No augmentation is applied.
6. **Define the ViT** and compile it (Adam, sparse categorical cross-entropy).
7. **Train** for 15 epochs, validating after each epoch.
8. **Evaluate** on the split test set and on the official `Testing` folder, with a classification report and confusion matrix.

---

## Model

An image is cut into 16x16 patches, each patch is projected to a vector, a learnable CLS token is prepended, position embeddings are added, and the sequence passes through a stack of transformer blocks. Only the CLS token's final vector feeds the classifier.

```
Image (224x224x3)
  -> PatchEmbedding (Conv2D, kernel=stride=16)  ->  196 patch tokens
  -> + CLS token, + position embeddings         ->  197 tokens x 256 dims
  -> 6 x TransformerBlock (LayerNorm, 8-head self-attention, MLP, residuals)
  -> LayerNorm -> CLS token -> Dense(4, softmax)
```

| Hyperparameter | Value |
|---|---|
| Input size | 224 x 224 x 3 |
| Patch size | 16 (196 patches) |
| Embedding dimension | 256 |
| Attention heads | 8 |
| Transformer blocks | 6 |
| MLP dimension | 256 |
| Dropout | 0.1 |
| Optimizer / learning rate | Adam / 1e-5 |
| Batch size / epochs | 16 / 15 |

---

## Results

| Evaluation set | Accuracy | Loss |
|---|---|---|
| Training (final epoch) | 93.1% | 0.190 |
| Validation (final epoch) | 88.0% | 0.308 |
| Held-out split of `Training` (560 images) | 89.8% | 0.292 |
| **Official `Testing` folder (1,600 images)** | **82.4%** | 0.710 |

The official `Testing` folder is the most trustworthy number, since the model never saw anything from it and it was not used to make any choices.

**Per-class results on the `Testing` folder**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| glioma | 0.81 | 0.69 | 0.75 |
| meningioma | 0.71 | 0.79 | 0.75 |
| notumor | 0.85 | 0.92 | 0.88 |
| pituitary | 0.94 | 0.90 | 0.92 |
| **macro avg** | **0.83** | **0.82** | **0.82** |

**Takeaways**

- Pituitary tumors and "no tumor" are classified most reliably.
- Glioma has the lowest recall and meningioma the lowest precision, which points to confusion between those two classes (see the confusion matrix in the notebook).
- Accuracy drops from about 90% on the held-out split to 82% on the `Testing` folder, so the model generalizes only moderately to new images.

---

## How to run

### On Kaggle (recommended)

1. Create a new notebook and upload `brain-tumor-mri-vit.ipynb`.
2. Click **Add Data** and add *Brain Tumor MRI Dataset* by `masoudnickparvar`.
3. In **Session options**, set the accelerator to **GPU T4 x2**.
4. Confirm `base_path` and `test_path` match the path shown in the file panel, then **Run All**.

### Locally

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn opencv-python
```

Download the dataset, then change `base_path` (the `Training` folder) and `test_path` (the `Testing` folder) in the notebook to your local paths. A GPU is strongly recommended, because training on a CPU is very slow.

---

## Repository structure

```
.
├── brain-tumor-mri-vit.ipynb   # full notebook: data, model, training, evaluation
└── README.md
```

---

## Limitations and next steps

- **Trained from scratch on a small dataset.** ViTs usually need far more data. Fine-tuning a pretrained ViT would likely improve accuracy considerably.
- **Learning rate and epochs.** `1e-5` for 15 epochs is conservative, and validation loss was still improving. A higher rate (for example `1e-4`) with learning-rate scheduling and early stopping is worth trying.
- **No data augmentation.** Adding flips, small rotations and zoom to the training generator could narrow the gap between validation and `Testing` accuracy.
- **Implementation details to tighten.** The second residual connection in `TransformerBlock` adds the block input instead of the post-attention output (the standard ViT adds the latter), and `key_dim` is set to the full embedding size instead of `embed_dim // num_heads`.
- **Single run, no confidence intervals.** Results come from one training run with a fixed seed for the splits.
- **Model weights are not saved.** Add `vit_model.save_weights(...)` after training to reuse the model.

---

## Acknowledgements

- Dataset: Masoud Nickparvar, *Brain Tumor MRI Dataset*, Kaggle.
- Architecture: Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (2020).
