# QCRE 2026 Defect Detection

## Overview
This project is developed for the **2026 IISE QCRE Data Challenge Competition**.  
The goal is to detect packaging defects from grayscale full images containing **4 perforation regions**.

The pipeline works as follows:

1. Read a full image
2. Split it into 4 fixed quadrants (ROIs)
3. Run ROI-level defect classification on each crop
4. Aggregate the 4 ROI predictions into one image-level result
5. Export final predictions in the required CSV format

The model predicts 3 defect types:

- **DT1**: Missing perforations
- **DT2**: Touching perforations
- **DT3**: Out-of-bounds perforations

The final `Defect` output is set to 1 if any of DT1, DT2, or DT3 is predicted as positive.

---

## Project Structure

```text
QCRE_2026_Code/
│
├── train.py
├── detection.py
├── Trained_weights/
│   ├── model_fold1.pth
│   ├── model_fold2.pth
│   ├── model_fold3.pth
│   ├── model_fold4.pth
│   └── model_fold5.pth
└── DataFile/
```

---

## Model Summary
- **Backbone**: EfficientNet-B2
- **Task**: Multi-label image classification
- **Input**: Full grayscale image
- **Internal processing**: Split into 4 crops
- **Output per crop**: DT1, DT2, DT3 probabilities
- **Image-level aggregation**: Max pooling across the 4 crops
- **Final decision threshold**: 0.5

An ensemble of **5 fold models** is used during inference.

---

## Environment
Recommended environment:

- Python 3.10+
- PyTorch
- timm
- albumentations
- opencv-python
- pandas
- numpy
- scikit-learn

Install dependencies:

```bash
pip install torch torchvision timm albumentations opencv-python pandas numpy scikit-learn
```

---

## Data
### Training
The training script expects:
- cropped labeled ROI images
- a CSV file containing ROI-level labels

Each ROI sample must have labels for:
- `DT1_MP`
- `DT2_TP`
- `DT3_OOB`

### Testing
The detection script expects:
- full test images
- a test CSV containing image IDs

Each test image is automatically split into 4 quadrants during inference.

---

## Training
Run:

```bash
python train.py
```

### Training pipeline
1. Load labeled ROI crops and ROI labels
2. Apply augmentation
3. Train using 5-fold cross-validation
4. Save the best model from each fold into `trained_weights/`

### Training settings
- Image size: `224 x 224`
- Loss: `BCEWithLogitsLoss`
- Optimizer: `AdamW`
- Cross-validation: `5 folds`

---

## Detection / Inference
Run:

```bash
python detection.py
```

### Detection pipeline
1. Load full test image
2. Split image into 4 quadrants
3. Preprocess each crop
4. Run all fold models
5. Average model predictions
6. Apply max pooling across the 4 crops
7. Generate final image-level predictions
8. Save output CSV

---

## Output
The detection script generates:

```text
test_detection.csv
```

Expected output columns:

```text
Image_id, Defect, DT1(Missing_Perforations), DT2(Touching_Perforations), DT3(Out_Of_Bounds)
```

Where:
- `Defect = 1` if any DT1, DT2, or DT3 is positive
- otherwise `Defect = 0`

---

## Notes
- The current scripts were developed in **Google Colab** and may use **Google Drive paths**.
- Update the input/output paths in `train.py` and `detection.py` if running in a local environment.
- The detection script is designed to process full images directly and perform internal cropping automatically.

---

## Hardware
The code supports both:
- GPU inference/training using CUDA
- CPU fallback if GPU is unavailable

