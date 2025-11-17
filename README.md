# DLDA: Unified Dual-Level Domain Adaptation for Low-Light Object Detection

## Project Introduction

DLDA (Unified Dual-Level Domain Adaptation) is a unified dual-level domain adaptation framework for low-light object detection. This project addresses the significant domain shift between normal-light and low-light conditions by jointly performing image-level style translation and feature-level semantic alignment to achieve robust low-light object detection.

### Key Features

- **Dual-Level Domain Adaptation**: Simultaneously performs image-level style translation and feature-level alignment
- **Luminance-aware Contrastive Translation**: Generates structurally preserved low-light images
- **Multi-scale Conditional Adversarial Alignment**: Achieves semantic consistency across multiple feature hierarchies
- **Unsupervised Domain Adaptation**: Enables cross-domain detection without target domain annotations
- **Efficient Inference**: Removes auxiliary branches during testing to maintain the same inference speed as baseline

### Performance

DLDA achieves state-of-the-art performance on multiple low-light detection benchmarks:

- **COCO → ExDark**: mAP@50: 68.8% (unsupervised), 83.6% (supervised)
- **WIDER FACE → DARK FACE**: mAP: 27.5% (unsupervised)

## Directory Structure

```
DLDA/
├── configs/                 # Configuration files
│   └── domain/
│       └── yolov5l_DLDA.yaml
├── data/                    # Dataset configurations
│   ├── coco12c.yaml
│   ├── ExDark.yaml
│   └── ...
├── LCT/                     # Luminance-aware Contrastive Translation module
│   ├── train.py
│   ├── models/
│   ├── data/
│   └── ...
├── models/                  # Model definitions
│   ├── yolo_DLDA.py
│   └── ...
├── utils/                   # Utility functions
│   ├── domain_grl.py
│   ├── damain_loss.py
│   └── ...
├── train_DLDA.py           # Main training script
├── val.py                  # Validation script
├── detect.py               # Inference script
└── requirements.txt        # Dependencies
```

## Quick Start

### Environment Requirements

- Python 3.8+
- PyTorch 1.7+
- CUDA 11.0+ (recommended)

### Installation Steps

1. **Clone Repository**
```bash
cd DLDA
```

2. **Install Dependencies**
```bash
# Install main dependencies
pip install -r requirements.txt
```

3. **Prepare Datasets**

#### COCO → ExDark Setup
```bash
# Download and prepare COCO dataset (12-class filtered version)
# Dataset should contain the following classes: Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table

# Download ExDark dataset
# Dataset structure:
# /path/to/datasets/
# ├── coco12c/
# │   ├── images/train/
# │   ├── images/val/
# │   ├── labels/train/
# │   └── labels/val/
# └── ExDark/
#     ├── images/train/
#     ├── images/val/
#     ├── labels/train/
#     └── labels/val/
```

#### WIDER FACE → DARK FACE Setup
```bash
# Download WIDER FACE and DARK FACE datasets
# Organize data in YOLO format
```

4. **Update Configuration Files**

Edit `data/coco12c.yaml` and `data/ExDark.yaml` to update dataset paths:

```yaml
# data/coco12c.yaml
train: /path/to/datasets/coco12c/images/train/
val: /path/to/datasets/coco12c/images/val/
nc: 12
names: [person, bicycle, car, motorcycle, bus, boat, cat, dog, bottle, cup, chair, dining table]

# data/ExDark.yaml
train: /path/to/datasets/ExDark/images/train/
val: /path/to/datasets/ExDark/images/val/
nc: 12
names: [Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table]
```

## Usage

### Stage I: Image-Level Translation Training (LCT)

First, train the Luminance-aware Contrastive Translation module:

```bash
cd LCT

# Prepare training data
# Put COCO images in trainA folder
# Put ExDark images in trainB folder

# Start training
python train.py --dataroot ./datasets/ --name lct_experiment --model cut --dataset_mode unaligned --load_size 640 --crop_size 480 --batch_size 1 --num_threads 0 --checkpoints_dir ./checkpoints --display_ncols 3 --save_epoch_freq 10 --n_epochs 100 --n_epochs_decay 100
```

### Stage II: Feature-Level Domain Adaptation Training (MSCA)

Train the detector and multi-scale conditional adversarial alignment using translated images:

```bash
# Return to main directory
cd ..

# Train DLDA model
python train_DLDA.py \
    --data data/coco12c.yaml \
    --cfg configs/domain/yolov5l_DLDA.yaml \
    --weights '' \
    --batch-size 24 \
    --epochs 300 \
    --img-size 608 \
    --device 0 \
    --project runs/train \
    --name DLDA_experiment
```

### Validate Model

```bash
# Evaluate on ExDark validation set
python val.py \
    --data data/ExDark.yaml \
    --weights runs/train/DLDA_experiment/weights/best.pt \
    --batch-size 16 \
    --img-size 608 \
    --device 0
```

### Inference

```bash
# Single image inference
python detect.py \
    --weights runs/train/DLDA_experiment/weights/best.pt \
    --source path/to/image.jpg \
    --img-size 608 \
    --conf-thres 0.25 \
    --device 0

# Batch inference
python detect.py \
    --weights runs/train/DLDA_experiment/weights/best.pt \
    --source path/to/images/ \
    --img-size 608 \
    --conf-thres 0.25 \
    --device 0
```
