#  MVRefSplat

## 📢 News & Roadmap


This repository is the official implementation of **MVRefSplat**.

- [x] **Release Inference Code**.
- [x] **Release Pre-trained Models**.

---

## 📖 Abstract



## 🚀 Method: MVRefSplat

We propose the **Multimodal Visual Geometry Grounded Transformer (MVGGT)**, an end-to-end framework designed for efficiency and robustness.

![MVGGT Architecture](https://sosppxo.github.io/mvggt.github.io/resources/figure3.png)
*Figure 2: Architecture of MVGGT. It features a Frozen Reconstruction Branch (top) and a Trainable Multimodal Branch (bottom).*

> **Note:** For interactive 3D visualizations and video comparisons with other methods, please visit our [**Project Page**](https://sosppxo.github.io/mvggt.github.io/).

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/3dworld700/MVRefSplat.git
cd MVRefSplat
```

### 2. Create conda environment

Create and activate a new conda environment:

```bash
conda create -n mvrefsplat python=3.12
conda activate mvrefsplat
```

### 3. Install dependencies
Install the full requirements for training:
```bash
pip install -r requirements.txt
```

## 📂 Data Preparation

### 1. ScanNet dataset
Download the [ScanNet](http://www.scan-net.org/) dataset. The data should be organized as follows:

```text
[data_root]/
|   └──scene0000_00/
│       ├── color/              # RGB images (.jpg)
│       ├── depth/              # Depth maps (.png)
│       ├── intrinsic/          # intrinsic_depth.txt
│       └── pose/               # Camera poses (.txt)
└── scans/                  # Required for 2D instance masks
    └── scene0000_00/
        └── scene0000_00_2d-instance-filt/
            └── instance-filt/  # 2D instance segmentation masks (.png)
```
⚠️ Note: Remember to update the data_root path for both train_dataset and test_dataset in configs/data/example.yaml to point to your actual [data_root].

### 2. ScanRefer dataset
Download [ScanRefer](https://github.com/daveredrum/ScanRefer) annotations.

Put the `ScanRefer` folder in `data/`:
```text
data/
└── ScanRefer/
    ├── ScanRefer_filtered_train.json
    ├── ScanRefer_filtered_val.json
    ├── ScanRefer_filtered_train.txt
    └── ScanRefer_filtered_val.txt
```

### 3. Invalid Frame List
If you need to regenerate the invalid frame list based on your data, run:
```bash
python scripts/generate_invalid_scannet_list.py
```

### 4. Scene Frame Indices
To enable target-centric sampling and ensure the model sees the referred objects during training, we use pre-computed instance-to-frame mapping:
```text
data/
└── scene_frame_indices/
    └── [scene_id].json
```


## 📦 Model Weights

For training and inference, you need to prepare the following weights in the `ckpts/` directory:


### 1. RoBERTa Weights
The model uses [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base/tree/main) as the text encoder. Download and place it in:
```text
ckpts/
└── roberta-base
```

### 2. Pre-trained MVRefSplat (For Inference)


## 🔍 Inference

Update the checkpoint path (train.resume) in eval_mvggt.sh, then run inference:
```bash
GS_CKPT=/path/to/omega_gs
REF_CKPT=/path/to/global_patch_2d_checkpoint
SCANNET=/path/to/scannet_data
ROBERTA=/path/to/roberta-base

# Probability fusion with the global / patch-only PWAM branch
bash eval_mvrefsplat.sh "$GS_CKPT" "$REF_CKPT" "$SCANNET" "$ROBERTA"

# Geometry-filtered probability fusion with the same branch and fixed MVRefer views
bash eval_mvrefsplat.sh "$GS_CKPT" "$REF_CKPT" "$SCANNET" "$ROBERTA" \
  +test_dataset.ScanNet.validation_frames_path=data/mvrefer_val.json \
  +test_dataset.ScanNet.require_validation_frames=true
```


