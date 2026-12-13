#  MVRefSplat

[Project Page](https://3dworld700.github.io/MVRefSplat/)

## 📢 News & Roadmap


This repository is the official implementation of **MVRefSplat**.

- [x] **Release Inference Code**.
- [x] **Release Pre-trained Models**.

---

## 📖 Abstract



## 🚀 Method: MVRefSplat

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

Pass a full MVRefSplat probability-GS fine-tuning checkpoint containing both `reconstruction.*` and `branch.*` weights, followed by the ScanNet root and the local RoBERTa directory.

```bash
REF_CKPT=/path/to/omega_global_patch_probability_gs_finetune/ckpts/best_model/pytorch_model.bin
SCANNET=/path/to/scannet_data
ROBERTA=/path/to/roberta-base

# Probability fusion with the global / patch-only PWAM branch
bash eval_mvrefsplat.sh "$REF_CKPT" "$SCANNET" "$ROBERTA"

# Geometry-filtered probability fusion with the same branch and fixed MVRefer views
bash eval_mvrefsplat.sh "$REF_CKPT" "$SCANNET" "$ROBERTA" \
  +model.semantic_fusion=geometry \
  +test_dataset.ScanNet.validation_frames_path=data/mvrefer_val.json \
  +test_dataset.ScanNet.require_validation_frames=true
```

For a separate frozen Omega-GS checkpoint and 2D referring checkpoint, use `bash eval_mvrefsplat.sh "$GS_CKPT" "$REF_2D_CKPT" "$SCANNET" "$ROBERTA"`.

## Acknowledgements

MVRefSplat builds on the data pipeline and referring components from [MVGGT](https://github.com/sosppxo/mvggt) (Wu et al., CVPR 2026) and uses its MVRefer evaluation split. The Gaussian reconstruction and referring branches use the [VGGT-Omega backbone](third_party/vggt-omega), whose license is included with the dependency.
