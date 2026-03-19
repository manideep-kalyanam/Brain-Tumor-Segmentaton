# Brain Tumor Segmentation using Swin UNETR

This project implements an automated brain tumor segmentation pipeline using the **Swin UNETR architecture** within the MONAI framework. The model processes multi-modal 3D MRI scans to segment tumor subregions with high accuracy.

## Overview

Brain tumor segmentation is essential for diagnosis, surgical planning, and treatment monitoring. Manual annotation is time-consuming, subjective, and not scalable. This project addresses these challenges using a hybrid deep learning approach that combines **transformer-based global context modeling** with **U-Net-style spatial localization**.

The system is evaluated on the **BraTS 2021/2023 datasets**, which provide voxel-level annotations for tumor regions.

## Problem Statement

Brain tumors exhibit high variability in shape, size, and intensity across patients. Traditional CNN-based models struggle to capture long-range dependencies in 3D MRI volumes, leading to inaccurate segmentation of complex tumor structures.

This project aims to build an efficient and scalable model that:
- Handles multi-modal 3D MRI data
- Captures both local and global spatial features
- Produces clinically meaningful segmentation outputs

## Model Architecture

The model uses **Swin UNETR**, a hybrid architecture consisting of:

- **Swin Transformer Encoder**
  - Uses shifted window self-attention
  - Captures global context efficiently
  - Hierarchical feature representation

- **U-Net Style Decoder**
  - Convolutional upsampling layers
  - Skip connections for spatial detail recovery

- **Input**
  - 4-channel MRI volumes (T1, T1Gd, T2, FLAIR)

- **Output**
  - Voxel-wise segmentation masks for:
    - Enhancing Tumor (ET)
    - Tumor Core (TC)
    - Whole Tumor (WT)

## Dataset

- Source: BraTS 2021 / 2023
- Format: NIfTI (.nii.gz)
- Modalities:
  - T1
  - T1Gd (contrast-enhanced)
  - T2
  - FLAIR

## Data Processing Pipeline

- Skull stripping (if required)
- Intensity normalization (per modality)
- Patch-based training (e.g., 128×128×128)
- Data augmentation:
  - Random flips
  - Affine transformations
  - Intensity shifts

## Training Details

- Loss Function: Dice + Cross Entropy
- Optimizer: AdamW
- Scheduler: Cosine annealing
- Epochs: 100
- Batch Size: 2–4
- Mixed Precision (AMP) supported

## Evaluation Metrics

- Dice Similarity Coefficient (DSC)
- HD95 (Hausdorff Distance)
- Precision and Recall

The model achieved a **Dice score of ~0.926 for Whole Tumor segmentation** :contentReference[oaicite:0]{index=0}, indicating strong overlap with ground truth.

## Results

- Accurate delineation of tumor subregions
- Robust performance across heterogeneous MRI scans
- Efficient inference using sliding window approach

Visual outputs include:
- Segmentation masks
- Overlay comparisons with ground truth
- Training and validation curves

## Inference

- Sliding window inference for full 3D volumes
- Overlapping predictions averaged for final output

## Tech Stack

- Python
- PyTorch
- MONAI
- NiBabel
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```
brain_tumor_segmentation.ipynb
User Manual.docx
Brain_Tumor_CI_Report.pdf
README.md
```

## How to Run

1. Clone the repository
```
git clone https://github.com/manideep-kalyanam/Brain-Tumor-Segmentaton.git
cd Brain-Tumor-Segmentaton
```

2. Install dependencies
```
pip install monai nibabel torch torchvision matplotlib tqdm scikit-learn
```

3. Run the notebook
```
jupyter notebook Brain_Tumor_Segmentation_SwinUNETR.ipynb
```

## Troubleshooting

- **Out of Memory (OOM)**  
  Reduce patch size (e.g., 96×96×96) or batch size

- **Slow training**  
  Enable GPU and mixed precision

- **Poor accuracy**  
  Verify normalization and label alignment

- **File loading issues**  
  Check NIfTI file paths and naming conventions

## Key Advantages

- Combines global attention (transformers) with local precision (CNNs)
- Handles 3D volumetric data effectively
- Reduces manual annotation effort
- Scalable for clinical workflows

## Future Work

- Hyperparameter optimization
- Advanced augmentation strategies
- Transformer variants (e.g., SwinV2)
- Deployment using web interfaces (e.g., Streamlit)

## References

- Swin UNETR paper  
- BraTS Challenge Dataset  
- U-Net and Transformer-based segmentation literature
