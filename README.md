# Parkinson’s Disease Detection using Multimodal Neuroimaging Data (CIS 5200 Fall 2025, Group 44)

This repository implements deep learning models for Parkinson's disease (PD) detection using multimodal neuroimaging data from the Parkinson's Progression Markers Initiative (PPMI) dataset. The project explores both single-modality baselines and advanced multimodal approaches combining DaTSCAN SPECT images and T2-weighted structural MRI (sMRI) scans.

## Overview

Parkinson's disease is a neurodegenerative disorder affecting millions worldwide. Early and accurate diagnosis is crucial for effective treatment. This project leverages deep learning techniques on neuroimaging data to develop automated PD detection systems, potentially aiding clinical diagnosis and research.

## Dataset

The models are trained and evaluated on the PPMI dataset, which provides paired neuroimaging data for PD patients and healthy controls. The dataset includes:

- **DaTSCAN SPECT images**: Functional imaging showing dopamine transporter density
- **T2-weighted sMRI**: Structural brain imaging
- **Clinical labels**: PD diagnosis status

**Note**: PPMI data is not included in this repository. Please refer to the [PPMI website](https://www.ppmi-info.org/access-data-specimens/download-data) for data access and usage agreements.

## Methods

### Single-Modality Baselines
- **DaTSCAN Baseline**: ResNet-based classification using only SPECT images
- **sMRI Baseline**: ResNet-based classification using only structural MRI

### Multimodal Approaches
- **Joint Model**: Concatenates features from both modalities
- **Attention-based Joint Model**: Uses cross-modal attention mechanism to focus on relevant features from each modality

## Models

The project supports various encoder architectures:
- ResNet (18, 34, 50)
- EfficientNet-B0
- Inception-V3

All models use weighted Binary Cross-Entropy loss to handle class imbalance and include options for data augmentation and learning rate scheduling.

## Results

[Include your results here - AUC, accuracy, etc. from your experiments]

## Setup

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA-compatible GPU (recommended)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/pd-detection-multimodal.git
cd pd-detection-multimodal
```

2. Install dependencies:
```bash
# For multimodal methods
cd multimodal_methods
pip install -r requirements.txt

# For DaTSCAN baseline
cd ../DaTSCAN_baseline
pip install -r requirements.txt

# For sMRI baseline
cd ../sMRI_baseline
pip install -r requirements.txt
```

3. Set up PPMI data path in configuration files.

## Usage

### Multimodal Training
```bash
cd multimodal_methods
python main.py resnet18 resnet18 --RESULTS_PATH_SUFFIX experiment_1
```

### Baseline Training
```bash
# DaTSCAN baseline
cd DaTSCAN_baseline
python train_kfold_weighted_bce.py

# sMRI baseline
cd sMRI_baseline
python train_smri_baseline_resnet18.py
```

### Evaluation
```bash
python evaluate_on_test_set.py
```

## Project Structure

```
├── DaTSCAN_baseline/          # Single-modality DaTSCAN models
├── multimodal_methods/        # Multimodal models and training
├── sMRI_baseline/             # Single-modality sMRI models
└── README.md
```

## Contributors

- [Your Name]
- [Team Member 1]
- [Team Member 2]

## License

This project is for academic purposes. Please refer to PPMI data usage agreements for data-related licensing.

## Acknowledgments

- Parkinson's Progression Markers Initiative (PPMI)
- University of Pennsylvania CIS 5200 Course
- Advisors and collaborators
