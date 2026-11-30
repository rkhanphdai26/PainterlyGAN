# Unpaired Photo-to-Monet Style Transfer via Enhanced CycleGAN
---

## Overview

This repository contains a modular **PyTorch** reproduction and extension of **Lugo-Torres et al. (2023)**, *"Comparison of Transfer Style Using a CycleGAN Model with Data Augmentation"* (*Computación y Sistemas*, Vol. 27, No. 4, pp. 941–950).

* **Primary Reproduction (`Monet300` Baseline):** Implements a U-Net Generator and \(70 \times 70\) PatchGAN Discriminator CycleGAN trained with adversarial, cycle-consistency (\(\lambda_{\text{cyc}} = 10\)), and identity (\(\lambda_{\text{id}} = 5\)) losses on 300 Claude Monet paintings and 7,038 real-world photographs (\(256 \times 256\) RGB).
* **Planned Extension:** Investigates replacing transposed convolutions (`ConvTranspose2d`) with **bilinear resize-convolutions** and applying **data augmentation** to reduce checkerboard grid artifacts and improve **Fréchet Inception Distance (FID)** on the scarce 300-image Monet domain.

---

## Repository Structure

```text
monet-gan/
├── configs/
│   └── config.py               # Hyperparameters, image dimensions, and directory paths
├── src/
│   ├── dataset.py              # PyTorch Dataset & DataLoader for unpaired Monet/Photo images
│   ├── models.py               # U-Net Generator and 70x70 PatchGAN Discriminator
│   ├── losses.py               # Adversarial, Cycle-Consistency, and Identity loss functions
│   ├── cyclegan.py             # CycleGan model wrapper and train_step implementation
│   ├── train.py                # End-to-end GPU training loop and checkpoint saving
│   ├── evaluate.py             # Side-by-side visual comparison grid generator
│   └── generate_submission.py  # Batch inference script to synthesize full evaluation image sets
├── experiments/                # Saved model checkpoints and visual comparison outputs
├── PROPOSAL.md                 # Track A project proposal
├── README.md                   # Project documentation
└── requirements.txt            # Python package dependencies
```

---

## Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com[your-username]/[your-repo].git
   cd [your-repo]
   ```

2. **Create and activate a Python environment:**
   ```bash
   conda create -n monet_env python=3.11 -y
   conda activate monet_env
   ```

3. **Install dependencies (PyTorch with CUDA + vision libraries):**
   ```bash
   pip install torch torchvision --index-url https://pytorch.org
   pip install numpy matplotlib pillow tqdm pytorch-fid scikit-image pytest
   ```

4. **Dataset Layout:**
   Place the unpaired \(256 \times 256\) RGB image folders under `data/`:
   ```text
   data/
   ├── monet_jpg/    # 300 Claude Monet paintings
   └── photo_jpg/    # 7,038 real-world photographs
   ```

---

## How to Run

### 1. Train the Baseline CycleGAN (`Monet300`)
```bash
python src/train.py
```
Trained generator weights are saved automatically to `experiments/baseline/monet_generator.pth`.

### 2. Generate Visual Comparison Grids
```bash
python src/evaluate.py
```
Generates a 5-pair side-by-side comparison figure (`experiments/baseline/visual_comparison.png`) showing input photographs alongside Monet-style translations.

### 3. Synthesize Full Evaluation Set
```bash
python src/generate_submission.py
```
Translates all 7,038 source photographs into `experiments/baseline/generated_images/` for quantitative **FID** and **SSIM** evaluation.

---

## Experimental Progress

| Model Variant | Upsampling | Data Augmentation | Epochs | FID ($\downarrow$) | Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Baseline (`Monet300`)** | Transposed Conv | None | 25 | *In Progress* | Checkpoint 1 (Dec 4) |
| **Extension 1** | Bilinear Resize-Conv | None | 25–50 | *Planned* | Final Hand-In (Dec 18) |
| **Extension 2 (Full)** | Bilinear Resize-Conv | Yes | 25–50 | *Planned* | Final Hand-In (Dec 18) |

---

## References

1. G. Lugo-Torres, J. E. Valdez-Rodríguez, D. A. Peralta-Rodríguez, and H. Calvo, *"Comparison of Transfer Style Using a CycleGAN Model with Data Augmentation,"* **Computación y Sistemas**, vol. 27, no. 4, pp. 941–950, 2023. DOI: `10.13053/cys-27-4-4775`. ([Official Repo](https://github.comLugo1025/Monet-CGAn))
2. J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, *"Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks,"* in **Proc. IEEE ICCV**, 2017, pp. 2223–2232.

---

## Acknowledgments

An LLM assistant (Google Gemini) was used to help refactor PyTorch modules, debug tensor dimensions, and format documentation. All experiments, training runs, and quantitative evaluations are my own.
