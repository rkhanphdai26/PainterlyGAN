import os
import torch

# Model selection switch ("unet" for old baseline, "resnet9" for paper reproduction)
MODEL_TYPE = "unet"

# Paths
DATA_DIR = "D:/monet-gan/data"
EXP_DIR = "D:/monet-gan/experiments/baselineResnet9" if MODEL_TYPE == "resnet9" else "D:/monet-gan/experiments/baseline"

# Hardware & DataLoader settings (Windows + 16GB RAM safe)
NUM_WORKERS = 0
PIN_MEMORY = True

# Image & Training settings (Matches Lugo-Torres et al. paper)
IMG_SIZE = 256
BATCH_SIZE = 2     # Standard CycleGAN batch size (works cleanly with InstanceNorm)
EPOCHS = 10        # Increased from 30 -> 50 to match Lugo-Torres et al. benchmark
LR = 2e-4
