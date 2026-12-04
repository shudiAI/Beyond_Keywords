"""Shared settings for all three notebooks. Change nothing here without the whole team agreeing."""
import os
import random

import numpy as np

SEED = 42
IMG_SIZE = 128          # ArSL2018 images are 64x64 grayscale; we upsample to 128 for all models
CHANNELS = 3            # grayscale repeated to 3 channels so ImageNet models can use it
BATCH = 64
SPLIT = (0.70, 0.15, 0.15)  # stratified train / val / test on ArSL2018

# Kaggle datasets (both downloaded with kagglehub)
KAGGLE_ARSL2018 = "gannayasser/arabic-alphabets-sign-language-dataset-arasl"
KAGGLE_AASL = "muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset"

# Output folders (relative to repo root)
FIG_DIR = "figures"
RES_DIR = "results"
SPLIT_DIR = "results/splits"   # CSVs of the exact train/val/test files, so everyone uses the same split


def set_seed(seed: int = SEED) -> None:
    """Fix every random source we use, for reproducible results."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
