"""Shared data pipeline (owner: Noon).

Everyone imports from here, so the three notebooks see exactly the same data:

    from src.data import load_arsl2018, load_aasl, make_dataset, get_augmenter

Images come out as float32 in [0, 255], shape (IMG_SIZE, IMG_SIZE, 3).
Each model does its own scaling: the baseline uses Rescaling(1/255);
Keras MobileNetV3 and EfficientNet expect [0, 255] and scale internally.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (BATCH, CHANNELS, IMG_SIZE, KAGGLE_AASL, KAGGLE_ARSL2018,
                        SEED, SPLIT, SPLIT_DIR)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# --------------------------------------------------------------------------
# AASL (31 classes) -> ArSL2018 (32 classes) label mapping.
# DRAFT: verify every pair visually with show_class_pairs() before using it.
# Set a value to None if the two signs do not match.
# --------------------------------------------------------------------------
AASL_TO_ARSL = {
    "ALEF": "aleff", "BEH": "bb", "TEH": "taa", "THEH": "thaa", "JEEM": "jeem",
    "HAH": "haa", "KHAH": "khaa", "DAL": "dal", "THAL": "thal", "REH": "ra",
    "ZAIN": "zay", "SEEN": "seen", "SHEEN": "sheen", "SAD": "saad", "DAD": "dhad",
    "TAH": "ta", "ZAH": "dha", "AIN": "ain", "GHAIN": "ghain", "FEH": "fa",
    "QAF": "gaaf", "KAF": "kaaf", "LAM": "laam", "MEEM": "meem", "NOON": "nun",
    "HEH": "ha", "WAW": "waw", "YEH": "ya", "TEHMARBUTA": "toot", "AL": "al",
    "LAA": "la",
}


def _norm(name: str) -> str:
    """'Teh Marbuta' / 'TEH_MARBUTA' -> 'TEHMARBUTA'."""
    return re.sub(r"[^A-Z]", "", name.upper())


# ------------------------------- download ---------------------------------
def download(handle: str) -> str:
    """Download a public Kaggle dataset with kagglehub and return its local path."""
    import kagglehub
    path = kagglehub.dataset_download(handle)
    print(f"{handle} -> {path}")
    return path


def list_images(root: str, min_per_class: int = 20) -> pd.DataFrame:
    """Every image under root, labelled by its parent folder name.

    Duplicate copies (some Kaggle uploads contain the same folder twice) are
    dropped by keeping one file per (label, file name).
    """
    rows = [(str(p), p.parent.name) for p in Path(root).rglob("*")
            if p.suffix.lower() in IMG_EXT]
    df = pd.DataFrame(rows, columns=["path", "label"])
    df["fname"] = df["path"].map(os.path.basename)
    before = len(df)
    df = df.drop_duplicates(["label", "fname"]).drop(columns="fname")
    if before != len(df):
        print(f"dropped {before - len(df)} duplicate files")
    counts = df["label"].value_counts()
    df = df[df["label"].isin(counts[counts >= min_per_class].index)]
    return df.reset_index(drop=True)


# ------------------------------- ArSL2018 ---------------------------------
def load_arsl2018(root: str | None = None, make_new_split: bool = False):
    """Return (train_df, val_df, test_df, classes) for ArSL2018.

    The split is saved to results/splits/*.csv the first time, then always
    re-read from there, so the whole team trains and tests on identical files.
    Pass root only when the CSVs do not exist yet.
    """
    split_files = [os.path.join(SPLIT_DIR, f"arsl_{s}.csv") for s in ("train", "val", "test")]
    if not make_new_split and all(os.path.exists(f) for f in split_files):
        tr, va, te = (pd.read_csv(f) for f in split_files)
        if root is not None:  # paths differ between machines: re-root them
            tr, va, te = (_reroot(d, root) for d in (tr, va, te))
    else:
        root = root or download(KAGGLE_ARSL2018)
        df = list_images(root)
        test_frac = SPLIT[2]
        val_frac = SPLIT[1] / (SPLIT[0] + SPLIT[1])
        trva, te = train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=SEED)
        tr, va = train_test_split(trva, test_size=val_frac, stratify=trva["label"], random_state=SEED)
        os.makedirs(SPLIT_DIR, exist_ok=True)
        for d, f in zip((tr, va, te), split_files):
            d.to_csv(f, index=False)
    classes = sorted(pd.concat([tr, va, te])["label"].unique())
    print(f"ArSL2018: train {len(tr)} | val {len(va)} | test {len(te)} | {len(classes)} classes")
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True), classes


def _reroot(df: pd.DataFrame, root: str) -> pd.DataFrame:
    """Rewrite saved paths so they point inside this machine's download folder."""
    def fix(p):
        parts = Path(p).parts
        return str(Path(root, *parts[-2:]))  # <root>/<label>/<file>
    local = {Path(p).parent.name + "/" + Path(p).name: p for p in map(str, Path(root).rglob("*"))
             if Path(p).suffix.lower() in IMG_EXT}
    df = df.copy()
    df["path"] = [local.get(Path(p).parent.name + "/" + Path(p).name, fix(p)) for p in df["path"]]
    return df


# --------------------------------- AASL -----------------------------------
def load_aasl(classes: list[str], root: str | None = None) -> pd.DataFrame:
    """All AASL images whose letter maps to an ArSL2018 class (external test set)."""
    root = root or download(KAGGLE_AASL)
    df = list_images(root)
    mapping = {_norm(k): v for k, v in AASL_TO_ARSL.items()}
    df["label"] = df["label"].map(lambda l: mapping.get(_norm(l)))
    dropped = df["label"].isna().sum()
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin(classes)].reset_index(drop=True)
    print(f"AASL: {len(df)} images on {df['label'].nunique()} shared letters ({dropped} unmapped dropped)")
    return df


# ------------------------------ tf.data -----------------------------------
def _decode(path):
    import tensorflow as tf
    img = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)  # RGB -> gray
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.repeat(img, CHANNELS, axis=-1) if CHANNELS == 3 else img
    img.set_shape((IMG_SIZE, IMG_SIZE, CHANNELS))
    return tf.cast(img, tf.float32)


def get_augmenter():
    """Augmentation for training only. No horizontal flip: a mirrored hand can be a different sign."""
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.RandomRotation(0.06, seed=SEED),
        L.RandomZoom(0.12, seed=SEED),
        L.RandomTranslation(0.08, 0.08, seed=SEED),
        L.RandomContrast(0.25, seed=SEED),
        L.RandomBrightness(0.2, value_range=(0, 255), seed=SEED),
    ], name="augment")


def make_dataset(df: pd.DataFrame, classes: list[str], training: bool = False,
                 augment: bool = False, batch: int = BATCH):
    """tf.data pipeline: (image float32 [0,255], one-hot label)."""
    import tensorflow as tf
    idx = {c: i for i, c in enumerate(classes)}
    y = tf.keras.utils.to_categorical(df["label"].map(idx).values, len(classes))
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, y))
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, t: (_decode(p), t), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch)
    if training and augment:
        aug = get_augmenter()
        ds = ds.map(lambda x, t: (tf.clip_by_value(aug(x, training=True), 0, 255), t),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ------------------------------ visual checks ------------------------------
def show_class_pairs(arsl_df: pd.DataFrame, aasl_root: str, save_to: str | None = None):
    """One ArSL2018 image next to one AASL image for every mapped letter, to verify AASL_TO_ARSL."""
    import matplotlib.pyplot as plt
    from PIL import Image
    aasl = list_images(aasl_root)
    aasl["key"] = aasl["label"].map(_norm)
    pairs = [(k, v) for k, v in AASL_TO_ARSL.items() if v]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(4, 2 * len(pairs)))
    for row, (a, s) in zip(axes, pairs):
        sp = arsl_df.loc[arsl_df["label"] == s, "path"]
        ap = aasl.loc[aasl["key"] == _norm(a), "path"]
        for ax, paths, title in ((row[0], sp, f"ArSL2018: {s}"), (row[1], ap, f"AASL: {a}")):
            ax.axis("off")
            ax.set_title(title, fontsize=8)
            if len(paths):
                ax.imshow(Image.open(paths.iloc[0]).convert("L"), cmap="gray")
    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=120, bbox_inches="tight")
    plt.show()
