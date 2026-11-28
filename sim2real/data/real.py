"""Real naval imagery: download the Kaggle "Game of Deep Learning: Ship datasets" and lay it out
for the pipeline.

    data/raw/gameofships/...        raw Kaggle download (train.csv + images/)
    data/real/pool/<class>/*.jpg    unlabelled target pool (labels hidden from training; used only
                                    by the simulated annotator and the label-efficiency baselines)
    data/real/test/<class>/*.jpg    held-out labelled real test set
    data/real_lite/...              class-balanced subset for fast CPU runs

Authentication uses the standard Kaggle credentials: ``~/.kaggle/kaggle.json`` (or
``KAGGLE_USERNAME`` / ``KAGGLE_KEY``, or ``KAGGLE_API_TOKEN``).
"""
from __future__ import annotations

import csv
import os
import shutil
import zipfile
from typing import Callable, Dict, Optional

import numpy as np

KAGGLE_SLUG = "arpitjain007/game-of-deep-learning-ship-datasets"
CATEGORY = {1: "cargo", 2: "military", 3: "carrier", 4: "cruise", 5: "tanker"}
CLASSES = ["cargo", "carrier", "cruise", "military", "tanker"]


def kaggle_credentials_present() -> bool:
    home = os.path.join(os.path.expanduser("~"), ".kaggle")
    return (os.path.isfile(os.path.join(home, "kaggle.json"))
            or os.path.isfile(os.path.join(home, "access_token"))
            or bool(os.environ.get("KAGGLE_API_TOKEN"))
            or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def find_gos_root(path: str) -> Optional[str]:
    """Return the folder that holds train.csv and images/ (searched recursively)."""
    for dirpath, dirnames, filenames in os.walk(path):
        if "train.csv" in filenames and "images" in dirnames:
            return dirpath
    return None


def download(raw_dir: str = "data/raw/gameofships", log: Callable[[str], None] = print) -> str:
    """Download and unzip the dataset with the Kaggle API. Returns the folder with train.csv."""
    root = find_gos_root(raw_dir) if os.path.isdir(raw_dir) else None
    if root:
        log(f"already downloaded: {root}")
        return root
    if not kaggle_credentials_present():
        raise RuntimeError("No Kaggle credentials. Create a token at kaggle.com -> Settings -> API -> "
                           "Create New Token and save kaggle.json to ~/.kaggle/")
    os.makedirs(raw_dir, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported late: it authenticates on import

    api = KaggleApi()
    api.authenticate()
    log(f"downloading {KAGGLE_SLUG} (~150 MB) ...")
    api.dataset_download_files(KAGGLE_SLUG, path=raw_dir, unzip=True, quiet=False)
    root = find_gos_root(raw_dir)
    if not root:
        raise RuntimeError(f"download finished but train.csv + images/ not found under {raw_dir}")
    log(f"downloaded -> {root}")
    return root


def extract_zip(zip_path: str, raw_dir: str = "data/raw/gameofships") -> str:
    """Use a manually downloaded Kaggle zip instead of the API."""
    os.makedirs(raw_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    root = find_gos_root(raw_dir)
    if not root:
        raise RuntimeError(f"train.csv + images/ not found inside {zip_path}")
    return root


def prepare(root: str, out: str = "data/real", test_frac: float = 0.25, seed: int = 0,
            max_pool_per_class: Optional[int] = None, max_test_per_class: Optional[int] = None,
            log: Callable[[str], None] = print) -> Dict[str, Dict[str, int]]:
    """Stratified split of the labelled Kaggle train set into an unlabelled pool and a test set."""
    csv_path, img_dir = os.path.join(root, "train.csv"), os.path.join(root, "images")
    if not os.path.isfile(csv_path) or not os.path.isdir(img_dir):
        raise FileNotFoundError(f"expected {csv_path} and {img_dir}")
    by_class = {c: [] for c in CATEGORY.values()}
    missing = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            src = os.path.join(img_dir, row["image"].strip())
            if os.path.isfile(src):
                by_class[CATEGORY[int(row["category"])]].append(src)
            else:
                missing += 1
    if os.path.isdir(out):
        shutil.rmtree(out)
    rng = np.random.default_rng(seed)
    counts = {}
    for cls, files in by_class.items():
        files = sorted(files)
        rng.shuffle(files)
        n_test = int(round(len(files) * test_frac))
        test, pool = files[:n_test], files[n_test:]
        if max_test_per_class:
            test = test[:max_test_per_class]
        if max_pool_per_class:
            pool = pool[:max_pool_per_class]
        for split, part in (("test", test), ("pool", pool)):
            d = os.path.join(out, split, cls)
            os.makedirs(d, exist_ok=True)
            for src in part:
                shutil.copy2(src, os.path.join(d, os.path.basename(src)))
        counts[cls] = {"pool": len(pool), "test": len(test)}
        log(f"{cls:<9} pool={len(pool):5d}  test={len(test):5d}")
    if missing:
        log(f"warning: {missing} images listed in train.csv were not found")
    log(f"done -> {out}")
    return counts


def split_counts(root: str) -> Dict[str, Dict[str, int]]:
    """Per-class image counts of a prepared dataset (``root/<split>/<class>/``), {} if absent."""
    out: Dict[str, Dict[str, int]] = {}
    if not os.path.isdir(root):
        return out
    for split in sorted(os.listdir(root)):
        sp = os.path.join(root, split)
        if not os.path.isdir(sp):
            continue
        for cls in sorted(os.listdir(sp)):
            cp = os.path.join(sp, cls)
            if os.path.isdir(cp):
                out.setdefault(cls, {})[split] = len(os.listdir(cp))
    return out
