"""One-shot data setup for the real-photo experiments.

1. downloads real ship photos (Kaggle "Game of Deep Learning: Ship datasets", 6,252 labelled photos)
2. splits them into data/real (full) and data/real_lite (class-balanced subset for fast CPU runs)
3. renders the synthetic source domain data/synthetic_gos if it is missing

  python scripts/download_real_data.py                     # via Kaggle API (~/.kaggle/kaggle.json)
  python scripts/download_real_data.py --zip archive.zip   # from a zip downloaded in the browser
"""
import argparse
import os

import _path  # noqa: F401
from sim2real.data import real
from sim2real.data.synthetic import CLASSES, generate_split

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="manually downloaded Kaggle zip")
    ap.add_argument("--raw", default="data/raw/gameofships")
    ap.add_argument("--lite-pool", type=int, default=200, help="pool images per class in data/real_lite")
    ap.add_argument("--lite-test", type=int, default=80, help="test images per class in data/real_lite")
    a = ap.parse_args()

    print("== [1/3] real ship photos", flush=True)
    root = real.extract_zip(a.zip, a.raw) if a.zip else real.download(a.raw)
    print("\n== [2/3] splitting: full real target set -> data/real", flush=True)
    real.prepare(root, "data/real")
    print("\n== [2/3] splitting: lite real target set -> data/real_lite", flush=True)
    real.prepare(root, "data/real_lite", max_pool_per_class=a.lite_pool, max_test_per_class=a.lite_test)

    print("\n== [3/3] synthetic source domain -> data/synthetic_gos", flush=True)
    if os.path.isdir("data/synthetic_gos/sim/train"):
        print("already rendered")
    else:
        generate_split("data/synthetic_gos/sim/train", 500, "sim", 1, 128, CLASSES, taxonomy="gos")
        generate_split("data/synthetic_gos/sim/test", 100, "sim", 2, 128, CLASSES, taxonomy="gos")
    print("\nDATA READY", flush=True)
