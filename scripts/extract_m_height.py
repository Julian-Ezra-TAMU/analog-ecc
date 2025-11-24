#!/usr/bin/env python3
"""
Export key, m-height, and matrix from two pickle files into a text file.

Assumes:
  1) matrices_pkl: dict-like, key -> np.ndarray
  2) mheights_pkl: dict-like, key -> float

Output format (for each key):

Key: [9, 4, 2]
m_height: 1.234567
matrix:
[[...]
 [...]]

----------------------------------------
"""

import argparse
import pickle
import os
import ast

import numpy as np


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize_key_for_sort(k):
    """
    Try to turn string keys like "[9, 4, 2]" or "(9,4,2)" into a Python tuple
    so sorting is nice. If that fails, just return the original key.
    """
    if isinstance(k, str):
        try:
            v = ast.literal_eval(k)
            if isinstance(v, (list, tuple)):
                return tuple(v)
        except Exception:
            return k
    return k


def export_to_text(matrices_pkl, mheights_pkl, out_path=None):
    print(f"Loading matrices from: {matrices_pkl}")
    matrices = load_pickle(matrices_pkl)
    print(f"  type: {type(matrices)}, len: {len(matrices)}")

    print(f"Loading m-heights from: {mheights_pkl}")
    mheights = load_pickle(mheights_pkl)
    print(f"  type: {type(mheights)}, len: {len(mheights)}")

    keys_m = set(matrices.keys())
    keys_h = set(mheights.keys())
    common = keys_m & keys_h

    if not common:
        raise RuntimeError("No common keys between matrices and m-heights pickle files!")

    if common != keys_m or common != keys_h:
        print("⚠ Warning: key sets differ between the two pickles.")
        print(f"  matrices-only keys: {len(keys_m - keys_h)}")
        print(f"  mheights-only keys: {len(keys_h - keys_m)}")
        print("  → proceeding with intersection only.")

    # Choose output path
    if out_path is None:
        base = os.path.splitext(os.path.basename(mheights_pkl))[0]
        out_path = f"{base}_mheight_dump.txt"

    # Sort keys in a nice order
    sorted_keys = sorted(common, key=lambda k: normalize_key_for_sort(k))

    print(f"Writing text output to: {out_path}")
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, key in enumerate(sorted_keys):
            G = matrices[key]
            h = mheights[key]

            # Nice printing for numpy arrays
            matrix_str = np.array2string(
                np.array(G),
                precision=6,
                suppress_small=False,
                max_line_width=120,
            )

            f.write(f"Key: {repr(key)}\n")
            f.write(f"m_height: {h}\n")
            f.write("matrix:\n")
            f.write(matrix_str + "\n")
            f.write("-" * 40 + "\n")

    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrices_pkl", help="Pickle file: dict key -> np.ndarray (generator matrix)")
    parser.add_argument("mheights_pkl", help="Pickle file: dict key -> float (m-height)")
    parser.add_argument(
        "--out",
        default=None,
        help="Output text file (default: <mheights_pkl>_mheight_dump.txt)",
    )
    args = parser.parse_args()

    export_to_text(args.matrices_pkl, args.mheights_pkl, args.out)


if __name__ == "__main__":
    main()
