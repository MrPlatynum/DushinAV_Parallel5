#!/usr/bin/env python3
"""
Генерация in.dat, AData.dat, xData.dat (для mat_vec_2d.py) и bData.dat (для cg_2d.py):
b = A x_true + шум, x_true[i] = sin(2 pi i / N).
python scripts/generate_data.py --M 7 --N 5 --out data/uneven_7x5
"""

import argparse
import os

import numpy as np


def make_system(M, N, seed=42, noise=0.01):
    """Возвращает (A, x, b): x — вектор для умножения, b — правая часть; noise — относительный шум в b."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, N))
    x = rng.standard_normal(N)
    x_true = np.sin(2 * np.pi * np.arange(N) / N)
    b_exact = A @ x_true
    b = b_exact + noise * np.linalg.norm(b_exact) / np.sqrt(M) * rng.standard_normal(M)
    return A, x, b


def write_system(A, x, b, output_dir):
    M, N = A.shape
    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, "AData.dat"), A.reshape(-1), fmt="%.17g")
    np.savetxt(os.path.join(output_dir, "xData.dat"), x, fmt="%.17g")
    np.savetxt(os.path.join(output_dir, "bData.dat"), b, fmt="%.17g")
    with open(os.path.join(output_dir, "in.dat"), "w") as f:
        f.write(f"{N}\n{M}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Генерация тестовых данных")
    parser.add_argument("--M", type=int, required=True, help="число строк A")
    parser.add_argument("--N", type=int, required=True, help="число столбцов A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise", type=float, default=0.01, help="относительный шум в b"
    )
    parser.add_argument(
        "--out", required=True, help="каталог для файлов (перезаписываются)"
    )
    args = parser.parse_args()
    A, x, b = make_system(args.M, args.N, args.seed, args.noise)
    write_system(A, x, b, args.out)
    print(f"Generated M={args.M}, N={args.N} in {args.out}")
