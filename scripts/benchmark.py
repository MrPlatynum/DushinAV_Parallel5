#!/usr/bin/env python3
"""
Эксперименты части 3; сырые результаты — report/raw/*.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py                # всё (около 25 минут)
python scripts/benchmark.py strong         # только сильная масштабируемость
python scripts/benchmark.py shapes         # только зависимость от формы матрицы
"""

import os

# Иначе numpy.dot сам использовал бы несколько ядер и исказил сравнение по числу процессов.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"

# (N, M). A, B, C — наборы ЛР4, уменьшенные по M в 40 раз, как там; S — малый набор ЛР4.
# Q, QS и W добавлены, чтобы было видно, при какой форме матрицы выигрывает двумерное разбиение.
SETS = {
    "A": (200, 500_000),
    "B": (500, 200_000),
    "C": (1000, 50_000),
    "S": (500, 2000),
    "Q": (10_000, 10_000),
    "QS": (1000, 1000),
    "W": (40_000, 2000),
}
REPEATS = {"A": 5, "B": 5, "C": 5, "S": 50, "Q": 5, "QS": 50, "W": 5}
# Время малых задач (данные в кэше) от запуска к запуску гуляет на десятки процентов при разбросе
# внутри запуска в единицы процентов, поэтому их запускаем несколько раз и усредняем по запускам.
LAUNCHES = {"S": 3, "QS": 3}
PROCS = [int(v) for v in os.environ.get("LAB5_PROCS", "1,4,9,16").split(",")]
ITERS = (
    5  # меньше, чем нужно до сходимости: у всех версий одинаковая вычислительная работа
)

# Одинаковое число элементов M*N, разная форма: 200 МБ (упирается в память) и 8 МБ (помещается в кэш L3).
SHAPES = {
    "big": [
        (250_000, 100),
        (50_000, 500),
        (12_500, 2000),
        (5000, 5000),
        (2000, 12_500),
        (500, 50_000),
    ],
    "small": [(10_000, 100), (2000, 500), (1000, 1000), (500, 2000), (100, 10_000)],
}
SHAPE_PROCS = [p for p in PROCS if p > 1]
SHAPE_REPEATS = {"big": 5, "small": 50}
SHAPE_LAUNCHES = {"big": 1, "small": 3}
VERSIONS = ("cg_full", "cg_simple", "cg_2d")


def run_worker(p, M, N, repeats):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    worker = str(ROOT / "scripts" / "worker.py")
    cmd = [
        mpiexec,
        "-n",
        str(p),
        sys.executable,
        worker,
        str(M),
        str(N),
        str(ITERS),
        str(repeats),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def measure(p, M, N, repeats, launches=1):
    """Несколько независимых запусков; средние по запускам, разброс между запусками — в launch_spread."""
    runs = [run_worker(p, M, N, repeats) for _ in range(launches)]
    row = runs[0]
    row["launches"] = launches
    row["versions_diff"] = max(r["versions_diff"] for r in runs)
    for key in VERSIONS:
        if key not in row:
            continue
        means = [r[key]["iteration_mean"] for r in runs]
        for field in (
            "iteration_mean",
            "iteration_median",
            "iteration_std",
            "comm_iteration",
        ):
            row[key][field] = sum(r[key][field] for r in runs) / launches
        row[key]["launch_spread"] = (max(means) - min(means)) / row[key][
            "iteration_mean"
        ]
    return row


def describe(r):
    versions = [k for k in VERSIONS if k in r]
    times = ", ".join(f"{k} {1e3 * r[k]['iteration_mean']:.3f}" for k in versions)
    return (
        f"{r['M']}x{r['N']} p={r['p']}: {times} ms/it (diff {r['versions_diff']:.1e})"
    )


def strong():
    rows = []
    for name, (N, M) in SETS.items():
        for p in PROCS:
            r = measure(p, M, N, REPEATS[name], LAUNCHES.get(name, 1))
            r["set"] = name
            rows.append(r)
            print(f"strong {name} {describe(r)}", flush=True)
    return rows


def shapes():
    rows = []
    for series, shape_list in SHAPES.items():
        for M, N in shape_list:
            for p in SHAPE_PROCS:
                r = measure(p, M, N, SHAPE_REPEATS[series], SHAPE_LAUNCHES[series])
                r["series"] = series
                rows.append(r)
                print(f"shapes {series} {describe(r)}", flush=True)
    return rows


EXPERIMENTS = {"strong": strong, "shapes": shapes}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or EXPERIMENTS:
        rows = EXPERIMENTS[name]()
        with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    print(f"Saved to {RAW}")


if __name__ == "__main__":
    main()
