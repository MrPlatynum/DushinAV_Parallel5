#!/usr/bin/env python3
"""
Замер трёх версий метода сопряжённых градиентов при P процессах (запускается из benchmark.py):
  mpiexec -n P python scripts/worker.py M N ITERS REPEATS
Результат — одна строка JSON. Двумерная версия меряется, только если P — полный квадрат.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cg_1d import cg_full, cg_simple, gather_vector  # noqa: E402
from cg_2d import conjugate_gradient_method  # noqa: E402
from mpi_common import (  # noqa: E402
    CommTimer,
    Grid,
    Layout,
    auxiliary_arrays_determination,
    gather_row_vector,
)
from synthetic import block  # noqa: E402

COMM = MPI.COMM_WORLD


def worst(*values):
    """Максимум каждого значения по процессам (результат только на процессе 0)."""
    local = np.array(values, dtype=np.float64)
    out = np.empty_like(local)
    COMM.Reduce(local, out, op=MPI.MAX, root=0)
    return out


def timed(func, repeats, warmup_seconds=0.3):
    """func() -> (result, comm_time). Среднее и медиана по повторам: полное время и время обменов."""
    # Прогрев по времени, а не по числу вызовов: на малых задачах пара вызовов длится доли миллисекунды,
    # и процессор не успевает выйти на рабочую частоту. Решение принимается общим allreduce,
    # иначе процессы сделали бы разное число вызовов с коллективными операциями и зависли.
    t_start = MPI.Wtime()
    while True:
        result, _ = func()
        if COMM.allreduce(MPI.Wtime() - t_start, op=MPI.MIN) >= warmup_seconds:
            break
    totals, comms = [], []
    for _ in range(repeats):
        COMM.Barrier()
        t0 = MPI.Wtime()
        result, comm_time = func()
        w = worst(MPI.Wtime() - t0, comm_time)
        totals.append(w[0])
        comms.append(w[1])
    if COMM.Get_rank() != 0:
        return None, result
    return {
        "total_mean": float(np.mean(totals)),
        "total_median": float(np.median(totals)),
        "total_std": float(np.std(totals)),
        "comm_mean": float(np.mean(comms)),
        "repeats": repeats,
    }, result


def with_timer(kernel):
    timer = CommTimer()
    return kernel(timer), timer.total


def per_iteration(stats, iterations):
    for key in ("total_mean", "total_median", "total_std", "comm_mean"):
        stats[
            key.replace("total", "iteration").replace("comm_mean", "comm_iteration")
        ] = (stats[key] / iterations)
    stats["iterations"] = iterations
    return stats


def run_1d(M, N, iters, repeats, row):
    rcounts, displs = auxiliary_arrays_determination(M, COMM.Get_size())
    rank = COMM.Get_rank()
    A_part, b_part = block(M, N, (displs[rank], displs[rank] + rcounts[rank]), (0, N))
    solutions = {}
    for name, cg in (("cg_full", cg_full), ("cg_simple", cg_simple)):
        stats, (xs, its) = timed(
            lambda cg=cg: with_timer(lambda t: cg(COMM, A_part, b_part, N, iters, t)),
            repeats,
        )
        x = xs if name == "cg_simple" else gather_vector(COMM, xs, N)
        if rank == 0:
            row[name] = per_iteration(stats, its)
            solutions[name] = x
    return solutions


def run_2d(M, N, iters, repeats, row):
    grid = Grid(COMM)
    layout = Layout(grid, M, N)
    i, j = grid.rank // grid.num_col, grid.rank % grid.num_col
    rcounts_M, displs_M = auxiliary_arrays_determination(M, grid.num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, grid.num_col)
    rows = (displs_M[i], displs_M[i] + rcounts_M[i])
    cols = (displs_N[j], displs_N[j] + rcounts_N[j])
    A_part, b_part = block(M, N, rows, cols)
    x0 = np.zeros(layout.N_part)
    stats, (x_part, its) = timed(
        lambda: with_timer(
            lambda t: conjugate_gradient_method(
                A_part,
                b_part,
                x0,
                N,
                grid.comm_row,
                grid.comm_col,
                maxiter=iters,
                timer=t,
            )
        ),
        repeats,
    )
    x = gather_row_vector(grid, layout, x_part)
    grid.free()
    if grid.rank == 0:
        row["cg_2d"] = per_iteration(stats, its)
        row["grid"] = f"{grid.num_row}x{grid.num_col}"
    return x


def main():
    M, N, iters, repeats = (int(v) for v in sys.argv[1:5])
    p = COMM.Get_size()
    row = {"M": M, "N": N, "p": p}
    solutions = run_1d(M, N, iters, repeats, row)
    if math.isqrt(p) ** 2 == p:
        x_2d = run_2d(M, N, iters, repeats, row)
        if COMM.Get_rank() == 0:
            solutions["cg_2d"] = x_2d
    if COMM.Get_rank() == 0:
        ref = solutions["cg_full"]
        row["versions_diff"] = max(
            float(np.linalg.norm(v - ref) / np.linalg.norm(ref))
            for v in solutions.values()
        )
        print(json.dumps(row))


if __name__ == "__main__":
    main()
