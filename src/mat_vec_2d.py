#!/usr/bin/env python3
"""
Умножение матрицы на вектор b = A x с двумерным разбиением матрицы на блоки (часть 1).

Запуск: mpiexec -n 4 python src/mat_vec_2d.py [--data-dir data/matvec] [--output Results_parallel.dat]
Число процессов — полный квадрат: 1, 4, 9, 16, ...
"""

import argparse

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import (
        CommTimer,
        Grid,
        Layout,
        broadcast_sizes,
        gather_col_vector,
        load_on_root,
        scatter_matrix,
        scatter_row_vector,
        write_vector,
    )
except ImportError:
    from .mpi_common import (
        CommTimer,
        Grid,
        Layout,
        broadcast_sizes,
        gather_col_vector,
        load_on_root,
        scatter_matrix,
        scatter_row_vector,
        write_vector,
    )

__all__ = ["matrix_vector_product", "main"]


def matrix_vector_product(A_part, x_part, comm_row, timer=None):
    """
    Каждый процесс умножает свой блок на свою часть x; вклады блоков одной строки сетки
    складываются Reduce. Возвращает b_part на процессах первого столбца сетки, на остальных — None.
    """
    timer = timer or CommTimer()
    M_part = A_part.shape[0]
    b_part_temp = np.dot(A_part, x_part)
    b_part = np.empty(M_part, dtype=np.float64) if comm_row.Get_rank() == 0 else None
    recvbuf = [b_part, M_part, MPI.DOUBLE] if b_part is not None else None
    timer(
        comm_row.Reduce, [b_part_temp, M_part, MPI.DOUBLE], recvbuf, op=MPI.SUM, root=0
    )
    return b_part


def main():
    parser = argparse.ArgumentParser(
        description="b = A x с двумерным разбиением матрицы"
    )
    parser.add_argument(
        "--data-dir",
        default="data/matvec",
        help="каталог с in.dat, AData.dat, xData.dat",
    )
    parser.add_argument("--output", default="Results_parallel.dat")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    grid = Grid(comm)
    A, x = load_on_root(comm, args.data_dir, "xData.dat", vector_axis=1)
    M, N = broadcast_sizes(comm, None if A is None else A.shape)
    layout = Layout(grid, M, N)
    A_part = scatter_matrix(grid, layout, A)
    x_part = scatter_row_vector(grid, layout, x)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    b_part = matrix_vector_product(A_part, x_part, grid.comm_row, timer)
    b = gather_col_vector(grid, layout, b_part)
    elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
    comm_time = comm.reduce(timer.total, op=MPI.MAX, root=0)

    if grid.rank == 0:
        write_vector(args.output, b)
        ok = np.allclose(b, np.dot(A, x), rtol=1e-12, atol=1e-12)
        print(
            f"M = {M}, N = {N}, processes = {comm.Get_size()} (grid {grid.num_row}x{grid.num_col})"
        )
        print(f"Time: {elapsed:.6f} seconds (Reduce: {comm_time:.6f} s)")
        print(f"Check with numpy.dot: {'OK' if ok else 'MISMATCH'}")
        print(f"Result written to {args.output}")
    grid.free()


if __name__ == "__main__":
    main()
