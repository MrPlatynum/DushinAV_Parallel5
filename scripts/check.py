#!/usr/bin/env python3
"""
Проверка на небольших системах: mpiexec -n P python scripts/check.py [M N]  (P — полный квадрат)

Сравнивает с numpy: рассылку блоков через временные коммуникаторы, b = A x и A^T b с двумерным
разбиением, двумерный и одномерные методы сопряжённых градиентов, генерацию блоков по частям.
"""

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cg_1d import cg_full, cg_simple, gather_vector  # noqa: E402
from cg_2d import conjugate_gradient_method  # noqa: E402
from mat_vec_2d import matrix_vector_product  # noqa: E402
from mpi_common import (  # noqa: E402
    CommTimer,
    Grid,
    Layout,
    auxiliary_arrays_determination,
    gather_col_vector,
    gather_row_vector,
    scatter_col_vector,
    scatter_matrix,
    scatter_row_vector,
)
from synthetic import block  # noqa: E402


def main():
    M, N = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (3000, 200)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    grid = Grid(comm)
    layout = Layout(grid, M, N)

    A, b = block(M, N, (0, M), (0, N)) if rank == 0 else (None, None)
    x = np.cos(np.arange(N)) if rank == 0 else None
    A_part = scatter_matrix(grid, layout, A)

    i, j = rank // grid.num_col, rank % grid.num_col
    rcounts_M, displs_M = auxiliary_arrays_determination(M, grid.num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, grid.num_col)
    generated, b_rows = block(
        M,
        N,
        (displs_M[i], displs_M[i] + rcounts_M[i]),
        (displs_N[j], displs_N[j] + rcounts_N[j]),
    )
    same_blocks = comm.allreduce(int(np.array_equal(generated, A_part)), op=MPI.MIN)

    x_part = scatter_row_vector(grid, layout, x)
    ax = gather_col_vector(
        grid, layout, matrix_vector_product(A_part, x_part, grid.comm_row)
    )

    b_part = scatter_col_vector(grid, layout, b)
    x0 = np.zeros(layout.N_part)
    xs, iters_2d = conjugate_gradient_method(
        A_part, b_part, x0, N, grid.comm_row, grid.comm_col
    )
    x_2d = gather_row_vector(grid, layout, xs)

    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    A_strip, b_strip = block(M, N, (displs[rank], displs[rank] + rcounts[rank]), (0, N))
    xs, iters_full = cg_full(comm, A_strip, b_strip, N, N, CommTimer())
    x_full = gather_vector(comm, xs, N)
    x_simple, iters_simple = cg_simple(comm, A_strip, b_strip, N, N, CommTimer())
    grid.free()

    if rank == 0:
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        ok = bool(same_blocks) and np.allclose(ax, A @ x, rtol=1e-12, atol=1e-10)
        line = f"p={comm.Get_size()} grid {grid.num_row}x{grid.num_col} M={M} N={N}: "
        line += (
            f"blocks {'OK' if same_blocks else 'FAIL'}, A x {'OK' if ok else 'FAIL'}"
        )
        for name, sol, its in (
            ("cg_2d", x_2d, iters_2d),
            ("cg_full", x_full, iters_full),
            ("cg_simple", x_simple, iters_simple),
        ):
            diff = np.linalg.norm(sol - x_ref) / np.linalg.norm(x_ref)
            ok &= diff < 1e-8
            line += f", {name} {its} it. diff {diff:.1e}"
        print(line + ("" if ok else "  MISMATCH"))


if __name__ == "__main__":
    main()
