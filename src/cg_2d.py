#!/usr/bin/env python3
"""
Метод сопряжённых градиентов для A^T A x = A^T b с двумерным разбиением матрицы (часть 2).

Векторы длины N (x, p, r, q) хранятся по частям в первой строке сетки процессов, векторы длины M
(b, A x, A p) — в первом столбце; векторов полной длины N или M нет ни на одном процессе.
Запуск: mpiexec -n 4 python src/cg_2d.py [--data-dir data/cg] [--tol 0] [--maxiter N]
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
        gather_row_vector,
        load_on_root,
        scatter_col_vector,
        scatter_matrix,
        scatter_row_vector,
        should_stop,
        write_vector,
    )
except ImportError:
    from .mpi_common import (
        CommTimer,
        Grid,
        Layout,
        broadcast_sizes,
        gather_row_vector,
        load_on_root,
        scatter_col_vector,
        scatter_matrix,
        scatter_row_vector,
        should_stop,
        write_vector,
    )

__all__ = ["conjugate_gradient_method", "solve", "main"]


def conjugate_gradient_method(
    A_part, b_part, x_part, N, comm_row, comm_col, tol=0.0, maxiter=None, timer=None
):
    """
    x_part нужен на первой строке сетки, b_part — на первом столбце. Возвращает (x_part, число итераций);
    результат имеет смысл на первой строке сетки. x_part и b_part не изменяются.
    """
    timer = timer or CommTimer()
    maxiter = N if maxiter is None else maxiter
    M_part, N_part = A_part.shape
    first_row = comm_col.Get_rank() == 0
    first_col = comm_row.Get_rank() == 0

    x_part = x_part.copy()
    r_part = np.empty(N_part, dtype=np.float64)
    q_part = np.empty(N_part, dtype=np.float64)
    q_part_temp = np.empty(N_part, dtype=np.float64)
    Ap_part = np.empty(M_part, dtype=np.float64)
    residual = np.empty(M_part, dtype=np.float64)
    # p_part и (r, r) рассылаются вниз по столбцам одним Bcast: без (r, r) остальные строки сетки
    # не узнали бы, что первая строка остановилась, и зависли бы в следующем обмене.
    p_buf = np.zeros(N_part + 1, dtype=np.float64)
    p_part = p_buf[:N_part]
    scal_local = np.empty(1, dtype=np.float64)
    scal = np.empty(1, dtype=np.float64)

    def row_dot(u_part, v_part):
        scal_local[0] = np.dot(u_part, v_part)
        timer(
            comm_row.Allreduce,
            [scal_local, 1, MPI.DOUBLE],
            [scal, 1, MPI.DOUBLE],
            op=MPI.SUM,
        )
        return scal[0]

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            # r = A^T (A x - b): A x собирается в первом столбце, там вычитается b, разность — вдоль строк.
            timer(comm_col.Bcast, [x_part, N_part, MPI.DOUBLE], root=0)
            Ax_part_temp = np.dot(A_part, x_part)
            timer(
                comm_row.Reduce,
                [Ax_part_temp, M_part, MPI.DOUBLE],
                [residual, M_part, MPI.DOUBLE],
                op=MPI.SUM,
                root=0,
            )
            if first_col:
                residual -= b_part
            timer(comm_row.Bcast, [residual, M_part, MPI.DOUBLE], root=0)
            r_part_temp = np.dot(A_part.T, residual)
            timer(
                comm_col.Reduce,
                [r_part_temp, N_part, MPI.DOUBLE],
                [r_part, N_part, MPI.DOUBLE],
                op=MPI.SUM,
                root=0,
            )
        elif first_row:
            r_part -= q_part / pq

        if first_row:
            rr = row_dot(r_part, r_part)
            if s == 1:
                rr0 = rr
            if not should_stop(rr, rr0, tol):
                p_part += r_part / rr
            p_buf[N_part] = rr
        timer(comm_col.Bcast, [p_buf, N_part + 1, MPI.DOUBLE], root=0)
        rr = p_buf[N_part]
        if s == 1:
            rr0 = rr
        if should_stop(rr, rr0, tol):
            break

        # q = A^T A p: A p нужен целиком всей строке сетки (Allreduce), A^T (A p) собирается в первой строке.
        Ap_part_temp = np.dot(A_part, p_part)
        timer(
            comm_row.Allreduce,
            [Ap_part_temp, M_part, MPI.DOUBLE],
            [Ap_part, M_part, MPI.DOUBLE],
            op=MPI.SUM,
        )
        np.dot(A_part.T, Ap_part, out=q_part_temp)
        timer(
            comm_col.Reduce,
            [q_part_temp, N_part, MPI.DOUBLE],
            [q_part, N_part, MPI.DOUBLE],
            op=MPI.SUM,
            root=0,
        )
        if first_row:
            # (p, q) нужно и здесь, и на следующей итерации при обновлении r: считаем один раз.
            pq = row_dot(p_part, q_part)
            x_part -= p_part / pq
        s += 1
    return x_part, s - 1


def solve(grid, A=None, b=None, tol=0.0, maxiter=None):
    """A и b нужны только на процессе 0; x возвращается только на нём. Результат: (x, info)."""
    comm = grid.comm
    M, N = broadcast_sizes(comm, None if A is None else A.shape)
    layout = Layout(grid, M, N)
    A_part = scatter_matrix(grid, layout, A)
    b_part = scatter_col_vector(grid, layout, b)
    x0 = np.zeros(N, dtype=np.float64) if grid.rank == 0 else None
    x_part = scatter_row_vector(grid, layout, x0, bcast=False)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    x_part, iterations = conjugate_gradient_method(
        A_part, b_part, x_part, N, grid.comm_row, grid.comm_col, tol, maxiter, timer
    )
    loop = MPI.Wtime() - t0
    x = gather_row_vector(grid, layout, x_part)
    return x, {"iterations": iterations, "loop": loop, "comm": timer.total}


def main():
    parser = argparse.ArgumentParser(
        description="Метод сопряжённых градиентов с двумерным разбиением матрицы"
    )
    parser.add_argument(
        "--data-dir", default="data/cg", help="каталог с in.dat, AData.dat, bData.dat"
    )
    parser.add_argument("--output", default="Results_cg_2d.dat")
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="остановка при ||r|| < tol * ||r0||; 0 — до N итераций",
    )
    parser.add_argument("--maxiter", type=int, default=None, help="по умолчанию N")
    args = parser.parse_args()
    if args.tol < 0:
        parser.error("tol должен быть неотрицательным")

    comm = MPI.COMM_WORLD
    grid = Grid(comm)
    A, b = load_on_root(comm, args.data_dir, "bData.dat", vector_axis=0)
    x, info = solve(grid, A, b, args.tol, args.maxiter)
    loop = comm.reduce(info["loop"], op=MPI.MAX, root=0)
    comm_time = comm.reduce(info["comm"], op=MPI.MAX, root=0)
    grid.free()
    if grid.rank != 0:
        return

    x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
    diff = np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)
    residual = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    write_vector(args.output, x)
    M, N = A.shape
    print(
        f"M = {M}, N = {N}, processes = {comm.Get_size()} (grid {grid.num_row}x{grid.num_col})"
    )
    print(f"Iterations: {info['iterations']}")
    print(f"CG loop time: {loop:.6f} seconds (communication: {comm_time:.6f} s)")
    print(f"||Ax - b|| / ||b|| = {residual:.6e}")
    print(f"||x - x_ref|| / ||x_ref|| = {diff:.3e}  (x_ref = numpy lstsq(A, b))")
    if args.tol == 0.0:
        print(f"Check with numpy: {'OK' if diff < 1e-6 else 'MISMATCH'}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
