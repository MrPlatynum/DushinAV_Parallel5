"""
Версии метода сопряжённых градиентов из ЛР3 (разбиение матрицы по строкам) для сравнения с двумерной.

Программа 3-1 (cg_full): векторы длины N по частям; за итерацию Allgatherv, Reduce_scatter, 2 Allreduce.
Программа 3-2 (cg_simple): векторы целиком у всех; за итерацию один Allreduce вектора длины N.
"""

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import RR_FLOOR, auxiliary_arrays_determination
except ImportError:
    from .mpi_common import RR_FLOOR, auxiliary_arrays_determination


def parallel_dot(comm, u_part, v_part, timer):
    local = np.array([np.dot(u_part, v_part)])
    total = np.empty(1)
    timer(comm.Allreduce, [local, MPI.DOUBLE], [total, MPI.DOUBLE], op=MPI.SUM)
    return total[0]


def cg_full(comm, A_part, b_part, N, maxiter, timer):
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    N_part = int(rcounts_N[comm.Get_rank()])
    x_part = np.zeros(N_part)
    x = np.empty(N)
    p = np.empty(N)
    r_part = np.empty(N_part)
    q_part = np.empty(N_part)
    p_part = np.zeros(N_part)

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            timer(
                comm.Allgatherv,
                [x_part, N_part, MPI.DOUBLE],
                [x, rcounts_N, displs_N, MPI.DOUBLE],
            )
            r_temp = A_part.T @ (A_part @ x - b_part)
            timer(
                comm.Reduce_scatter,
                [r_temp, N, MPI.DOUBLE],
                [r_part, N_part, MPI.DOUBLE],
                recvcounts=rcounts_N,
                op=MPI.SUM,
            )
        else:
            r_part -= q_part / pq
        rr = parallel_dot(comm, r_part, r_part, timer)
        if s == 1:
            rr0 = rr
        if rr <= RR_FLOOR * rr0:
            break
        p_part += r_part / rr
        timer(
            comm.Allgatherv,
            [p_part, N_part, MPI.DOUBLE],
            [p, rcounts_N, displs_N, MPI.DOUBLE],
        )
        q_temp = A_part.T @ (A_part @ p)
        timer(
            comm.Reduce_scatter,
            [q_temp, N, MPI.DOUBLE],
            [q_part, N_part, MPI.DOUBLE],
            recvcounts=rcounts_N,
            op=MPI.SUM,
        )
        pq = parallel_dot(comm, p_part, q_part, timer)
        x_part -= p_part / pq
        s += 1
    return x_part, s - 1


def cg_simple(comm, A_part, b_part, N, maxiter, timer):
    x = np.zeros(N)
    r = np.empty(N)
    q = np.empty(N)
    p = np.zeros(N)

    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            r_temp = A_part.T @ (A_part @ x - b_part)
            timer(
                comm.Allreduce, [r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM
            )
        else:
            r -= q / pq
        rr = np.dot(r, r)
        if s == 1:
            rr0 = rr
        if rr <= RR_FLOOR * rr0:
            break
        p += r / rr
        q_temp = A_part.T @ (A_part @ p)
        timer(comm.Allreduce, [q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)
        pq = np.dot(p, q)
        x -= p / pq
        s += 1
    return x, s - 1


def gather_vector(comm, x_part, N):
    """Собирает распределённый по rcounts_N вектор на процессе 0."""
    rcounts_N, displs_N = auxiliary_arrays_determination(N, comm.Get_size())
    x = np.empty(N) if comm.Get_rank() == 0 else None
    recvbuf = [x, rcounts_N, displs_N, MPI.DOUBLE] if x is not None else None
    comm.Gatherv([x_part, MPI.DOUBLE], recvbuf, root=0)
    return x
