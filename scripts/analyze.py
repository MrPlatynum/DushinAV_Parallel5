#!/usr/bin/env python3
"""Графики и таблицы ЛР5 из report/raw/*.json: python scripts/analyze.py"""

import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"
VERSIONS = (
    ("cg_full", "3-1: по строкам, векторы по частям", "tab:blue"),
    ("cg_simple", "3-2: по строкам, векторы целиком", "tab:orange"),
    ("cg_2d", "ЛР5: блоки на сетке q x q", "tab:green"),
)


def load(name):
    with open(RAW / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def volume(version, M, N, p):
    """
    Сколько чисел за итерацию отправляет и принимает один процесс в векторных обменах, если MPI выбирает
    алгоритмы, оптимальные по объёму (Allgatherv, Reduce_scatter: n(1 - 1/P); Allreduce, Bcast, Reduce:
    2n(1 - 1/P), где n — длина вектора, P — число процессов в коммуникаторе).
    """
    if p == 1:
        return 0.0
    if version in ("cg_full", "cg_simple"):
        return 2 * N * (1 - 1 / p)
    q = math.isqrt(p)
    # Bcast p (N/q) и Reduce q (N/q) по столбцу сетки, Allreduce A p (M/q) по строке сетки.
    return 2 * (1 - 1 / q) * (2 * N + M) / q


COLLECTIVES = {"cg_full": 4, "cg_simple": 1, "cg_2d": 5}


def by_set(rows):
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    return sets


def strong_table(sets):
    table = []
    for name, rows in sets.items():
        t1 = min(rows[0][k]["iteration_mean"] for k, _, _ in VERSIONS)
        for r in rows:
            for key, _, _ in VERSIONS:
                if key not in r:
                    continue
                st = r[key]
                t = st["iteration_mean"]
                table.append(
                    {
                        "set": name,
                        "M": r["M"],
                        "N": r["N"],
                        "p": r["p"],
                        "version": key,
                        "ms_per_iteration": round(1e3 * t, 4),
                        "std_ms": round(1e3 * st["iteration_std"], 4),
                        "speedup": round(t1 / t, 3),
                        "efficiency": round(t1 / t / r["p"], 3),
                        "comm_share": round(st["comm_iteration"] / t, 3),
                        "volume_per_process": int(volume(key, r["M"], r["N"], r["p"])),
                        "collectives": COLLECTIVES[key] if r["p"] > 1 else 0,
                    }
                )
    return table


def plot_strong(sets, table):
    fig, axes = plt.subplots(len(sets), 3, figsize=(16, 3.6 * len(sets)), squeeze=False)
    for row_axes, (name, rows) in zip(axes, sets.items()):
        M, N = rows[0]["M"], rows[0]["N"]
        ps = [r["p"] for r in rows]
        for key, label, color in VERSIONS:
            pts = [t for t in table if t["set"] == name and t["version"] == key]
            x = [t["p"] for t in pts]
            row_axes[0].plot(
                x, [t["ms_per_iteration"] for t in pts], "o-", color=color, label=label
            )
            row_axes[1].plot(
                x, [t["speedup"] for t in pts], "o-", color=color, label=label
            )
            row_axes[2].plot(
                x, [t["efficiency"] for t in pts], "o-", color=color, label=label
            )
        row_axes[1].plot(ps, ps, "k:", lw=1, label="идеал")
        row_axes[2].axhline(1.0, color="k", ls=":", lw=1)
        titles = ("время итерации, мс", "ускорение S", "эффективность E")
        for ax, title in zip(row_axes, titles):
            ax.set_title(f"{name}: {M}x{N} — {title}", fontsize=10)
            ax.set_xlabel("процессов")
            ax.set_xticks(ps)
            ax.grid(alpha=0.3)
        row_axes[0].set_yscale("log")
        row_axes[1].set_ylim(0, max(2.5, row_axes[1].get_ylim()[1]))
        row_axes[2].set_ylim(0, 1.1)
    axes[0][1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "strong.png", dpi=110)
    plt.close(fig)


def plot_summary(sets, table):
    """Лучшее ускорение каждой версии на каждом наборе — одна картинка для сравнения."""
    names = list(sets)
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (key, label, color) in enumerate(VERSIONS):
        best = [
            max(t["speedup"] for t in table if t["set"] == n and t["version"] == key)
            for n in names
        ]
        xs = np.arange(len(names)) + (i - 1) * width
        ax.bar(xs, best, width, color=color, label=label)
        for x, v in zip(xs, best):
            ax.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=7)
    labels = [f"{n}\n{sets[n][0]['M']}x{sets[n][0]['N']}" for n in names]
    ax.set_xticks(np.arange(len(names)), labels)
    ax.set_ylabel("лучшее ускорение")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT / "summary.png", dpi=110)
    plt.close(fig)


def shapes_table(rows):
    table = []
    for r in rows:
        t2 = r["cg_2d"]["iteration_mean"]
        t_full, t_simple = (
            r["cg_full"]["iteration_mean"],
            r["cg_simple"]["iteration_mean"],
        )
        table.append(
            {
                "series": r["series"],
                "M": r["M"],
                "N": r["N"],
                "M_over_N": r["M"] / r["N"],
                "p": r["p"],
                "full_ms": round(1e3 * t_full, 4),
                "simple_ms": round(1e3 * t_simple, 4),
                "2d_ms": round(1e3 * t2, 4),
                "2d_vs_best_1d": round(t2 / min(t_full, t_simple), 3),
                "comm_full_ms": round(1e3 * r["cg_full"]["comm_iteration"], 4),
                "comm_simple_ms": round(1e3 * r["cg_simple"]["comm_iteration"], 4),
                "comm_2d_ms": round(1e3 * r["cg_2d"]["comm_iteration"], 4),
                "volume_ratio_model": round(
                    volume("cg_2d", r["M"], r["N"], r["p"])
                    / volume("cg_full", r["M"], r["N"], r["p"]),
                    3,
                ),
            }
        )
    return table


def plot_shapes(table):
    series = sorted({t["series"] for t in table}, reverse=True)
    ps = sorted({t["p"] for t in table})
    colors = dict(zip(ps, ("tab:blue", "tab:orange", "tab:red", "tab:purple")))
    fig, axes = plt.subplots(2, len(series), figsize=(13, 8.5), squeeze=False)
    for col, s in enumerate(series):
        pts = [t for t in table if t["series"] == s]
        mb = pts[0]["M"] * pts[0]["N"] * 8 / 1e6
        ax_t, ax_c = axes[0][col], axes[1][col]
        for p in ps:
            sel = sorted((t for t in pts if t["p"] == p), key=lambda t: t["M_over_N"])
            x = [t["M_over_N"] for t in sel]
            ax_t.plot(
                x,
                [t["2d_vs_best_1d"] for t in sel],
                "o-",
                color=colors[p],
                label=f"p = {p}, измерено",
            )
            ax_t.plot(
                x,
                [t["volume_ratio_model"] for t in sel],
                "--",
                color=colors[p],
                alpha=0.6,
                label=f"p = {p}, модель объёма",
            )
            ax_c.plot(
                x,
                [t["comm_2d_ms"] for t in sel],
                "o-",
                color=colors[p],
                label=f"ЛР5, p = {p}",
            )
            ax_c.plot(
                x,
                [min(t["comm_full_ms"], t["comm_simple_ms"]) for t in sel],
                "s:",
                color=colors[p],
                label=f"лучшая 3-1/3-2, p = {p}",
            )
        ax_t.axhline(1.0, color="k", lw=1)
        ax_t.set_title(f"{mb:.0f} МБ: время ЛР5 / время лучшей одномерной", fontsize=10)
        ax_c.set_title(f"{mb:.0f} МБ: время обменов за итерацию, мс", fontsize=10)
        for ax in (ax_t, ax_c):
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("M / N")
            ax.grid(alpha=0.3, which="both")
        # Модель объёма при M >> N уходит за 100, а измеренное время — нет: обрезаем, чтобы было видно точки.
        ax_t.set_ylim(0.3, 10)
        ax_t.legend(fontsize=7)
        ax_c.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "shapes.png", dpi=110)
    plt.close(fig)


def write_csv(name, table):
    with open(REPORT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def main():
    if (RAW / "strong.json").exists():
        sets = by_set(load("strong"))
        table = strong_table(sets)
        write_csv("strong", table)
        plot_strong(sets, table)
        plot_summary(sets, table)
    if (RAW / "shapes.json").exists():
        table = shapes_table(load("shapes"))
        write_csv("shapes", table)
        plot_shapes(table)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
