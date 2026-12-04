#!/usr/bin/env python3
"""
Gera os gráficos comparativos de escalabilidade (1 por dataset) a partir de
results/benchmark_summary.csv, conforme especificado nas instruções do trabalho.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_CSV = ROOT_DIR / "results" / "benchmark_summary.csv"
RESULTS_DIR = ROOT_DIR / "results"

LABELS = {
    "executor": "Decomposição 1 — ExecutorService (Blocos de Linhas)",
    "forkjoin": "Decomposição 2 — ForkJoinPool (Divisão Recursiva)",
}

DATASET_TITLES = {
    "covertype": "Escalabilidade PCA — Dataset Real (Covertype, 54 atributos)",
    "synthetic": "Escalabilidade PCA — Dataset Sintético Correlacionado (30 atributos)",
}

STAGE_COLS = [
    ("stage_mean_ms", "1. Média"),
    ("stage_center_ms", "2. Central."),
    ("stage_cov_ms", "3. Covar."),
    ("stage_jacobi_ms", "4. Jacobi"),
    ("stage_topk_ms", "5. Top-k"),
    ("stage_proj_ms", "6. Projeção"),
]


def load_summary(csv_path: Path):
    data = defaultdict(lambda: defaultdict(list))
    stage_data = defaultdict(dict)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ds = row["dataset"]
            decomp = row["decomp_key"]
            rows_n = int(row["rows"])
            data[ds][decomp].append((
                rows_n,
                float(row["median_ms"]),
                float(row["std_ms"]),
            ))
            if "stage_mean_ms" in row:
                stage_data[(ds, rows_n)][decomp] = {
                    col: float(row[col]) for col, _ in STAGE_COLS
                }
    for ds in data:
        for decomp in data[ds]:
            data[ds][decomp].sort(key=lambda x: x[0])
    return data, stage_data


def plot_dataset(ds_name: str, series_map: dict, out_path: Path):
    plt.figure(figsize=(9, 5.5))
    styles = {
        "executor": {"marker": "o", "linestyle": "-", "linewidth": 2.2},
        "forkjoin": {"marker": "s", "linestyle": "--", "linewidth": 2.2},
    }

    for decomp, points in series_map.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        st = styles.get(decomp, {"marker": "^", "linestyle": "-", "linewidth": 2.0})
        plt.plot(
            xs,
            ys,
            label=LABELS.get(decomp, decomp),
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            markersize=6,
        )

    plt.title(DATASET_TITLES.get(ds_name, f"Escalabilidade PCA — {ds_name}"), fontsize=13, pad=12)
    plt.xlabel("Tamanho do Dataset (Número de Pontos)", fontsize=11)
    plt.ylabel("Tempo de Execução — Mediana (ms)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Gráfico salvo: {out_path}")


def plot_stage_comparison(data: dict, stage_data: dict, out_path: Path):
    datasets = [ds for ds in ["covertype", "synthetic"] if ds in data]
    if not datasets or not stage_data:
        return

    fig, axes = plt.subplots(1, len(datasets), figsize=(12.2, 5.2), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    short_titles = {
        "covertype": "Covertype (D = 54)",
        "synthetic": "Sintético Correlacionado (D = 30)",
    }

    for ax, ds in zip(axes, datasets):
        max_n = max(p[0] for d in data[ds].values() for p in d)
        stages_map = stage_data.get((ds, max_n), {})
        if "executor" not in stages_map or "forkjoin" not in stages_map:
            continue

        exec_vals = [stages_map["executor"][col] for col, _ in STAGE_COLS]
        fj_vals = [stages_map["forkjoin"][col] for col, _ in STAGE_COLS]
        labels = [lbl for _, lbl in STAGE_COLS]
        xs = list(range(len(labels)))
        width = 0.36

        b1 = ax.bar([x - width / 2 for x in xs], exec_vals, width, label="ExecutorService", color="#005A2B")
        b2 = ax.bar([x + width / 2 for x in xs], fj_vals, width, label="ForkJoinPool", color="#1D4ED8")

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            fmt = f"{h:.1f}" if h >= 10 else f"{h:.2f}"
            ax.annotate(
                fmt,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        hybrid = sum(min(a, b) for a, b in zip(exec_vals, fj_vals))
        sum_exec = sum(exec_vals)
        sum_fj = sum(fj_vals)
        ax.set_title(
            f"{short_titles.get(ds, ds)} — N = {max_n:,}".replace(",", ".")
            + f"\n(Exec: {sum_exec:.1f} ms | FJ: {sum_fj:.1f} ms | Híbrido ótimo: {hybrid:.1f} ms)",
            fontsize=10.5,
            pad=10,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.5, rotation=15)
        ax.set_ylabel("Tempo Médio por Etapa (ms)", fontsize=10)
        ax.set_ylim(0, max(max(exec_vals), max(fj_vals)) * 1.18)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Gráfico de etapas salvo: {out_path}")


def main():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"Arquivo {SUMMARY_CSV} não encontrado. Execute scripts/run_benchmarks.py primeiro."
        )

    data, stage_data = load_summary(SUMMARY_CSV)
    for ds_name, series_map in data.items():
        out_path = RESULTS_DIR / f"scalability_{ds_name}.png"
        plot_dataset(ds_name, series_map, out_path)
    plot_stage_comparison(data, stage_data, RESULTS_DIR / "stages_comparison.png")


if __name__ == "__main__":
    main()
