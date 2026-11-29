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


def load_summary(csv_path: Path):
    data = defaultdict(lambda: defaultdict(list))
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ds = row["dataset"]
            decomp = row["decomp_key"]
            data[ds][decomp].append((
                int(row["rows"]),
                float(row["mean_ms"]),
                float(row["std_ms"]),
            ))
    for ds in data:
        for decomp in data[ds]:
            data[ds][decomp].sort(key=lambda x: x[0])
    return data


def plot_dataset(ds_name: str, series_map: dict, out_path: Path):
    plt.figure(figsize=(9, 5.5))
    styles = {
        "executor": {"marker": "o", "linestyle": "-", "linewidth": 2.2},
        "forkjoin": {"marker": "s", "linestyle": "--", "linewidth": 2.2},
    }

    for decomp, points in series_map.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        errs = [p[2] for p in points]
        st = styles.get(decomp, {"marker": "^", "linestyle": "-", "linewidth": 2.0})
        plt.errorbar(
            xs,
            ys,
            yerr=errs,
            capsize=3,
            label=LABELS.get(decomp, decomp),
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
        )

    plt.title(DATASET_TITLES.get(ds_name, f"Escalabilidade PCA — {ds_name}"), fontsize=13, pad=12)
    plt.xlabel("Tamanho do Dataset (Número de Pontos)", fontsize=11)
    plt.ylabel("Tempo de Execução (ms)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Gráfico salvo: {out_path}")


def main():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"Arquivo {SUMMARY_CSV} não encontrado. Execute scripts/run_benchmarks.py primeiro."
        )

    data = load_summary(SUMMARY_CSV)
    for ds_name, series_map in data.items():
        out_path = RESULTS_DIR / f"scalability_{ds_name}.png"
        plot_dataset(ds_name, series_map, out_path)


if __name__ == "__main__":
    main()
