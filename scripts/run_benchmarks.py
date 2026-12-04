#!/usr/bin/env python3
"""
Automatiza a compilação, execução dos testes de escalabilidade e coleta de métricas
para as duas decomposições do PCA em Java sob os mesmos recursos de JVM e threads.
"""

import argparse
import csv
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
BIN_DIR = ROOT_DIR / "bin"
DATASETS_DIR = ROOT_DIR / "datasets"
RESULTS_DIR = ROOT_DIR / "results"

DEFAULT_SIZES = [10_000, 30_000, 50_000, 70_000, 90_000, 110_000, 130_000, 150_000]
DECOMPS = ["executor", "forkjoin"]
STAGE_KEYS = ["mean_ms", "center_ms", "cov_ms", "jacobi_ms", "topk_ms", "proj_ms"]


def compile_java():
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    java_files = sorted(str(p) for p in SRC_DIR.rglob("*.java"))
    if not java_files:
        raise RuntimeError("Nenhum arquivo .java encontrado em src/")
    cmd = ["javac", "-d", str(BIN_DIR)] + java_files
    print("Compilando projeto Java...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError("Falha na compilação Java. Verifique se o JDK está instalado e no PATH.")
    print(f"Compilação concluída ({len(java_files)} arquivos).")


def parse_benchmark_line(stdout: str) -> dict:
    for line in stdout.splitlines():
        if line.startswith("BENCHMARK|"):
            parts = line.split("|")[1:]
            parsed = {}
            for item in parts:
                k, v = item.split("=", 1)
                parsed[k] = v
            return parsed
    raise RuntimeError(f"Saída BENCHMARK não encontrada:\n{stdout}")


def run_single(decomp: str, csv_path: Path, size: int, components: int, threads: int,
               threshold: int, warmup: int, heap: str, output_dir: Path | None) -> dict:
    cmd = [
        "java",
        f"-Xms{heap}",
        f"-Xmx{heap}",
        "-cp",
        str(BIN_DIR),
        "com.escalavel.pca.Main",
        "--decomp", decomp,
        "--input", str(csv_path),
        "--limit", str(size),
        "--components", str(components),
        "--threads", str(threads),
        "--threshold", str(threshold),
        "--warmup", str(warmup),
    ]
    if output_dir is not None:
        cmd.extend(["--output", str(output_dir)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Erro ao executar {decomp} ({csv_path.name}, n={size}):\n{res.stderr or res.stdout}"
        )
    return parse_benchmark_line(res.stdout)


def main():
    parser = argparse.ArgumentParser(description="Executa benchmarks de escalabilidade do PCA.")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--components", type=int, default=5)
    parser.add_argument("--threshold", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--heap", type=str, default="2g", help="Tamanho fixo de heap (-Xms/-Xmx).")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    args = parser.parse_args()

    compile_java()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("covertype", DATASETS_DIR / "covertype_150k.csv"),
        ("synthetic", DATASETS_DIR / "synthetic_correlated_150k.csv"),
    ]

    for _, path in datasets:
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset não encontrado: {path}. Execute 'python3 scripts/prepare_datasets.py' primeiro."
            )

    raw_rows = []
    summary_rows = []

    for ds_name, ds_path in datasets:
        for size in args.sizes:
            for decomp in DECOMPS:
                times = []
                stage_times = {sk: [] for sk in STAGE_KEYS}
                algo_name = decomp
                cols = 0
                for rep in range(1, args.repeats + 1):
                    out_dir = (
                        RESULTS_DIR / "runs" / f"{ds_name}_{size}_{decomp}"
                        if rep == 1
                        else None
                    )
                    metrics = run_single(
                        decomp=decomp,
                        csv_path=ds_path,
                        size=size,
                        components=args.components,
                        threads=args.threads,
                        threshold=args.threshold,
                        warmup=args.warmup,
                        heap=args.heap,
                        output_dir=out_dir,
                    )
                    algo_ms = float(metrics["algo_ms"])
                    io_ms = float(metrics["io_ms"])
                    algo_name = metrics["decomp"]
                    cols = int(metrics["cols"])
                    times.append(algo_ms)

                    raw_entry = {
                        "dataset": ds_name,
                        "rows": size,
                        "cols": cols,
                        "decomp_key": decomp,
                        "algorithm": algo_name,
                        "threads": args.threads,
                        "repeat": rep,
                        "io_ms": f"{io_ms:.3f}",
                        "algo_ms": f"{algo_ms:.4f}",
                    }
                    for sk in STAGE_KEYS:
                        val = float(metrics[sk])
                        stage_times[sk].append(val)
                        raw_entry[f"stage_{sk}"] = f"{val:.4f}"
                    raw_rows.append(raw_entry)

                    print(
                        f"[{ds_name}] n={size:>6} | {decomp:<8} | rep {rep}/{args.repeats} "
                        f"| algo={algo_ms:.3f} ms (io={io_ms:.1f} ms)"
                    )

                mean_ms = statistics.mean(times)
                median_ms = statistics.median(times)
                std_ms = statistics.stdev(times) if len(times) > 1 else 0.0
                summary_entry = {
                    "dataset": ds_name,
                    "rows": size,
                    "cols": cols,
                    "decomp_key": decomp,
                    "algorithm": algo_name,
                    "threads": args.threads,
                    "repeats": args.repeats,
                    "mean_ms": f"{mean_ms:.4f}",
                    "median_ms": f"{median_ms:.4f}",
                    "std_ms": f"{std_ms:.4f}",
                    "min_ms": f"{min(times):.4f}",
                    "max_ms": f"{max(times):.4f}",
                }
                for sk in STAGE_KEYS:
                    summary_entry[f"stage_{sk}"] = f"{statistics.mean(stage_times[sk]):.4f}"
                summary_rows.append(summary_entry)

    raw_csv = RESULTS_DIR / "benchmark_raw.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_csv = RESULTS_DIR / "benchmark_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nResultados salvos em:\n  - {raw_csv}\n  - {summary_csv}")


if __name__ == "__main__":
    main()
