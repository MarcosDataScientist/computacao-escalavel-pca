#!/usr/bin/env python3
"""
Prepara os 2 datasets numéricos (150.000 linhas cada) para os testes de escalabilidade do PCA:
  1. covertype_150k.csv: UCI Covertype (54 atributos numéricos reais, sem coluna alvo).
  2. synthetic_correlated_150k.csv: dataset sintético com 30 atributos contínuos correlacionados.
"""

import csv
import gzip
import math
import os
import random
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"

COVERTYPE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
COVERTYPE_GZ = DATASETS_DIR / "covtype.data.gz"
COVERTYPE_CSV = DATASETS_DIR / "covertype_150k.csv"
SYNTHETIC_CSV = DATASETS_DIR / "synthetic_correlated_150k.csv"

TARGET_ROWS = 150_000


def covertype_headers():
    base = [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
    ]
    wilderness = [f"Wilderness_Area_{i}" for i in range(1, 5)]
    soil = [f"Soil_Type_{i}" for i in range(1, 41)]
    return base + wilderness + soil


def prepare_covertype():
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    if not COVERTYPE_GZ.exists():
        print(f"Baixando Covertype de {COVERTYPE_URL}...")
        urllib.request.urlretrieve(COVERTYPE_URL, COVERTYPE_GZ)
        print(f"Download concluído: {COVERTYPE_GZ} ({COVERTYPE_GZ.stat().st_size} bytes)")

    print("Lendo e embaralhando registros do Covertype...")
    rows = []
    with gzip.open(COVERTYPE_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            # As 54 primeiras colunas são atributos numéricos; a 55ª é o rótulo Cover_Type.
            if len(parts) != 55:
                continue
            rows.append(parts[:54])

    rng = random.Random(42)
    rng.shuffle(rows)
    selected = rows[:TARGET_ROWS]

    headers = covertype_headers()
    with open(COVERTYPE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(selected)

    print(f"Gerado {COVERTYPE_CSV}: {len(selected)} linhas x {len(headers)} colunas")


def prepare_synthetic():
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    num_cols = 30
    num_factors = 6
    rng = random.Random(2026)

    # Matriz de cargas latentes (30 x 6) com escalas heterogêneas por grupo de atributos
    loadings = []
    scales = []
    for j in range(num_cols):
        row_load = [rng.uniform(-1.5, 1.5) for _ in range(num_factors)]
        # Reforça estrutura de blocos correlacionados
        dominant = j % num_factors
        row_load[dominant] += 2.5 if j % 2 == 0 else -2.5
        loadings.append(row_load)

        if j < 10:
            scales.append(1.0)
        elif j < 20:
            scales.append(10.0)
        else:
            scales.append(100.0)

    offsets = [rng.uniform(-20.0, 20.0) * scales[j] for j in range(num_cols)]
    headers = [f"feature_{j + 1}" for j in range(num_cols)]

    print("Gerando dataset sintético correlacionado (150.000 x 30)...")
    with open(SYNTHETIC_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for _ in range(TARGET_ROWS):
            z = [rng.gauss(0.0, 1.0) for _ in range(num_factors)]
            # Adiciona não-linearidade leve em um fator para enriquecer a distribuição
            z[0] = z[0] + 0.25 * (z[1] * z[1] - 1.0)
            row = []
            for j in range(num_cols):
                val = offsets[j]
                w = loadings[j]
                signal = (
                    w[0] * z[0]
                    + w[1] * z[1]
                    + w[2] * z[2]
                    + w[3] * z[3]
                    + w[4] * z[4]
                    + w[5] * z[5]
                )
                noise = rng.gauss(0.0, 0.35)
                val += scales[j] * (signal + noise)
                row.append(f"{val:.4f}")
            writer.writerow(row)

    print(f"Gerado {SYNTHETIC_CSV}: {TARGET_ROWS} linhas x {num_cols} colunas")


def main():
    prepare_covertype()
    prepare_synthetic()


if __name__ == "__main__":
    main()
