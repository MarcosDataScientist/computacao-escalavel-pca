# Trabalho Prático de Computação Escalável (UEL 2026/2) — Grupo 6

Repositório do Trabalho Semestral da disciplina **Computação Escalável** (Universidade Estadual de Londrina — Profa. Larissa C. Shimomura).

## Integrantes (Grupo 6 — 3 pessoas)
- **Guilherme Terziotti** ([@guiterzi](https://github.com/guiterzi))
- **Lucas Silva** ([@luticaa](https://github.com/luticaa))
- **Marcos Vinicius Beregula** ([@MarcosDataScientist](https://github.com/MarcosDataScientist))

---

## Escopo do Projeto
- **Tarefa:** Redução de Dimensionalidade
- **Algoritmo:** **PCA** (*Principal Component Analysis*)
- **Linguagem:** **Java** puro (sem bibliotecas externas para o algoritmo)
- **Duas Decomposições Avaliadas (sob interface única `PCAAlgorithm`):**
  1. **Decomposição 1 (`ExecutorServicePCA`):** particionamento estático em blocos contíguos com `ExecutorService` (`Callable`/`Future`) aplicado em todas as etapas do PCA (média, centralização, covariância, Jacobi em pares disjuntos, ordenação/seleção *top-k* e projeção).
  2. **Decomposição 2 (`ForkJoinPCA`):** divisão recursiva *divide-and-conquer* com `ForkJoinPool` (`RecursiveTask`/`RecursiveAction` com limiar configurável `--threshold`) cobrindo todas as seis etapas do algoritmo.

---

## Estrutura do Repositório

```text
computacao-escalavel-pca/
├── datasets/                          # CSVs numéricos gerados por prepare_datasets.py (ignorados no git)
├── results/                           # Métricas e gráficos gerados pelos benchmarks
├── scripts/
│   ├── prepare_datasets.py            # Prepara Covertype (150k x 54) e Sintético (150k x 30)
│   ├── run_benchmarks.py              # Compila, executa e mede escalabilidade (10k..150k)
│   └── plot_scalability.py            # Gera gráficos comparativos (Tamanho vs Tempo em ms)
└── src/com/escalavel/pca/
    ├── Main.java                      # Ponto de entrada e medição isolada (sem I/O)
    ├── cli/RunConfig.java             # Leitura e validação dos argumentos CLI
    ├── core/PCAAlgorithm.java         # Interface comum das duas decomposições
    ├── model/Dataset.java             # Matriz de entrada N x D
    ├── model/PCAResult.java           # Saída padronizada comum
    ├── io/CsvDatasetReader.java       # Leitura inicial do CSV (fora da medição)
    ├── io/ResultWriter.java           # Escrita final padronizada dos resultados
    ├── decomp1/ExecutorServicePCA.java# Decomposição 1 (ExecutorService)
    └── decomp2/ForkJoinPCA.java       # Decomposição 2 (ForkJoinPool)
```

---

## Datasets Utilizados (10.000 a 150.000 pontos)
1. **Dataset 1 (Real) — Covertype (`covertype_150k.csv`):** 150.000 registros amostrados aleatoriamente (seed fixa `42`) do dataset UCI *Covertype*, mantendo os **54 atributos numéricos** (10 contínuos + 44 binários).
2. **Dataset 2 (Sintético) — Correlacionado (`synthetic_correlated_150k.csv`):** 150.000 registros × **30 atributos contínuos** gerados a partir de 6 fatores latentes com escalas heterogêneas e ruído gaussiano (seed `2026`).

Para baixar/gerar os datasets localmente:
```bash
python3 scripts/prepare_datasets.py
```

---

## Como Compilar e Executar

### Ambiente via Docker (Recomendado para reprodutibilidade)

1. Construir a imagem (inclui JDK 21, `python3` e `matplotlib`):
```bash
docker build -t pca-paralelo .
```

2. Preparar os datasets dentro do container (montando o diretório local em `/app`):
```bash
docker run --rm -v "$(pwd):/app" pca-paralelo python3 scripts/prepare_datasets.py
```

3. Compilar e rodar manualmente com recursos controlados (ex.: 4 vCPUs e 4 GB de RAM):
```bash
docker run --rm --cpus="4" --memory="4g" -v "$(pwd):/app" pca-paralelo bash -c '
  mkdir -p bin && javac -d bin $(find src -name "*.java") &&
  java -Xms2g -Xmx2g -cp bin com.escalavel.pca.Main \
    --decomp executor \
    --input datasets/covertype_150k.csv \
    --limit 150000 \
    --components 5 \
    --threads 4 \
    --output results/manual_executor
'
```

4. Rodar todos os benchmarks de escalabilidade e gerar os gráficos:
```bash
docker run --rm --cpus="4" --memory="4g" -v "$(pwd):/app" pca-paralelo bash -c '
  python3 scripts/run_benchmarks.py --threads 4 --components 5 --repeats 3 --warmup 1 --heap 2g &&
  python3 scripts/plot_scalability.py
'
```

---

## Prazos da Disciplina
- **03/12/2026:** Entrega do Relatório Final em PDF no Google Classroom (submissão individual de cópia do relatório do grupo) + código no GitHub.
- **04/12/2026:** Apresentação Final (~20 minutos).

---

## Declaração de Uso de Inteligência Artificial (Seção 5.1)

Em conformidade estrita com a **Seção 5.1 (Política de Uso de Inteligência Artificial)** das instruções da disciplina:
- **Leitura de entrada, estrutura de saída padronizada e medição isolada de tempo:** auxílio de IA na criação do esqueleto utilitário em:
  - `src/com/escalavel/pca/io/CsvDatasetReader.java`
  - `src/com/escalavel/pca/io/ResultWriter.java`
  - `src/com/escalavel/pca/model/Dataset.java`, `PCAResult.java`, `core/PCAAlgorithm.java`, `cli/RunConfig.java` e `Main.java`
- **Preparação de datasets, container Docker, automação de benchmarks e geração de gráficos:** auxílio de IA em:
  - `Dockerfile`
  - `scripts/prepare_datasets.py`
  - `scripts/run_benchmarks.py`
  - `scripts/plot_scalability.py`
