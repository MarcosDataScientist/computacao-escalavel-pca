package com.escalavel.pca.decomp2;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;
import java.util.concurrent.RecursiveTask;

/**
 * Decomposição 2: PCA paralelo com divisão recursiva via ForkJoinPool.
 */
public class ForkJoinPCA implements PCAAlgorithm {

    private static final boolean DEBUG = true;   // true só para conferir; false antes do commit

    private final int threshold;

    public ForkJoinPCA(int threshold) {
        if (threshold <= 0) {
            throw new IllegalArgumentException("Threshold deve ser positivo.");
        }
        this.threshold = threshold;
    }

    public int getThreshold() {
        return threshold;
    }

    @Override
    public String getName() {
        return "forkjoin_recursive";
    }

    @Override
    public PCAResult fitAndTransform(Dataset dataset, int numComponents, int numThreads) {
        final double[][] data = dataset.getData();
        final int n = dataset.getNumRows();
        final int d = dataset.getNumCols();

        // Validações
        if (numComponents < 1 || numComponents > d) {
            throw new IllegalArgumentException("Número de componentes tem que estar entre 1 e " + d);
        }
        if (n < 2) {
            throw new IllegalArgumentException("Número de amostras tem que ser pelo menos 2");
        }

        // Criar o pool e garantir que ele seja fechado
        ForkJoinPool pool = new ForkJoinPool(Math.max(1, numThreads));
        try {
            // Etapa 2: média
            final double[] means = pool.invoke(new MediaTask(data, 0, n, d, threshold));
            for (int j = 0; j < d; j++) {
                means[j] /= n;
            }

            if (DEBUG) {
                System.out.println("medias[0..2] = " + means[0] + ", " + means[1] + ", " + means[2]);
            }

            // Etapa 3: centralização (cópia; o Dataset original não é alterado)
            final double[][] centered = new double[n][];
            pool.invoke(new CentralizaTask(data, centered, means, 0, n, d, threshold));

            if (DEBUG) {
                double somaColuna0 = 0.0;
                for (int i = 0; i < n; i++) {
                    somaColuna0 += centered[i][0];
                }
                System.out.println("media da coluna 0 centralizada (deve ser ~0) = " + (somaColuna0 / n));
            }

            // Etapa 4: covariância
            final double[][] cov = pool.invoke(new CovarianciaTask(centered, 0, n, d, threshold));
            for (int a = 0; a < d; a++) {
                for (int b = a; b < d; b++) {
                    cov[a][b] /= (n - 1);
                    cov[b][a] = cov[a][b];
                }
            }

            if (DEBUG) {
                System.out.println("cov[0][0] = " + cov[0][0]);
                System.out.println("cov[0][1] = " + cov[0][1]);
                if (d > 9) {
                    System.out.println("cov[5][9] = " + cov[5][9]);
                }
            }

            // Etapa 5a: autovalores e autovetores (Jacobi sequencial)
            final double[][] a = new double[d][];
            for (int i = 0; i < d; i++) {
                a[i] = cov[i].clone();      // cópia: o Jacobi destrói a matriz, e o cov vai no resultado
            }
            final double[][] v = new double[d][d];
            for (int i = 0; i < d; i++) {
                v[i][i] = 1.0;              // identidade
            }
            jacobiSequencial(a, v);
            // Agora: a[j][j] = autovalor j, e a coluna j de v = autovetor j

            // Etapa 6: ordenação / seleção top-k
            final int k = numComponents;
            final double[] autovalores = new double[d];
            double total = 0.0;
            for (int j = 0; j < d; j++) {
                autovalores[j] = a[j][j];
                total += a[j][j];           // soma de TODOS os autovalores (= traço da covariância)
            }

            final int[] top = pool.invoke(new TopKTask(autovalores, 0, d, k, LIMIAR_PEQUENO));

            final double[] eigenvalues = new double[k];
            final double[] explainedVarianceRatio = new double[k];
            final double[][] components = new double[k][d];   // formato [k][D]: uma linha por componente
            for (int c = 0; c < k; c++) {
                eigenvalues[c] = autovalores[top[c]];
                explainedVarianceRatio[c] = (total > 0) ? eigenvalues[c] / total : 0.0;
                for (int j = 0; j < d; j++) {
                    components[c][j] = v[j][top[c]];          // coluna de v vira linha de components
                }
                fixarSinal(components[c]);
            }

            if (DEBUG) {
                System.out.println("eigenvalues = " + java.util.Arrays.toString(eigenvalues));
                System.out.println("explainedVarianceRatio = " + java.util.Arrays.toString(explainedVarianceRatio));
                System.out.println("components[0][0..9] = " + java.util.Arrays.toString(
                        java.util.Arrays.copyOf(components[0], Math.min(10, d))));
            }

            // Etapa 7: projeção dos dados nos k componentes
            final double[][] transformed = new double[n][];
            pool.invoke(new ProjecaoTask(centered, components, transformed, 0, n, d, k, threshold));

            if (DEBUG) {
                double variancia0 = 0.0;
                for (int i = 0; i < n; i++) {
                    variancia0 += transformed[i][0] * transformed[i][0];
                }
                variancia0 /= (n - 1);
                System.out.println("variancia da coluna 0 projetada (deve ser = eigenvalues[0]) = " + variancia0);
                System.out.println("transformed[0] = " + java.util.Arrays.toString(transformed[0]));
            }

            return new PCAResult(getName(), n, d, k, numThreads, means, cov,
                    eigenvalues, components, explainedVarianceRatio, transformed);
        } finally {
            pool.shutdown();
        }
    }

    /**
     * Limiar das etapas que trabalham sobre as D colunas (top-k e, depois, o Jacobi paralelo).
     * PROVISÓRIO: o --threshold é pensado para as 150 mil linhas; com só 54 valores ele
     * nunca dividiria. A decisão final (fixo ou derivado do --threshold) ainda está em aberto.
     */
    private static final int LIMIAR_PEQUENO = 8;

    // ===================== Jacobi (Etapa 5) =====================

    private static final int MAX_VARREDURAS = 100;
    private static final double TOLERANCIA = 1e-12;

    /**
     * Etapa 5a: Jacobi cíclico sequencial.
     * Diagonaliza a matriz simétrica a (in-place) e acumula as rotações em v.
     * No fim, a[j][j] são os autovalores e as colunas de v, os autovetores.
     */
    private static void jacobiSequencial(double[][] a, double[][] v) {
        int d = a.length;
        double limite = TOLERANCIA * TOLERANCIA * somaQuadrados(a, true);
        if (limite == 0.0) {
            return;                                     // matriz toda zero: nada a fazer
        }

        for (int varredura = 0; varredura < MAX_VARREDURAS; varredura++) {
            if (somaQuadrados(a, false) <= limite) {
                return;                                 // fora da diagonal já é praticamente zero
            }
            for (int p = 0; p < d - 1; p++) {
                for (int q = p + 1; q < d; q++) {
                    rotacionar(a, v, p, q);
                }
            }
        }
    }

    /** Soma dos quadrados dos elementos; com incluirDiagonal = false, só os de fora da diagonal. */
    private static double somaQuadrados(double[][] a, boolean incluirDiagonal) {
        double soma = 0.0;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a.length; j++) {
                if (i == j && !incluirDiagonal) {
                    continue;
                }
                soma += a[i][j] * a[i][j];
            }
        }
        return soma;
    }

    /** Uma rotação de Jacobi que zera a[p][q] (e a[q][p]). */
    private static void rotacionar(double[][] a, double[][] v, int p, int q) {
        if (Math.abs(a[p][q]) < 1e-300) {
            return;                                     // já é zero
        }
        double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        double t = (theta == 0.0) ? 1.0
                : Math.signum(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1.0));
        double c = 1.0 / Math.sqrt(t * t + 1.0);
        double s = t * c;
        int d = a.length;

        // Linhas p e q de A
        for (int j = 0; j < d; j++) {
            double ap = a[p][j];
            double aq = a[q][j];
            a[p][j] = c * ap - s * aq;
            a[q][j] = s * ap + c * aq;
        }
        // Colunas p e q de A e de V
        for (int i = 0; i < d; i++) {
            double ap = a[i][p];
            double aq = a[i][q];
            a[i][p] = c * ap - s * aq;
            a[i][q] = s * ap + c * aq;

            double vp = v[i][p];
            double vq = v[i][q];
            v[i][p] = c * vp - s * vq;
            v[i][q] = s * vp + c * vq;
        }
        // Remove o resíduo numérico do elemento que acabou de ser anulado
        a[p][q] = 0.0;
        a[q][p] = 0.0;
    }

    /** Convenção 4: o maior elemento (em módulo) do autovetor fica positivo. */
    private static void fixarSinal(double[] vetor) {
        int maior = 0;
        for (int j = 1; j < vetor.length; j++) {
            if (Math.abs(vetor[j]) > Math.abs(vetor[maior])) {
                maior = j;
            }
        }
        if (vetor[maior] < 0) {
            for (int j = 0; j < vetor.length; j++) {
                vetor[j] = -vetor[j];
            }
        }
    }

    // ===================== Tarefas Fork/Join =====================

    /** Etapa 2: soma cada coluna das linhas [inicio, fim). */
    private static class MediaTask extends RecursiveTask<double[]> {
        private final double[][] data;
        private final int inicio, fim, d, threshold;

        MediaTask(double[][] data, int inicio, int fim, int d, int threshold) {
            this.data = data;
            this.inicio = inicio;
            this.fim = fim;
            this.d = d;
            this.threshold = threshold;
        }

        @Override
        protected double[] compute() {
            if (fim - inicio <= threshold) {
                double[] soma = new double[d];
                for (int i = inicio; i < fim; i++) {
                    double[] linha = data[i];
                    for (int j = 0; j < d; j++) {
                        soma[j] += linha[j];
                    }
                }
                return soma;
            }

            int meio = (inicio + fim) / 2;
            MediaTask esquerda = new MediaTask(data, inicio, meio, d, threshold);
            MediaTask direita  = new MediaTask(data, meio, fim, d, threshold);

            esquerda.fork();
            double[] somaDireita  = direita.compute();
            double[] somaEsquerda = esquerda.join();

            for (int j = 0; j < d; j++) {
                somaEsquerda[j] += somaDireita[j];
            }
            return somaEsquerda;
        }
    }

    /** Etapa 3: escreve em centered[i] a linha i menos as médias, para i em [inicio, fim). */
    private static class CentralizaTask extends RecursiveAction {
        private final double[][] data, centered;
        private final double[] means;
        private final int inicio, fim, d, threshold;

        CentralizaTask(double[][] data, double[][] centered, double[] means,
                       int inicio, int fim, int d, int threshold) {
            this.data = data;
            this.centered = centered;
            this.means = means;
            this.inicio = inicio;
            this.fim = fim;
            this.d = d;
            this.threshold = threshold;
        }

        @Override
        protected void compute() {
            if (fim - inicio <= threshold) {
                for (int i = inicio; i < fim; i++) {
                    double[] origem = data[i];
                    double[] linha = new double[d];
                    for (int j = 0; j < d; j++) {
                        linha[j] = origem[j] - means[j];
                    }
                    centered[i] = linha;
                }
                return;
            }

            int meio = (inicio + fim) / 2;
            CentralizaTask esquerda = new CentralizaTask(data, centered, means, inicio, meio, d, threshold);
            CentralizaTask direita  = new CentralizaTask(data, centered, means, meio, fim, d, threshold);

            esquerda.fork();
            direita.compute();
            esquerda.join();
        }
    }

    /**
     * Etapa 4: soma de x[a] * x[b] sobre as linhas centralizadas [inicio, fim).
     * Só o triângulo superior (b >= a) é calculado; o espelhamento é feito no fitAndTransform.
     */
    private static class CovarianciaTask extends RecursiveTask<double[][]> {
        private final double[][] centered;
        private final int inicio, fim, d, threshold;

        CovarianciaTask(double[][] centered, int inicio, int fim, int d, int threshold) {
            this.centered = centered;
            this.inicio = inicio;
            this.fim = fim;
            this.d = d;
            this.threshold = threshold;
        }

        @Override
        protected double[][] compute() {
            if (fim - inicio <= threshold) {
                double[][] c = new double[d][d];
                for (int i = inicio; i < fim; i++) {
                    double[] x = centered[i];
                    for (int a = 0; a < d; a++) {
                        double xa = x[a];
                        if (xa == 0.0) {
                            continue;   // linha inteira de produtos seria zero
                        }
                        double[] ca = c[a];
                        for (int b = a; b < d; b++) {
                            ca[b] += xa * x[b];
                        }
                    }
                }
                return c;
            }

            int meio = (inicio + fim) / 2;
            CovarianciaTask esquerda = new CovarianciaTask(centered, inicio, meio, d, threshold);
            CovarianciaTask direita  = new CovarianciaTask(centered, meio, fim, d, threshold);

            esquerda.fork();
            double[][] covDireita  = direita.compute();
            double[][] covEsquerda = esquerda.join();

            for (int a = 0; a < d; a++) {
                for (int b = a; b < d; b++) {
                    covEsquerda[a][b] += covDireita[a][b];
                }
            }
            return covEsquerda;
        }
    }

    /**
     * Etapa 6: índices dos k maiores valores em [inicio, fim), do maior para o menor.
     * Empate: o menor índice vem primeiro (resultado determinístico).
     */
    private static class TopKTask extends RecursiveTask<int[]> {
        private final double[] valores;
        private final int inicio, fim, k, threshold;

        TopKTask(double[] valores, int inicio, int fim, int k, int threshold) {
            this.valores = valores;
            this.inicio = inicio;
            this.fim = fim;
            this.k = k;
            this.threshold = threshold;
        }

        @Override
        protected int[] compute() {
            if (fim - inicio <= threshold) {
                // Ordenação por inserção dos índices do pedaço (o pedaço é pequeno)
                int tamanho = fim - inicio;
                int[] indices = new int[tamanho];
                for (int t = 0; t < tamanho; t++) {
                    int candidato = inicio + t;
                    int pos = t;
                    while (pos > 0 && valores[candidato] > valores[indices[pos - 1]]) {
                        indices[pos] = indices[pos - 1];   // empurra os menores para a direita
                        pos--;
                    }
                    indices[pos] = candidato;
                }
                return java.util.Arrays.copyOf(indices, Math.min(k, tamanho));
            }

            int meio = (inicio + fim) / 2;
            TopKTask esquerda = new TopKTask(valores, inicio, meio, k, threshold);
            TopKTask direita  = new TopKTask(valores, meio, fim, k, threshold);

            esquerda.fork();
            int[] topDireita  = direita.compute();
            int[] topEsquerda = esquerda.join();

            return juntar(topEsquerda, topDireita);
        }

        /** Junta duas listas já ordenadas e fica com os k primeiros (como o merge do merge sort). */
        private int[] juntar(int[] x, int[] y) {
            int[] resultado = new int[Math.min(k, x.length + y.length)];
            int i = 0, j = 0;
            for (int pos = 0; pos < resultado.length; pos++) {
                // >= : no empate, x (pedaço da esquerda, índices menores) vem primeiro
                if (i < x.length && (j >= y.length || valores[x[i]] >= valores[y[j]])) {
                    resultado[pos] = x[i++];
                } else {
                    resultado[pos] = y[j++];
                }
            }
            return resultado;
        }
    }

    /** Etapa 7: transformed[i][c] = produto escalar de centered[i] com components[c], para i em [inicio, fim). */
    private static class ProjecaoTask extends RecursiveAction {
        private final double[][] centered, components, transformed;
        private final int inicio, fim, d, k, threshold;

        ProjecaoTask(double[][] centered, double[][] components, double[][] transformed,
                     int inicio, int fim, int d, int k, int threshold) {
            this.centered = centered;
            this.components = components;
            this.transformed = transformed;
            this.inicio = inicio;
            this.fim = fim;
            this.d = d;
            this.k = k;
            this.threshold = threshold;
        }

        @Override
        protected void compute() {
            if (fim - inicio <= threshold) {
                for (int i = inicio; i < fim; i++) {
                    double[] x = centered[i];
                    double[] saida = new double[k];
                    for (int c = 0; c < k; c++) {
                        double[] componente = components[c];
                        double soma = 0.0;
                        for (int j = 0; j < d; j++) {
                            soma += x[j] * componente[j];
                        }
                        saida[c] = soma;
                    }
                    transformed[i] = saida;
                }
                return;
            }

            int meio = (inicio + fim) / 2;
            ProjecaoTask esquerda = new ProjecaoTask(centered, components, transformed, inicio, meio, d, k, threshold);
            ProjecaoTask direita  = new ProjecaoTask(centered, components, transformed, meio, fim, d, k, threshold);

            esquerda.fork();
            direita.compute();
            esquerda.join();
        }
    }
}
