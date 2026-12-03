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

    private static final boolean DEBUG = false;   // true só para conferir; false antes do commit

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

            throw new UnsupportedOperationException("Etapas 5 a 7 ainda não implementadas");
        } finally {
            pool.shutdown();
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
}