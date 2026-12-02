package com.escalavel.pca.decomp2;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveTask;

/**
 * Decomposição 2: PCA paralelo com divisão recursiva via ForkJoinPool.
 */
public class ForkJoinPCA implements PCAAlgorithm {

    private static final boolean DEBUG = true;   // true só para conferir; volte para false antes do commit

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

            throw new UnsupportedOperationException("Etapas 3 a 7 ainda não implementadas");
        } finally {
            pool.shutdown();
        }
    }

    // ===================== Tarefas Fork/Join =====================

    /** Soma cada coluna das linhas [inicio, fim). */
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
                for (int i = inicio; i < fim; i++) {        // ← cada linha do pedaço
                    double[] linha = data[i];
                    for (int j = 0; j < d; j++) {           // ← cada coluna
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

            for (int j = 0; j < d; j++) {                   // ← combina: soma posição a posição
                somaEsquerda[j] += somaDireita[j];
            }
            return somaEsquerda;
        }
    }
}