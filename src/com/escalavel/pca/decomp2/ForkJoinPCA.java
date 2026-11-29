package com.escalavel.pca.decomp2;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

/**
 * Decomposição 2: PCA paralelo com divisão recursiva via ForkJoinPool.
 */
public class ForkJoinPCA implements PCAAlgorithm {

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
        throw new UnsupportedOperationException("Não implementado.");
    }
}
