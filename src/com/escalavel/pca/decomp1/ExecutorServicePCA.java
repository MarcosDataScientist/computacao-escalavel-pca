package com.escalavel.pca.decomp1;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

/**
 * Decomposição 1: PCA paralelo com particionamento estático em blocos via ExecutorService.
 */
public class ExecutorServicePCA implements PCAAlgorithm {

    @Override
    public String getName() {
        return "executor_row_blocks";
    }

    @Override
    public PCAResult fitAndTransform(Dataset dataset, int numComponents, int numThreads) {
        throw new UnsupportedOperationException("Não implementado.");
    }
}
