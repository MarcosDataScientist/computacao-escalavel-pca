package com.escalavel.pca.core;

import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

/**
 * Interface comum para garantir execução e saída padronizadas entre as duas decomposições.
 */
public interface PCAAlgorithm {
    String getName();

    PCAResult fitAndTransform(Dataset dataset, int numComponents, int numThreads);
}
