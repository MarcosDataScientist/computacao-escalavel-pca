package com.escalavel.pca.decomp2;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

import java.util.concurrent.ForkJoinPool;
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

        final double[][] data = dataset.getData();
        final int n = dataset.getNumRows();
        final int d = dataset.getNumCols();


        //Pra validar o dataset
        if (numComponents<1 || numComponents>d){
            throw new IllegalArgumentException("Numero de componentes tem que ta entre 1 e  "+d);
        }

        if(n<2){
            throw new IllegalArgumentException("Numero de amostras tem que ser pelo menos 2");
        }


        //Criar o pool e garantir que ele seja fechado
        ForkJoinPool pool = new ForkJoinPool(Math.max(1,numThreads));

        try{
            throw new UnsupportedOperationException("As etapas ainda não foram implementadas");
        }

        finally{
            pool.shutdown();
        }

        
    }
}
