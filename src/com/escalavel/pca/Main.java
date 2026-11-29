package com.escalavel.pca;

import com.escalavel.pca.cli.RunConfig;
import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.io.CsvDatasetReader;
import com.escalavel.pca.io.ResultWriter;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

/**
 * Ponto de entrada para execução e cronometragem das duas decomposições do PCA.
 */
public class Main {

    public static void main(String[] args) throws Exception {
        RunConfig cfg = RunConfig.parseOrExit(args);
        if (cfg == null) {
            return;
        }

        PCAAlgorithm algorithm = cfg.createAlgorithm();

        long ioStart = System.nanoTime();
        Dataset dataset = CsvDatasetReader.read(cfg.getInputPath(), cfg.getLimit());
        long ioNanos = System.nanoTime() - ioStart;

        int k = Math.min(cfg.getComponents(), dataset.getNumCols());
        for (int w = 0; w < cfg.getWarmup(); w++) {
            algorithm.fitAndTransform(dataset, k, cfg.getThreads());
        }

        long algStart = System.nanoTime();
        PCAResult result = algorithm.fitAndTransform(dataset, k, cfg.getThreads());
        result.setElapsedNanos(System.nanoTime() - algStart);

        if (cfg.getOutputDir() != null) {
            ResultWriter.writeAll(cfg.getOutputDir(), result);
        }
        ResultWriter.printBenchmark(result, ioNanos);
    }
}
