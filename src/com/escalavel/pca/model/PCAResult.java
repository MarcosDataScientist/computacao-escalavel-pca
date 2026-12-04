package com.escalavel.pca.model;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Formato de saída padronizado para todas as decomposições de PCA.
 */
public class PCAResult {
    private final String algorithmName;
    private final int numRows;
    private final int numCols;
    private final int numComponents;
    private final int numThreads;
    private final double[] means;
    private final double[][] covarianceMatrix;
    private final double[] eigenvalues;
    private final double[][] eigenvectors;
    private final double[] explainedVarianceRatio;
    private final double[][] transformedData;
    private long elapsedNanos;
    private final Map<String, Long> stageNanos = new LinkedHashMap<>();

    public PCAResult(
            String algorithmName,
            int numRows,
            int numCols,
            int numComponents,
            int numThreads,
            double[] means,
            double[][] covarianceMatrix,
            double[] eigenvalues,
            double[][] eigenvectors,
            double[] explainedVarianceRatio,
            double[][] transformedData) {
        this.algorithmName = algorithmName;
        this.numRows = numRows;
        this.numCols = numCols;
        this.numComponents = numComponents;
        this.numThreads = numThreads;
        this.means = means;
        this.covarianceMatrix = covarianceMatrix;
        this.eigenvalues = eigenvalues;
        this.eigenvectors = eigenvectors;
        this.explainedVarianceRatio = explainedVarianceRatio;
        this.transformedData = transformedData;
    }

    public String getAlgorithmName() {
        return algorithmName;
    }

    public int getNumRows() {
        return numRows;
    }

    public int getNumCols() {
        return numCols;
    }

    public int getNumComponents() {
        return numComponents;
    }

    public int getNumThreads() {
        return numThreads;
    }

    public double[] getMeans() {
        return means;
    }

    public double[][] getCovarianceMatrix() {
        return covarianceMatrix;
    }

    public double[] getEigenvalues() {
        return eigenvalues;
    }

    public double[][] getEigenvectors() {
        return eigenvectors;
    }

    public double[] getExplainedVarianceRatio() {
        return explainedVarianceRatio;
    }

    public double[][] getTransformedData() {
        return transformedData;
    }

    public long getElapsedNanos() {
        return elapsedNanos;
    }

    public void setElapsedNanos(long elapsedNanos) {
        this.elapsedNanos = elapsedNanos;
    }

    public double getElapsedMillis() {
        return elapsedNanos / 1_000_000.0;
    }

    public void setStageNanos(String stage, long nanos) {
        stageNanos.put(stage, nanos);
    }

    public Map<String, Long> getStageNanos() {
        return Collections.unmodifiableMap(stageNanos);
    }

    public double getStageMillis(String stage) {
        return stageNanos.getOrDefault(stage, 0L) / 1_000_000.0;
    }
}
