package com.escalavel.pca.io;

import com.escalavel.pca.model.PCAResult;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Escrita final padronizada dos resultados do PCA (executada fora da medição de tempo).
 */
public final class ResultWriter {

    private ResultWriter() {
    }

    public static void writeAll(Path outputDir, PCAResult result) throws IOException {
        Files.createDirectories(outputDir);
        writeSummaryJson(outputDir.resolve("summary.json"), result);
        writeEigenvaluesCsv(outputDir.resolve("eigenvalues.csv"), result);
        if (result.getEigenvectors() != null) {
            writeMatrixCsv(outputDir.resolve("eigenvectors.csv"), result.getEigenvectors());
        }
        if (result.getTransformedData() != null) {
            writeMatrixCsv(outputDir.resolve("transformed_sample.csv"), result.getTransformedData(), 100);
        }
    }

    public static void printBenchmark(PCAResult result, long ioNanos) {
        System.out.printf(
                Locale.US,
                "BENCHMARK|decomp=%s|rows=%d|cols=%d|components=%d|threads=%d|io_ms=%.3f|algo_ms=%.4f|mean_ms=%.4f|center_ms=%.4f|cov_ms=%.4f|jacobi_ms=%.4f|topk_ms=%.4f|proj_ms=%.4f%n",
                result.getAlgorithmName(),
                result.getNumRows(),
                result.getNumCols(),
                result.getNumComponents(),
                result.getNumThreads(),
                ioNanos / 1_000_000.0,
                result.getElapsedMillis(),
                result.getStageMillis("mean"),
                result.getStageMillis("center"),
                result.getStageMillis("cov"),
                result.getStageMillis("jacobi"),
                result.getStageMillis("topk"),
                result.getStageMillis("proj"));
    }

    private static void writeSummaryJson(Path outFile, PCAResult r) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append(String.format(Locale.US, "  \"algorithm\": \"%s\",\n", escapeJson(r.getAlgorithmName())));
        sb.append(String.format(Locale.US, "  \"numRows\": %d,\n", r.getNumRows()));
        sb.append(String.format(Locale.US, "  \"numCols\": %d,\n", r.getNumCols()));
        sb.append(String.format(Locale.US, "  \"numComponents\": %d,\n", r.getNumComponents()));
        sb.append(String.format(Locale.US, "  \"numThreads\": %d,\n", r.getNumThreads()));
        sb.append(String.format(Locale.US, "  \"elapsedNanos\": %d,\n", r.getElapsedNanos()));
        sb.append(String.format(Locale.US, "  \"elapsedMillis\": %.4f,\n", r.getElapsedMillis()));
        sb.append("  \"stageMillis\": {\n");
        sb.append(String.format(Locale.US, "    \"mean\": %.4f,\n", r.getStageMillis("mean")));
        sb.append(String.format(Locale.US, "    \"center\": %.4f,\n", r.getStageMillis("center")));
        sb.append(String.format(Locale.US, "    \"cov\": %.4f,\n", r.getStageMillis("cov")));
        sb.append(String.format(Locale.US, "    \"jacobi\": %.4f,\n", r.getStageMillis("jacobi")));
        sb.append(String.format(Locale.US, "    \"topk\": %.4f,\n", r.getStageMillis("topk")));
        sb.append(String.format(Locale.US, "    \"proj\": %.4f\n", r.getStageMillis("proj")));
        sb.append("  },\n");
        sb.append("  \"eigenvalues\": ").append(formatArray(r.getEigenvalues())).append(",\n");
        sb.append("  \"explainedVarianceRatio\": ").append(formatArray(r.getExplainedVarianceRatio())).append("\n");
        sb.append("}\n");
        Files.writeString(outFile, sb.toString(), StandardCharsets.UTF_8);
    }

    private static void writeEigenvaluesCsv(Path outFile, PCAResult r) throws IOException {
        double[] evals = r.getEigenvalues();
        double[] ratios = r.getExplainedVarianceRatio();
        try (BufferedWriter writer = Files.newBufferedWriter(outFile, StandardCharsets.UTF_8)) {
            writer.write("component,eigenvalue,explained_variance_ratio\n");
            int len = evals != null ? evals.length : 0;
            for (int i = 0; i < len; i++) {
                double ratio = (ratios != null && i < ratios.length) ? ratios[i] : 0.0;
                writer.write(String.format(Locale.US, "PC%d,%.10f,%.10f\n", i + 1, evals[i], ratio));
            }
        }
    }

    private static void writeMatrixCsv(Path outFile, double[][] matrix) throws IOException {
        writeMatrixCsv(outFile, matrix, matrix.length);
    }

    private static void writeMatrixCsv(Path outFile, double[][] matrix, int maxRows) throws IOException {
        int limit = Math.min(matrix.length, maxRows);
        try (BufferedWriter writer = Files.newBufferedWriter(outFile, StandardCharsets.UTF_8)) {
            for (int i = 0; i < limit; i++) {
                double[] row = matrix[i];
                for (int j = 0; j < row.length; j++) {
                    if (j > 0) {
                        writer.write(',');
                    }
                    writer.write(String.format(Locale.US, "%.8f", row[j]));
                }
                writer.newLine();
            }
        }
    }

    private static String formatArray(double[] arr) {
        if (arr == null) {
            return "[]";
        }
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < arr.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(String.format(Locale.US, "%.8f", arr[i]));
        }
        sb.append("]");
        return sb.toString();
    }

    private static String escapeJson(String s) {
        return s == null ? "" : s.replace("\\", "\\\\").replace("\"", "\\\"");
    }
}
