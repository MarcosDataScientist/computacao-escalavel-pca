package com.escalavel.pca.io;

import com.escalavel.pca.model.Dataset;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Leitor inicial de arquivos CSV numéricos (executado fora da medição de tempo do PCA).
 */
public final class CsvDatasetReader {

    private CsvDatasetReader() {
    }

    public static Dataset read(Path csvPath, int maxRows) throws IOException {
        List<double[]> rows = maxRows > 0 ? new ArrayList<>(maxRows) : new ArrayList<>();
        String[] headerNames = null;
        int expectedCols = -1;

        try (BufferedReader reader = Files.newBufferedReader(csvPath, StandardCharsets.UTF_8)) {
            String line;
            boolean firstNonEmpty = true;

            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }

                String[] tokens = line.split(",");
                if (firstNonEmpty) {
                    firstNonEmpty = false;
                    expectedCols = tokens.length;
                    if (!isNumericRow(tokens)) {
                        headerNames = new String[tokens.length];
                        for (int j = 0; j < tokens.length; j++) {
                            headerNames[j] = tokens[j].trim();
                        }
                        continue;
                    }
                }

                if (tokens.length != expectedCols) {
                    throw new IOException(
                            "Linha com quantidade inconsistente de colunas (" + tokens.length
                                    + " vs " + expectedCols + "): " + line);
                }

                double[] values = new double[expectedCols];
                for (int j = 0; j < expectedCols; j++) {
                    values[j] = Double.parseDouble(tokens[j].trim());
                }
                rows.add(values);

                if (maxRows > 0 && rows.size() >= maxRows) {
                    break;
                }
            }
        }

        if (rows.isEmpty()) {
            throw new IOException("Nenhuma linha de dados encontrada em: " + csvPath);
        }

        double[][] matrix = rows.toArray(new double[0][]);
        return new Dataset(headerNames, matrix);
    }

    private static boolean isNumericRow(String[] tokens) {
        for (String token : tokens) {
            try {
                Double.parseDouble(token.trim());
            } catch (NumberFormatException e) {
                return false;
            }
        }
        return true;
    }
}
