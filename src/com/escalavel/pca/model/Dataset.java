package com.escalavel.pca.model;

/**
 * Representa uma matriz de dados numéricos carregada em memória (N amostras x D atributos).
 */
public class Dataset {
    private final String[] featureNames;
    private final double[][] data;
    private final int numRows;
    private final int numCols;

    public Dataset(String[] featureNames, double[][] data) {
        if (data == null || data.length == 0 || data[0].length == 0) {
            throw new IllegalArgumentException("Dataset não pode ser vazio.");
        }
        this.numRows = data.length;
        this.numCols = data[0].length;
        for (int i = 1; i < numRows; i++) {
            if (data[i].length != numCols) {
                throw new IllegalArgumentException(
                        "Linha " + i + " possui " + data[i].length + " colunas; esperado " + numCols);
            }
        }
        if (featureNames != null && featureNames.length != numCols) {
            throw new IllegalArgumentException(
                    "Quantidade de nomes de atributos (" + featureNames.length + ") difere de " + numCols);
        }
        this.featureNames = featureNames != null ? featureNames : defaultNames(numCols);
        this.data = data;
    }

    private static String[] defaultNames(int cols) {
        String[] names = new String[cols];
        for (int j = 0; j < cols; j++) {
            names[j] = "f" + (j + 1);
        }
        return names;
    }

    public String[] getFeatureNames() {
        return featureNames;
    }

    public double[][] getData() {
        return data;
    }

    public int getNumRows() {
        return numRows;
    }

    public int getNumCols() {
        return numCols;
    }
}
