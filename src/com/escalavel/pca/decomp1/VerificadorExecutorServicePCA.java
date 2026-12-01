package com.escalavel.pca.decomp1;

import com.escalavel.pca.io.CsvDatasetReader;
import com.escalavel.pca.model.Dataset;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/*verificações manuais e graduais da decomposição ExecutorServicePCA*/
 
public final class VerificadorExecutorServicePCA {

    private static final Path CAMINHO_DATASET_PADRAO = Paths.get("datasets", "covertype_150k.csv");
    private static final int NUMERO_THREADS_PADRAO = 3;
    private static final double TOLERANCIA_MEDIAS = 1e-9;

    private VerificadorExecutorServicePCA() {
    }

    public static void main(String[] args) throws Exception {
        int numeroThreads = NUMERO_THREADS_PADRAO;
        if (args.length > 0) {
            numeroThreads = Integer.parseInt(args[0]);
            if (numeroThreads <= 0) {
                throw new IllegalArgumentException("Número de threads deve ser positivo.");
            }
        }

        Dataset dataset = CsvDatasetReader.read(CAMINHO_DATASET_PADRAO, 0);
        ExecutorServicePCA pca = new ExecutorServicePCA();
        ExecutorService executor = Executors.newFixedThreadPool(numeroThreads);

        boolean todasPassaram;
        try {
            todasPassaram = verificarMedias(dataset, pca, executor, numeroThreads);
        } finally {
            encerrarPool(executor);
        }

        if (!todasPassaram) {
            System.exit(1);
        }
    }

    /* Executa o cálculo paralelo e sequencial das médias*/
    private static boolean verificarMedias(
            Dataset dataset,
            ExecutorServicePCA pca,
            ExecutorService executor,
            int numeroThreads) {
        double[] mediasParalelas = pca.calcularMedias(dataset, executor, numeroThreads);
        double[] mediasSequenciais = calcularMediasSequencial(dataset);

        int numColunas = dataset.getNumCols();
        String[] nomesAtributos = dataset.getFeatureNames();

        double maiorErroAbsoluto = 0.0;
        boolean todosFinitos = mediasParalelas.length == numColunas;

        for (int j = 0; j < numColunas; j++) {
            double paralela = mediasParalelas[j];
            double sequencial = mediasSequenciais[j];
            if (!Double.isFinite(paralela) || !Double.isFinite(sequencial)) {
                todosFinitos = false;
                continue;
            }
            double erro = Math.abs(paralela - sequencial);
            if (erro > maiorErroAbsoluto) {
                maiorErroAbsoluto = erro;
            }
        }

        boolean passou = todosFinitos && maiorErroAbsoluto <= TOLERANCIA_MEDIAS;

        System.out.println("=== Verificação Etapa 1: Cálculo das Médias (ExecutorServicePCA) ===");
        System.out.printf(
                Locale.US,
                "Dataset: %s (%d linhas x %d colunas)%n",
                CAMINHO_DATASET_PADRAO,
                dataset.getNumRows(),
                numColunas);
        System.out.printf(Locale.US, "Threads: %d | Tolerância: %.1e%n", numeroThreads, TOLERANCIA_MEDIAS);
        System.out.printf(
                Locale.US,
                "Resultado: %s | Maior erro absoluto: %.12e%n",
                passou ? "PASSOU" : "FALHOU",
                maiorErroAbsoluto);
        System.out.println("--- Médias paralelas por coluna ---");

        for (int j = 0; j < numColunas; j++) {
            System.out.printf(
                    Locale.US,
                    "[%2d] %-36s = %.10f%n",
                    j + 1,
                    nomesAtributos[j],
                    mediasParalelas[j]);
        }

        return passou;
    }

    
     /* Calcula a média */
    private static double[] calcularMediasSequencial(Dataset dataset) {
        double[][] dados = dataset.getData();
        int numLinhas = dataset.getNumRows();
        int numColunas = dataset.getNumCols();
        double[] somas = new double[numColunas];

        for (int i = 0; i < numLinhas; i++) {
            double[] linha = dados[i];
            for (int j = 0; j < numColunas; j++) {
                somas[j] += linha[j];
            }
        }

        double[] medias = new double[numColunas];
        for (int j = 0; j < numColunas; j++) {
            medias[j] = somas[j] / numLinhas;
        }
        return medias;
    }


     /* Encerra o pool de threads*/
     
    private static void encerrarPool(ExecutorService executor) {
        executor.shutdown();
        try {
            if (!executor.awaitTermination(5, TimeUnit.SECONDS)) {
                executor.shutdownNow();
            }
        } catch (InterruptedException e) {
            executor.shutdownNow();
            Thread.currentThread().interrupt();
        }
    }
}
