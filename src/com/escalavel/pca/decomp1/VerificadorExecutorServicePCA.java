package com.escalavel.pca.decomp1;

import com.escalavel.pca.io.CsvDatasetReader;
import com.escalavel.pca.model.Dataset;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/*verificações manuais e graduais da decomposição ExecutorServicePCA*/

public final class VerificadorExecutorServicePCA {

    private static final Path CAMINHO_DATASET_PADRAO = Paths.get("datasets", "covertype_150k.csv");
    private static final int NUMERO_THREADS_PADRAO = 3;
    private static final double TOLERANCIA_MEDIAS = 1e-9;
    private static final double TOLERANCIA_CENTRALIZACAO = 1e-9;
    private static final double TOLERANCIA_COVARIANCIA = 1e-9;
    private static final double TOLERANCIA_ESPECTRO = 1e-8;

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
            boolean passouMedias = verificarMedias(dataset, pca, executor, numeroThreads);
            System.out.println();
            boolean passouCentralizacao = verificarCentralizacao(pca, executor, numeroThreads);
            System.out.println();
            boolean passouCovariancia = verificarCovariancia(pca, executor, numeroThreads);
            System.out.println();
            boolean passouEspectro = verificarEspectro(pca, executor, numeroThreads);
            todasPassaram = passouMedias && passouCentralizacao && passouCovariancia && passouEspectro;
        } finally {
            encerrarPool(executor);
        }

        if (!todasPassaram) {
            System.exit(1);
        }
    }

    /* Executa o cálculo paralelo e sequencial das médias */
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

    /* Verifica a centralização em um dataset pequeno */
    private static boolean verificarCentralizacao(
            ExecutorServicePCA pca,
            ExecutorService executor,
            int numeroThreads) {
        double[][] dadosOriginais = {
                { 1.0, 10.0, 100.0 },
                { 2.0, 20.0, 200.0 },
                { 3.0, 30.0, 300.0 }
        };
        double[][] copiaEsperadaOriginais = {
                { 1.0, 10.0, 100.0 },
                { 2.0, 20.0, 200.0 },
                { 3.0, 30.0, 300.0 }
        };
        double[] medias = { 2.0, 20.0, 200.0 };
        double[][] esperado = {
                { -1.0, -10.0, -100.0 },
                { 0.0, 0.0, 0.0 },
                { 1.0, 10.0, 100.0 }
        };

        Dataset datasetPequeno = new Dataset(null, dadosOriginais);
        double[][] resultado = pca.centralizarDados(datasetPequeno, medias, executor, numeroThreads);

        boolean dimensoesCorretas = resultado != null && resultado.length == esperado.length;
        boolean todosFinitos = dimensoesCorretas;
        double maiorErroAbsoluto = 0.0;

        if (dimensoesCorretas) {
            for (int i = 0; i < esperado.length; i++) {
                if (resultado[i] == null || resultado[i].length != esperado[i].length) {
                    dimensoesCorretas = false;
                    todosFinitos = false;
                    break;
                }
                for (int j = 0; j < esperado[i].length; j++) {
                    double valor = resultado[i][j];
                    if (!Double.isFinite(valor)) {
                        todosFinitos = false;
                        continue;
                    }
                    double erro = Math.abs(valor - esperado[i][j]);
                    if (erro > maiorErroAbsoluto) {
                        maiorErroAbsoluto = erro;
                    }
                }
            }
        }

        // Confirma que a matriz original do Dataset não foi modificada
        boolean datasetPreservado = Arrays.deepEquals(datasetPequeno.getData(), copiaEsperadaOriginais);
        boolean passou = dimensoesCorretas
                && todosFinitos
                && datasetPreservado
                && maiorErroAbsoluto <= TOLERANCIA_CENTRALIZACAO;

        System.out.println("=== Verificação Etapa 2: Centralização dos Dados (ExecutorServicePCA) ===");
        System.out.printf(
                Locale.US,
                "Dataset de teste: %d linhas x %d colunas | Threads: %d | Tolerância: %.1e%n",
                datasetPequeno.getNumRows(),
                datasetPequeno.getNumCols(),
                numeroThreads,
                TOLERANCIA_CENTRALIZACAO);
        System.out.printf(
                Locale.US,
                "Resultado: %s | Maior erro absoluto: %.12e | Dataset original preservado: %s%n",
                passou ? "PASSOU" : "FALHOU",
                maiorErroAbsoluto,
                datasetPreservado ? "SIM" : "NÃO");
        System.out.println("--- Matriz centralizada retornada ---");
        if (resultado != null) {
            for (int i = 0; i < resultado.length; i++) {
                System.out.println("Linha " + (i + 1) + ": " + Arrays.toString(resultado[i]));
            }
        }

        return passou;
    }

    /* Verifica a covariância amostral em uma matriz centralizada pequena com resultado conhecido */
    private static boolean verificarCovariancia(
            ExecutorServicePCA pca,
            ExecutorService executor,
            int numeroThreads) {
        double[][] dadosCentralizados = {
                { -1.0, -2.0 },
                { 0.0, 0.0 },
                { 1.0, 2.0 }
        };
        double[][] esperado = {
                { 1.0, 2.0 },
                { 2.0, 4.0 }
        };

        double[][] resultado = pca.calcularCovariancia(dadosCentralizados, executor, numeroThreads);

        boolean dimensoesCorretas = resultado != null && resultado.length == esperado.length;
        boolean todosFinitos = dimensoesCorretas;
        boolean simetrica = dimensoesCorretas;
        double maiorErroAbsoluto = 0.0;

        if (dimensoesCorretas) {
            for (int i = 0; i < esperado.length; i++) {
                if (resultado[i] == null || resultado[i].length != esperado[i].length) {
                    dimensoesCorretas = false;
                    todosFinitos = false;
                    simetrica = false;
                    break;
                }
                for (int j = 0; j < esperado[i].length; j++) {
                    double valor = resultado[i][j];
                    if (!Double.isFinite(valor)) {
                        todosFinitos = false;
                        continue;
                    }
                    double erro = Math.abs(valor - esperado[i][j]);
                    if (erro > maiorErroAbsoluto) {
                        maiorErroAbsoluto = erro;
                    }
                }
            }

            if (dimensoesCorretas) {
                for (int i = 0; i < esperado.length; i++) {
                    for (int j = i + 1; j < esperado[i].length; j++) {
                        double diferencaSimetria = Math.abs(resultado[i][j] - resultado[j][i]);
                        if (!Double.isFinite(diferencaSimetria) || diferencaSimetria > TOLERANCIA_COVARIANCIA) {
                            simetrica = false;
                        }
                    }
                }
            }
        }

        boolean passou = dimensoesCorretas
                && todosFinitos
                && simetrica
                && maiorErroAbsoluto <= TOLERANCIA_COVARIANCIA;

        System.out.println("=== Verificação Etapa 3: Cálculo da Covariância (ExecutorServicePCA) ===");
        System.out.printf(
                Locale.US,
                "Matriz de entrada: %d linhas x %d colunas | Threads: %d | Tolerância: %.1e%n",
                dadosCentralizados.length,
                dadosCentralizados[0].length,
                numeroThreads,
                TOLERANCIA_COVARIANCIA);
        System.out.printf(
                Locale.US,
                "Resultado: %s | Maior erro absoluto: %.12e | Matriz simétrica: %s%n",
                passou ? "PASSOU" : "FALHOU",
                maiorErroAbsoluto,
                simetrica ? "SIM" : "NÃO");
        System.out.println("--- Matriz de covariância retornada ---");
        if (resultado != null) {
            for (int i = 0; i < resultado.length; i++) {
                System.out.println("Linha " + (i + 1) + ": " + Arrays.toString(resultado[i]));
            }
        }

        return passou;
    }

    /* Verifica a decomposição espectral em uma matriz simétrica pequena com autovalores conhecidos */
    private static boolean verificarEspectro(
            ExecutorServicePCA pca,
            ExecutorService executor,
            int numeroThreads) {
        double[][] matrizEntrada = {
                { 2.0, 1.0, 0.0, 0.0 },
                { 1.0, 2.0, 0.0, 0.0 },
                { 0.0, 0.0, 5.0, 2.0 },
                { 0.0, 0.0, 2.0, 5.0 }
        };
        double[][] copiaOriginal = new double[matrizEntrada.length][];
        for (int i = 0; i < matrizEntrada.length; i++) {
            copiaOriginal[i] = matrizEntrada[i].clone();
        }
        double[] autovaloresEsperados = { 1.0, 3.0, 3.0, 7.0 };

        ExecutorServicePCA.ResultadoEspectral resultado =
                pca.decomporEspectral(matrizEntrada, executor, numeroThreads);

        boolean entradaPreservada = Arrays.deepEquals(matrizEntrada, copiaOriginal);
        double[] autovalores = resultado != null ? resultado.getAutovalores() : null;
        double[][] autovetores = resultado != null ? resultado.getAutovetores() : null;

        int dimensao = copiaOriginal.length;
        boolean dimensoesCorretas = autovalores != null
                && autovetores != null
                && autovalores.length == dimensao
                && autovetores.length == dimensao;

        boolean todosFinitos = dimensoesCorretas;
        if (dimensoesCorretas) {
            for (int i = 0; i < dimensao; i++) {
                if (!Double.isFinite(autovalores[i])) {
                    todosFinitos = false;
                }
                if (autovetores[i] == null || autovetores[i].length != dimensao) {
                    dimensoesCorretas = false;
                    todosFinitos = false;
                    break;
                }
                for (int j = 0; j < dimensao; j++) {
                    if (!Double.isFinite(autovetores[i][j])) {
                        todosFinitos = false;
                    }
                }
            }
        }

        double maiorErroAutovalor = 0.0;
        double maiorErroNorma = 0.0;
        double maiorErroOrtogonalidade = 0.0;
        double maiorResiduo = 0.0;
        double[] autovaloresOrdenados = null;

        if (dimensoesCorretas && todosFinitos) {
            // Ordena apenas uma cópia local para comparar contra os autovalores esperados
            autovaloresOrdenados = autovalores.clone();
            Arrays.sort(autovaloresOrdenados);
            for (int k = 0; k < dimensao; k++) {
                double erroAutovalor = Math.abs(autovaloresOrdenados[k] - autovaloresEsperados[k]);
                if (erroAutovalor > maiorErroAutovalor) {
                    maiorErroAutovalor = erroAutovalor;
                }
            }

            // Cada coluna k de autovetores corresponde ao autovalor na posição k antes da ordenação
            for (int k = 0; k < dimensao; k++) {
                double normaQuadrada = 0.0;
                double residuoQuadrado = 0.0;
                double lambda = autovalores[k];

                for (int i = 0; i < dimensao; i++) {
                    double vik = autovetores[i][k];
                    normaQuadrada += vik * vik;

                    double produtoLinha = 0.0;
                    for (int j = 0; j < dimensao; j++) {
                        produtoLinha += copiaOriginal[i][j] * autovetores[j][k];
                    }
                    double diferenca = produtoLinha - lambda * vik;
                    residuoQuadrado += diferenca * diferenca;
                }

                double erroNorma = Math.abs(Math.sqrt(normaQuadrada) - 1.0);
                if (erroNorma > maiorErroNorma) {
                    maiorErroNorma = erroNorma;
                }

                double residuo = Math.sqrt(residuoQuadrado);
                if (residuo > maiorResiduo) {
                    maiorResiduo = residuo;
                }

                for (int m = k + 1; m < dimensao; m++) {
                    double produtoInterno = 0.0;
                    for (int i = 0; i < dimensao; i++) {
                        produtoInterno += autovetores[i][k] * autovetores[i][m];
                    }
                    double erroOrtogonalidade = Math.abs(produtoInterno);
                    if (erroOrtogonalidade > maiorErroOrtogonalidade) {
                        maiorErroOrtogonalidade = erroOrtogonalidade;
                    }
                }
            }
        }

        boolean passou = dimensoesCorretas
                && todosFinitos
                && entradaPreservada
                && maiorErroAutovalor <= TOLERANCIA_ESPECTRO
                && maiorErroNorma <= TOLERANCIA_ESPECTRO
                && maiorErroOrtogonalidade <= TOLERANCIA_ESPECTRO
                && maiorResiduo <= TOLERANCIA_ESPECTRO;

        System.out.println("=== Verificação Etapa 4: Decomposição Espectral (ExecutorServicePCA) ===");
        System.out.printf(
                Locale.US,
                "Matriz de entrada: %d x %d | Threads: %d | Tolerância: %.1e%n",
                dimensao,
                dimensao,
                numeroThreads,
                TOLERANCIA_ESPECTRO);
        System.out.printf(
                Locale.US,
                "Resultado: %s | Entrada preservada: %s%n",
                passou ? "PASSOU" : "FALHOU",
                entradaPreservada ? "SIM" : "NÃO");
        System.out.printf(
                Locale.US,
                "Maior erro autovalor: %.12e | Maior resíduo: %.12e | Erro norma: %.12e | Erro ortogonalidade: %.12e%n",
                maiorErroAutovalor,
                maiorResiduo,
                maiorErroNorma,
                maiorErroOrtogonalidade);
        if (autovaloresOrdenados != null) {
            System.out.println("Autovalores ordenados: " + Arrays.toString(autovaloresOrdenados));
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

    /* Encerra o pool de threads */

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
