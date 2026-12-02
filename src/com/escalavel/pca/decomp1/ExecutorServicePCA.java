package com.escalavel.pca.decomp1;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

/* particionamento em blocos via ExecutorService.*/

public class ExecutorServicePCA implements PCAAlgorithm {

    @Override
    public String getName() {
        return "executor_row_blocks";
    }

    @Override
    public PCAResult fitAndTransform(Dataset dataset, int numComponents, int numThreads) {
        throw new UnsupportedOperationException("Não implementado.");
    }

    /*
     * Calcula a média aritmética de cada coluna dividindo as linhas em blocos
     * contíguos equilibrados
     */
    double[] calcularMedias(Dataset dataset, ExecutorService executor, int numeroThreads) {
        if (dataset == null) {
            throw new IllegalArgumentException("Dataset não pode ser nulo.");
        }
        if (dataset.getNumRows() <= 0 || dataset.getNumCols() <= 0) {
            throw new IllegalArgumentException("Dataset deve possuir ao menos uma linha e uma coluna.");
        }
        if (executor == null) {
            throw new IllegalArgumentException("ExecutorService não pode ser nulo.");
        }
        if (numeroThreads <= 0) {
            throw new IllegalArgumentException("Número de threads deve ser positivo.");
        }

        double[][] dados = dataset.getData();
        int numLinhas = dataset.getNumRows();
        int numColunas = dataset.getNumCols();

        // Limita a quantidade de blocos ao total de linhas para evitar tarefas vazias
        int totalBlocos = Math.min(numeroThreads, numLinhas);
        int tamanhoBase = numLinhas / totalBlocos;
        int resto = numLinhas % totalBlocos;

        List<Future<double[]>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<double[]> tarefa = () -> {
                // Acumulador local da tarefa: evita contenção e condições de corrida
                double[] somasParciais = new double[numColunas];
                for (int i = inicioBloco; i < fimBloco; i++) {
                    double[] linha = dados[i];
                    for (int j = 0; j < numColunas; j++) {
                        somasParciais[j] += linha[j];
                    }
                }
                return somasParciais;
            };

            futuros.add(executor.submit(tarefa));
        }

        double[] somasTotais = new double[numColunas];
        for (Future<double[]> futuro : futuros) {
            try {
                double[] somasParciais = futuro.get();
                for (int j = 0; j < numColunas; j++) {
                    somasTotais[j] += somasParciais[j];
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Execução interrompida durante o cálculo das médias.", e);
            } catch (ExecutionException e) {
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Falha ao calcular somas parciais das médias.", e);
            }
        }

        double[] medias = new double[numColunas];
        for (int j = 0; j < numColunas; j++) {
            medias[j] = somasTotais[j] / numLinhas;
        }
        return medias;
    }

    /*
     * Centraliza os dados subtraindo a média de cada coluna em uma nova matriz sem
     * alterar o Dataset original
     */
    double[][] centralizarDados(
            Dataset dataset,
            double[] medias,
            ExecutorService executor,
            int numeroThreads) {
        if (dataset == null) {
            throw new IllegalArgumentException("Dataset não pode ser nulo.");
        }
        if (dataset.getNumRows() <= 0 || dataset.getNumCols() <= 0) {
            throw new IllegalArgumentException("Dataset deve possuir ao menos uma linha e uma coluna.");
        }
        if (medias == null) {
            throw new IllegalArgumentException("Vetor de médias não pode ser nulo.");
        }
        if (medias.length != dataset.getNumCols()) {
            throw new IllegalArgumentException("Vetor de médias deve possuir uma posição por coluna.");
        }
        if (executor == null) {
            throw new IllegalArgumentException("ExecutorService não pode ser nulo.");
        }
        if (numeroThreads <= 0) {
            throw new IllegalArgumentException("Número de threads deve ser positivo.");
        }

        double[][] dados = dataset.getData();
        int numLinhas = dataset.getNumRows();
        int numColunas = dataset.getNumCols();
        double[][] dadosCentralizados = new double[numLinhas][numColunas];

        // Limita a quantidade de blocos ao total de linhas para evitar blocos vazios
        int totalBlocos = Math.min(numeroThreads, numLinhas);
        int tamanhoBase = numLinhas / totalBlocos;
        int resto = numLinhas % totalBlocos;

        List<Future<Void>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<Void> tarefa = () -> {
                // Cada tarefa escreve exclusivamente nas linhas atribuídas ao seu bloco
                for (int i = inicioBloco; i < fimBloco; i++) {
                    double[] linhaOriginal = dados[i];
                    double[] linhaCentralizada = dadosCentralizados[i];
                    for (int j = 0; j < numColunas; j++) {
                        linhaCentralizada[j] = linhaOriginal[j] - medias[j];
                    }
                }
                return null;
            };

            futuros.add(executor.submit(tarefa));
        }

        for (Future<Void> futuro : futuros) {
            try {
                futuro.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Execução interrompida durante a centralização dos dados.", e);
            } catch (ExecutionException e) {
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Falha ao centralizar bloco de linhas.", e);
            }
        }

        return dadosCentralizados;
    }

    /*
     * Calcula a matriz de covariância amostral (denominador N - 1) em paralelo por
     * blocos de linhas
     */
    double[][] calcularCovariancia(
            double[][] dadosCentralizados,
            ExecutorService executor,
            int numeroThreads) {
        if (dadosCentralizados == null) {
            throw new IllegalArgumentException("Matriz de dados centralizados não pode ser nula.");
        }
        int numLinhas = dadosCentralizados.length;
        if (numLinhas < 2) {
            throw new IllegalArgumentException("Matriz deve possuir pelo menos duas linhas para covariância amostral.");
        }
        if (dadosCentralizados[0] == null || dadosCentralizados[0].length == 0) {
            throw new IllegalArgumentException("Matriz deve possuir ao menos uma coluna.");
        }
        int numColunas = dadosCentralizados[0].length;
        for (int i = 1; i < numLinhas; i++) {
            if (dadosCentralizados[i] == null || dadosCentralizados[i].length != numColunas) {
                throw new IllegalArgumentException(
                        "Linha " + i + " possui quantidade inconsistente de colunas; esperado " + numColunas + ".");
            }
        }
        if (executor == null) {
            throw new IllegalArgumentException("ExecutorService não pode ser nulo.");
        }
        if (numeroThreads <= 0) {
            throw new IllegalArgumentException("Número de threads deve ser positivo.");
        }

        // Limita a quantidade de blocos ao total de linhas para evitar blocos vazios
        int totalBlocos = Math.min(numeroThreads, numLinhas);
        int tamanhoBase = numLinhas / totalBlocos;
        int resto = numLinhas % totalBlocos;

        List<Future<double[][]>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<double[][]> tarefa = () -> {
                // Matriz parcial própria da tarefa: evita contenção e condições de corrida
                double[][] somaParcial = new double[numColunas][numColunas];
                for (int i = inicioBloco; i < fimBloco; i++) {
                    double[] linha = dadosCentralizados[i];
                    for (int colA = 0; colA < numColunas; colA++) {
                        double valorA = linha[colA];
                        double[] linhaParcial = somaParcial[colA];
                        // Calcula apenas o triângulo superior por simetria
                        for (int colB = colA; colB < numColunas; colB++) {
                            linhaParcial[colB] += valorA * linha[colB];
                        }
                    }
                }
                return somaParcial;
            };

            futuros.add(executor.submit(tarefa));
        }

        double[][] covariancia = new double[numColunas][numColunas];
        for (Future<double[][]> futuro : futuros) {
            try {
                double[][] somaParcial = futuro.get();
                for (int colA = 0; colA < numColunas; colA++) {
                    double[] linhaCov = covariancia[colA];
                    double[] linhaParcial = somaParcial[colA];
                    for (int colB = colA; colB < numColunas; colB++) {
                        linhaCov[colB] += linhaParcial[colB];
                    }
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Execução interrompida durante o cálculo da covariância.", e);
            } catch (ExecutionException e) {
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Falha ao calcular soma parcial da covariância.", e);
            }
        }

        double denominador = numLinhas - 1.0;
        for (int colA = 0; colA < numColunas; colA++) {
            for (int colB = colA; colB < numColunas; colB++) {
                double valor = covariancia[colA][colB] / denominador;
                covariancia[colA][colB] = valor;
                if (colB != colA) {
                    covariancia[colB][colA] = valor;
                }
            }
        }

        return covariancia;
    }

    /* Cancela tarefas submetidas que ainda não rodaram por eventual falha */
    private void cancelarTarefasPendentes(List<? extends Future<?>> futuros) {
        for (Future<?> futuro : futuros) {
            if (!futuro.isDone()) {
                futuro.cancel(true);
            }
        }
    }
}
