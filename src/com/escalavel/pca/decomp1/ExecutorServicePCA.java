package com.escalavel.pca.decomp1;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.model.Dataset;
import com.escalavel.pca.model.PCAResult;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/* particionamento em blocos via ExecutorService.*/

public class ExecutorServicePCA implements PCAAlgorithm {

    private static final double TOLERANCIA_SIMETRIA_ENTRADA = 1e-9;
    private static final double TOLERANCIA_RELATIVA_JACOBI = 1e-11;
    private static final int MAX_VARREDURAS_JACOBI = 100;

    @Override
    public String getName() {
        return "executor_row_blocks";
    }

    @Override
    public PCAResult fitAndTransform(Dataset dataset, int numComponents, int numThreads) {
        if (dataset == null) {
            throw new IllegalArgumentException("Dataset não pode ser nulo.");
        }
        int n = dataset.getNumRows();
        int d = dataset.getNumCols();
        if (n < 2) {
            throw new IllegalArgumentException("Número de amostras tem que ser pelo menos 2.");
        }
        if (numComponents < 1 || numComponents > d) {
            throw new IllegalArgumentException("Número de componentes deve estar entre 1 e " + d + ".");
        }
        if (numThreads < 1) {
            throw new IllegalArgumentException("Número de threads deve ser positivo.");
        }

        ExecutorService executor = Executors.newFixedThreadPool(numThreads);
        try {
            long t0 = System.nanoTime();
            double[] means = calcularMedias(dataset, executor, numThreads);
            long tMean = System.nanoTime() - t0;

            long t1 = System.nanoTime();
            double[][] centered = centralizarDados(dataset, means, executor, numThreads);
            long tCenter = System.nanoTime() - t1;

            long t2 = System.nanoTime();
            double[][] cov = calcularCovariancia(centered, executor, numThreads);
            long tCov = System.nanoTime() - t2;

            long t3 = System.nanoTime();
            ResultadoEspectral espectro = decomporEspectral(cov, executor, numThreads);
            long tJacobi = System.nanoTime() - t3;

            long t4 = System.nanoTime();
            ResultadoTopK topK = selecionarTopK(espectro, numComponents, executor, numThreads);
            long tTopK = System.nanoTime() - t4;

            long t5 = System.nanoTime();
            double[][] projected = projetarDados(centered, topK.eigenvectors, numComponents, executor, numThreads);
            long tProj = System.nanoTime() - t5;

            PCAResult result = new PCAResult(
                    getName(),
                    n,
                    d,
                    numComponents,
                    numThreads,
                    means,
                    cov,
                    topK.eigenvalues,
                    topK.eigenvectors,
                    topK.explainedVarianceRatio,
                    projected);
            result.setStageNanos("mean", tMean);
            result.setStageNanos("center", tCenter);
            result.setStageNanos("cov", tCov);
            result.setStageNanos("jacobi", tJacobi);
            result.setStageNanos("topk", tTopK);
            result.setStageNanos("proj", tProj);
            return result;
        } finally {
            executor.shutdown();
        }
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

    /*
     * Executa a decomposição espectral da matriz de covariância usando Jacobi
     * paralelo em rodadas de pares disjuntos, sem alterar a matriz de entrada
     */
    ResultadoEspectral decomporEspectral(
            double[][] covariancia,
            ExecutorService executor,
            int numeroThreads) {
        if (covariancia == null || covariancia.length == 0) {
            throw new IllegalArgumentException("Matriz de covariância não pode ser nula ou vazia.");
        }
        int dimensao = covariancia.length;
        double escala = 0.0;

        for (int i = 0; i < dimensao; i++) {
            if (covariancia[i] == null || covariancia[i].length != dimensao) {
                throw new IllegalArgumentException(
                        "Matriz de covariância deve ser quadrada (" + dimensao + "x" + dimensao + ").");
            }
            for (int j = 0; j < dimensao; j++) {
                double valor = covariancia[i][j];
                if (!Double.isFinite(valor)) {
                    throw new IllegalArgumentException(
                            "Matriz de covariância contém valor não finito na posição [" + i + "][" + j + "].");
                }
                double abs = Math.abs(valor);
                if (abs > escala) {
                    escala = abs;
                }
            }
        }

        double toleranciaSimetria = TOLERANCIA_SIMETRIA_ENTRADA * Math.max(1.0, escala);
        for (int i = 0; i < dimensao; i++) {
            for (int j = i + 1; j < dimensao; j++) {
                if (Math.abs(covariancia[i][j] - covariancia[j][i]) > toleranciaSimetria) {
                    throw new IllegalArgumentException(
                            "Matriz de covariância não é simétrica dentro da tolerância na posição ["
                                    + i + "][" + j + "].");
                }
            }
        }

        if (executor == null) {
            throw new IllegalArgumentException("ExecutorService não pode ser nulo.");
        }
        if (numeroThreads <= 0) {
            throw new IllegalArgumentException("Número de threads deve ser positivo.");
        }

        // Trabalha em uma cópia simetrizada para preservar a matriz recebida
        double[][] matrizAtual = new double[dimensao][dimensao];
        double[][] autovetores = new double[dimensao][dimensao];
        for (int i = 0; i < dimensao; i++) {
            autovetores[i][i] = 1.0;
            matrizAtual[i][i] = covariancia[i][i];
            for (int j = i + 1; j < dimensao; j++) {
                double mediaSimetrica = 0.5 * (covariancia[i][j] + covariancia[j][i]);
                matrizAtual[i][j] = mediaSimetrica;
                matrizAtual[j][i] = mediaSimetrica;
            }
        }

        if (dimensao == 1 || escala == 0.0) {
            return new ResultadoEspectral(extrairDiagonal(matrizAtual), autovetores);
        }

        double toleranciaConvergencia = TOLERANCIA_RELATIVA_JACOBI * escala;
        double limiarRotacao = toleranciaConvergencia * 1e-3;

        // Matrizes temporárias para evitar leituras e escritas simultâneas nas mesmas
        // posições
        double[][] matrizIntermediaria = new double[dimensao][dimensao];
        double[][] matrizProxima = new double[dimensao][dimensao];
        double[][] autovetoresProximos = new double[dimensao][dimensao];

        // Programação cíclica (round-robin) para gerar rodadas de pares disjuntos
        int tamanhoTorneio = (dimensao % 2 == 0) ? dimensao : dimensao + 1;
        int numRodadas = tamanhoTorneio - 1;
        int metade = tamanhoTorneio / 2;
        int[] ordem = new int[tamanhoTorneio];
        for (int i = 0; i < dimensao; i++) {
            ordem[i] = i;
        }
        if (dimensao % 2 != 0) {
            ordem[tamanhoTorneio - 1] = -1;
        }

        boolean convergiu = false;
        double maiorForaDiagonal = calcularMaiorForaDiagonal(matrizAtual);

        for (int varredura = 0; varredura < MAX_VARREDURAS_JACOBI; varredura++) {
            if (maiorForaDiagonal <= toleranciaConvergencia) {
                convergiu = true;
                break;
            }

            for (int rodada = 0; rodada < numRodadas; rodada++) {
                List<RotacaoJacobi> rotacoes = new ArrayList<>(metade);
                int indiceLivre = -1;
                boolean houveRotacao = false;

                // Etapa 1 da rodada: calcula parâmetros de todas as rotações antes de alterar a
                // matriz
                for (int k = 0; k < metade; k++) {
                    int idxA = ordem[k];
                    int idxB = ordem[tamanhoTorneio - 1 - k];
                    if (idxA == -1) {
                        indiceLivre = idxB;
                        continue;
                    }
                    if (idxB == -1) {
                        indiceLivre = idxA;
                        continue;
                    }

                    int p = Math.min(idxA, idxB);
                    int q = Math.max(idxA, idxB);
                    double apq = matrizAtual[p][q];

                    if (Math.abs(apq) <= limiarRotacao) {
                        rotacoes.add(new RotacaoJacobi(p, q, 1.0, 0.0));
                    } else {
                        double tau = (matrizAtual[q][q] - matrizAtual[p][p]) / (2.0 * apq);
                        double t = (tau >= 0.0)
                                ? 1.0 / (tau + Math.hypot(1.0, tau))
                                : -1.0 / (-tau + Math.hypot(1.0, tau));
                        double cosseno = 1.0 / Math.hypot(1.0, t);
                        double seno = t * cosseno;
                        rotacoes.add(new RotacaoJacobi(p, q, cosseno, seno));
                        houveRotacao = true;
                    }
                }

                if (houveRotacao) {
                    // Fase 1: B = J^T * A (escreve somente nas linhas dos pares disjuntos em
                    // matrizIntermediaria)
                    if (indiceLivre >= 0) {
                        System.arraycopy(matrizAtual[indiceLivre], 0, matrizIntermediaria[indiceLivre], 0, dimensao);
                    }
                    aplicarRotacoesNasLinhas(matrizAtual, matrizIntermediaria, rotacoes, dimensao, executor,
                            numeroThreads);

                    // Fase 2: A' = B * J (cada tarefa escreve somente em seu bloco contíguo de
                    // linhas de matrizProxima)
                    aplicarRotacoesNasColunas(
                            matrizIntermediaria,
                            matrizProxima,
                            rotacoes,
                            indiceLivre,
                            dimensao,
                            executor,
                            numeroThreads,
                            "Execução interrompida durante atualização da matriz de Jacobi.",
                            "Falha ao aplicar rotações nas colunas da matriz.");
                    double[][] tempMatriz = matrizAtual;
                    matrizAtual = matrizProxima;
                    matrizProxima = tempMatriz;

                    // Fase 3: V' = V * J (mesma partição segura de linhas sobre
                    // autovetoresProximos)
                    aplicarRotacoesNasColunas(
                            autovetores,
                            autovetoresProximos,
                            rotacoes,
                            indiceLivre,
                            dimensao,
                            executor,
                            numeroThreads,
                            "Execução interrompida durante atualização dos autovetores.",
                            "Falha ao atualizar colunas dos autovetores.");
                    double[][] tempVetores = autovetores;
                    autovetores = autovetoresProximos;
                    autovetoresProximos = tempVetores;
                }

                // Gira os índices mantendo ordem[0] fixo para gerar a próxima rodada de pares
                // disjuntos
                int ultimo = ordem[tamanhoTorneio - 1];
                for (int k = tamanhoTorneio - 1; k > 1; k--) {
                    ordem[k] = ordem[k - 1];
                }
                ordem[1] = ultimo;
            }

            // Re-simetriza após cada varredura para evitar deriva de ponto flutuante
            for (int i = 0; i < dimensao; i++) {
                for (int j = i + 1; j < dimensao; j++) {
                    double mediaSimetrica = 0.5 * (matrizAtual[i][j] + matrizAtual[j][i]);
                    matrizAtual[i][j] = mediaSimetrica;
                    matrizAtual[j][i] = mediaSimetrica;
                }
            }

            maiorForaDiagonal = calcularMaiorForaDiagonal(matrizAtual);
        }

        if (!convergiu && maiorForaDiagonal > toleranciaConvergencia) {
            throw new IllegalStateException(
                    "Método de Jacobi não convergiu após " + MAX_VARREDURAS_JACOBI
                            + " varreduras (maior valor fora da diagonal = " + maiorForaDiagonal + ").");
        }

        return new ResultadoEspectral(extrairDiagonal(matrizAtual), autovetores);
    }

    /*
     * Aplica J^T * origem gravando apenas nas linhas p e q disjuntas da matriz
     * destino
     */
    private void aplicarRotacoesNasLinhas(
            double[][] origem,
            double[][] destino,
            List<RotacaoJacobi> rotacoes,
            int dimensao,
            ExecutorService executor,
            int numeroThreads) {
        int totalPares = rotacoes.size();
        int totalBlocos = Math.min(numeroThreads, totalPares);
        int tamanhoBase = totalPares / totalBlocos;
        int resto = totalPares % totalBlocos;

        List<Future<Void>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<Void> tarefa = () -> {
                for (int idx = inicioBloco; idx < fimBloco; idx++) {
                    RotacaoJacobi rot = rotacoes.get(idx);
                    double[] linhaOrigP = origem[rot.p];
                    double[] linhaOrigQ = origem[rot.q];
                    double[] linhaDestP = destino[rot.p];
                    double[] linhaDestQ = destino[rot.q];
                    double c = rot.cosseno;
                    double s = rot.seno;

                    for (int j = 0; j < dimensao; j++) {
                        double vp = linhaOrigP[j];
                        double vq = linhaOrigQ[j];
                        linhaDestP[j] = c * vp - s * vq;
                        linhaDestQ[j] = s * vp + c * vq;
                    }
                }
                return null;
            };

            futuros.add(executor.submit(tarefa));
        }

        aguardarTarefas(
                futuros,
                "Execução interrompida durante aplicação das rotações nas linhas.",
                "Falha ao aplicar rotações nas linhas da matriz.");
    }

    /*
     * Aplica origem * J dividindo as linhas em blocos contíguos sem escritas
     * concorrentes
     */
    private void aplicarRotacoesNasColunas(
            double[][] origem,
            double[][] destino,
            List<RotacaoJacobi> rotacoes,
            int indiceLivre,
            int dimensao,
            ExecutorService executor,
            int numeroThreads,
            String mensagemInterrupcao,
            String mensagemFalha) {
        int totalBlocos = Math.min(numeroThreads, dimensao);
        int tamanhoBase = dimensao / totalBlocos;
        int resto = dimensao % totalBlocos;

        List<Future<Void>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<Void> tarefa = () -> {
                for (int i = inicioBloco; i < fimBloco; i++) {
                    double[] linhaOrigem = origem[i];
                    double[] linhaDestino = destino[i];

                    for (RotacaoJacobi rot : rotacoes) {
                        double vp = linhaOrigem[rot.p];
                        double vq = linhaOrigem[rot.q];
                        linhaDestino[rot.p] = rot.cosseno * vp - rot.seno * vq;
                        linhaDestino[rot.q] = rot.seno * vp + rot.cosseno * vq;
                    }
                    if (indiceLivre >= 0) {
                        linhaDestino[indiceLivre] = linhaOrigem[indiceLivre];
                    }
                }
                return null;
            };

            futuros.add(executor.submit(tarefa));
        }

        aguardarTarefas(futuros, mensagemInterrupcao, mensagemFalha);
    }

    /*
     * Aguarda todas as tarefas da fase, tratando interrupção e falhas de execução
     */
    private void aguardarTarefas(
            List<Future<Void>> futuros,
            String mensagemInterrupcao,
            String mensagemFalha) {
        for (Future<Void> futuro : futuros) {
            try {
                futuro.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException(mensagemInterrupcao, e);
            } catch (ExecutionException e) {
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException(mensagemFalha, e);
            }
        }
    }

    private double calcularMaiorForaDiagonal(double[][] matriz) {
        int dimensao = matriz.length;
        double maior = 0.0;
        for (int i = 0; i < dimensao; i++) {
            for (int j = i + 1; j < dimensao; j++) {
                double abs = Math.abs(matriz[i][j]);
                if (abs > maior) {
                    maior = abs;
                }
            }
        }
        return maior;
    }

    private double[] extrairDiagonal(double[][] matriz) {
        double[] diagonal = new double[matriz.length];
        for (int i = 0; i < matriz.length; i++) {
            diagonal[i] = matriz[i][i];
        }
        return diagonal;
    }

    /*
     * Resultado da decomposição espectral: autovalores não ordenados e autovetores
     * por coluna
     */
    static final class ResultadoEspectral {
        private final double[] autovalores;
        private final double[][] autovetores;

        ResultadoEspectral(double[] autovalores, double[][] autovetores) {
            this.autovalores = autovalores;
            this.autovetores = autovetores;
        }

        double[] getAutovalores() {
            return autovalores;
        }

        double[][] getAutovetores() {
            return autovetores;
        }
    }

    private static final class RotacaoJacobi {
        private final int p;
        private final int q;
        private final double cosseno;
        private final double seno;

        private RotacaoJacobi(int p, int q, double cosseno, double seno) {
            this.p = p;
            this.q = q;
            this.cosseno = cosseno;
            this.seno = seno;
        }
    }

    /*
     * Seleciona os k maiores autovalores em paralelo por blocos e monta autovetores [D][k]
     */
    ResultadoTopK selecionarTopK(
            ResultadoEspectral espectro,
            int numComponents,
            ExecutorService executor,
            int numeroThreads) {
        double[] autovalores = espectro.getAutovalores();
        double[][] matrizAutovetores = espectro.getAutovetores();
        int dimensao = autovalores.length;

        int totalBlocos = Math.min(numeroThreads, dimensao);
        int tamanhoBase = dimensao / totalBlocos;
        int resto = dimensao % totalBlocos;

        List<Future<int[]>> futuros = new ArrayList<>(totalBlocos);
        int inicioAtual = 0;

        for (int b = 0; b < totalBlocos; b++) {
            int tamanhoBloco = tamanhoBase + (b < resto ? 1 : 0);
            final int inicioBloco = inicioAtual;
            final int fimBloco = inicioBloco + tamanhoBloco;
            inicioAtual = fimBloco;

            Callable<int[]> tarefa = () -> {
                int[] indices = new int[tamanhoBloco];
                for (int t = 0; t < tamanhoBloco; t++) {
                    int candidato = inicioBloco + t;
                    int pos = t;
                    while (pos > 0 && veioAntesTopK(autovalores, candidato, indices[pos - 1])) {
                        indices[pos] = indices[pos - 1];
                        pos--;
                    }
                    indices[pos] = candidato;
                }
                return Arrays.copyOf(indices, Math.min(numComponents, tamanhoBloco));
            };

            futuros.add(executor.submit(tarefa));
        }

        int[] topIndices = new int[0];
        for (Future<int[]> futuro : futuros) {
            try {
                int[] parcial = futuro.get();
                topIndices = juntarTopK(autovalores, topIndices, parcial, numComponents);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Execução interrompida durante seleção top-k.", e);
            } catch (ExecutionException e) {
                cancelarTarefasPendentes(futuros);
                throw new RuntimeException("Falha ao selecionar top-k autovalores.", e);
            }
        }

        double totalVariancia = 0.0;
        for (double val : autovalores) {
            totalVariancia += val;
        }

        double[] eigenvalues = new double[numComponents];
        double[] explainedVarianceRatio = new double[numComponents];
        double[][] eigenvectors = new double[numComponents][dimensao];

        for (int c = 0; c < numComponents; c++) {
            int idx = topIndices[c];
            eigenvalues[c] = autovalores[idx];
            explainedVarianceRatio[c] = (totalVariancia > 0.0) ? eigenvalues[c] / totalVariancia : 0.0;
            for (int j = 0; j < dimensao; j++) {
                eigenvectors[c][j] = matrizAutovetores[j][idx];
            }
            fixarSinalLinha(eigenvectors[c]);
        }

        return new ResultadoTopK(eigenvalues, eigenvectors, explainedVarianceRatio);
    }

    private static boolean veioAntesTopK(double[] valores, int idxA, int idxB) {
        if (valores[idxA] != valores[idxB]) {
            return valores[idxA] > valores[idxB];
        }
        return idxA < idxB;
    }

    private static int[] juntarTopK(double[] valores, int[] a, int[] b, int k) {
        int limite = Math.min(k, a.length + b.length);
        int[] resultado = new int[limite];
        int ia = 0;
        int ib = 0;
        for (int p = 0; p < limite; p++) {
            if (ib >= b.length || (ia < a.length && veioAntesTopK(valores, a[ia], b[ib]))) {
                resultado[p] = a[ia++];
            } else {
                resultado[p] = b[ib++];
            }
        }
        return resultado;
    }

    private static void fixarSinalLinha(double[] vetor) {
        int maior = 0;
        for (int j = 1; j < vetor.length; j++) {
            if (Math.abs(vetor[j]) > Math.abs(vetor[maior])) {
                maior = j;
            }
        }
        if (vetor[maior] < 0.0) {
            for (int j = 0; j < vetor.length; j++) {
                vetor[j] = -vetor[j];
            }
        }
    }

    /*
     * Projeta os dados centralizados Z = X_c * W_k em blocos disjuntos de linhas
     */
    double[][] projetarDados(
            double[][] dadosCentralizados,
            double[][] eigenvectors,
            int numComponents,
            ExecutorService executor,
            int numeroThreads) {
        int numLinhas = dadosCentralizados.length;
        int numColunas = dadosCentralizados[0].length;

        double[][] projetados = new double[numLinhas][numComponents];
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
                for (int i = inicioBloco; i < fimBloco; i++) {
                    double[] linha = dadosCentralizados[i];
                    double[] destino = projetados[i];
                    for (int c = 0; c < numComponents; c++) {
                        double[] comp = eigenvectors[c];
                        double acc = 0.0;
                        for (int j = 0; j < numColunas; j++) {
                            acc += linha[j] * comp[j];
                        }
                        destino[c] = acc;
                    }
                }
                return null;
            };

            futuros.add(executor.submit(tarefa));
        }

        aguardarTarefas(
                futuros,
                "Execução interrompida durante projeção dos dados.",
                "Falha ao projetar os dados nos componentes principais.");
        return projetados;
    }

    private static final class ResultadoTopK {
        private final double[] eigenvalues;
        private final double[][] eigenvectors;
        private final double[] explainedVarianceRatio;

        private ResultadoTopK(double[] eigenvalues, double[][] eigenvectors, double[] explainedVarianceRatio) {
            this.eigenvalues = eigenvalues;
            this.eigenvectors = eigenvectors;
            this.explainedVarianceRatio = explainedVarianceRatio;
        }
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
