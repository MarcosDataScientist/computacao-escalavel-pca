package com.escalavel.pca.cli;

import com.escalavel.pca.core.PCAAlgorithm;
import com.escalavel.pca.decomp1.ExecutorServicePCA;
import com.escalavel.pca.decomp2.ForkJoinPCA;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Configuração e leitura dos parâmetros de linha de comando para execução do benchmark.
 */
public final class RunConfig {
    private final String decomp;
    private final Path inputPath;
    private final int limit;
    private final int components;
    private final int threads;
    private final int threshold;
    private final int warmup;
    private final Path outputDir;

    private RunConfig(
            String decomp,
            Path inputPath,
            int limit,
            int components,
            int threads,
            int threshold,
            int warmup,
            Path outputDir) {
        this.decomp = decomp;
        this.inputPath = inputPath;
        this.limit = limit;
        this.components = components;
        this.threads = threads;
        this.threshold = threshold;
        this.warmup = warmup;
        this.outputDir = outputDir;
    }

    public static RunConfig parseOrExit(String[] args) {
        Map<String, String> params = parseFlags(args);
        if (params.containsKey("help") || !params.containsKey("decomp") || !params.containsKey("input")) {
            printUsage();
            if (!params.containsKey("help")) {
                System.exit(1);
            }
            return null;
        }

        String defaultThreads = String.valueOf(Runtime.getRuntime().availableProcessors());
        String outputDirStr = params.get("output");
        Path outputDir = (outputDirStr != null && !outputDirStr.isBlank()) ? Paths.get(outputDirStr) : null;

        return new RunConfig(
                params.get("decomp").toLowerCase(Locale.ROOT),
                Paths.get(params.get("input")),
                Integer.parseInt(params.getOrDefault("limit", "0")),
                Integer.parseInt(params.getOrDefault("components", "5")),
                Integer.parseInt(params.getOrDefault("threads", defaultThreads)),
                Integer.parseInt(params.getOrDefault("threshold", "5000")),
                Integer.parseInt(params.getOrDefault("warmup", "0")),
                outputDir);
    }

    public PCAAlgorithm createAlgorithm() {
        switch (decomp) {
            case "executor":
                return new ExecutorServicePCA();
            case "forkjoin":
                return new ForkJoinPCA(threshold);
            default:
                throw new IllegalArgumentException(
                        "Decomposição inválida: " + decomp + ". Use 'executor' ou 'forkjoin'.");
        }
    }

    public Path getInputPath() {
        return inputPath;
    }

    public int getLimit() {
        return limit;
    }

    public int getComponents() {
        return components;
    }

    public int getThreads() {
        return threads;
    }

    public int getWarmup() {
        return warmup;
    }

    public Path getOutputDir() {
        return outputDir;
    }

    private static Map<String, String> parseFlags(String[] args) {
        Map<String, String> map = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            String arg = args[i];
            if ("--help".equals(arg) || "-h".equals(arg)) {
                map.put("help", "true");
            } else if (arg.startsWith("--")) {
                String key = arg.substring(2);
                if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    map.put(key, args[++i]);
                } else {
                    map.put(key, "true");
                }
            }
        }
        return map;
    }

    private static void printUsage() {
        System.out.println("Uso:");
        System.out.println("  java -cp bin com.escalavel.pca.Main \\");
        System.out.println("    --decomp <executor|forkjoin> --input <dataset.csv> \\");
        System.out.println("    [--limit <N>] [--components <k>] [--threads <T>] \\");
        System.out.println("    [--threshold <limiar>] [--warmup <runs>] [--output <dir>]");
    }
}
