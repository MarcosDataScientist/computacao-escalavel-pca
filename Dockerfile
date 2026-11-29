FROM eclipse-temurin:21-jdk

# Dependências para scripts de datasets, benchmarks e geração de gráficos
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-matplotlib \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY README.md ./

RUN mkdir -p bin datasets results && \
    javac -d bin $(find src -name "*.java")

CMD ["bash"]
