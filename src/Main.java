import java.util.*;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {

    private static final String MODEL_PATH =
            "models/minilm/model.onnx";

    private static final String VOCAB_PATH =
            "models/minilm/vocab.txt";

    private static final String DATASET_PATH =
            "dataset/automotive_documents.txt";

    private static final String OUTPUT_PATH =
            "output/embeddings.json";

    public static void main(String[] args)
            throws Exception {

        String modelPath = args.length > 0
                ? args[0]
                : MODEL_PATH;

        try (
            EmbeddingModel model =
                    new EmbeddingModel(
                            modelPath,
                            VOCAB_PATH
                    );

            Scanner scanner = new Scanner(System.in)
        ) {

            List<EmbeddingStore.Document> documents =
                    new ArrayList<>();

            while (true) {

                System.out.println(
                        "\n===== LOCAL EMBEDDING ENGINE ====="
                );

                System.out.println(
                        "1. Generate text embedding"
                );

                System.out.println(
                        "2. Compare two sentences"
                );

                System.out.println(
                        "3. Generate document embeddings"
                );

                System.out.println(
                        "4. Semantic search"
                );

                System.out.println(
                        "5. Benchmark embedding model"
                );

                System.out.println(
                        "6. Exit"
                );

                System.out.print("Select option: ");

                String choice = scanner.nextLine();

                switch (choice) {

                    case "1":

                        generateEmbedding(
                                model,
                                scanner
                        );

                        break;

                    case "2":

                        compareSentences(
                                model,
                                scanner
                        );

                        break;

                    case "3":

                        documents =
                                EmbeddingStore.generate(
                                        DATASET_PATH,
                                        model
                                );

                        EmbeddingStore.save(
                                documents,
                                OUTPUT_PATH
                        );

                        break;

                    case "4":

                        if (documents.isEmpty()) {

                            System.out.println(
                                    "Generating document embeddings..."
                            );

                            documents =
                                    EmbeddingStore.generate(
                                            DATASET_PATH,
                                            model
                                    );
                        }

                        semanticSearch(
                                model,
                                scanner,
                                documents
                        );

                        break;

                    case "5":

                        benchmark(model);

                        break;

                    case "6":

                        System.out.println(
                                "Application terminated"
                        );

                        return;

                    default:

                        System.out.println(
                                "Invalid option"
                        );
                }
            }
        }
    }

    private static void generateEmbedding(
            EmbeddingModel model,
            Scanner scanner
    ) throws Exception {

        System.out.print("Enter text: ");

        String text = scanner.nextLine();

        if (text.isBlank()) {

            System.out.println("Text cannot be empty");

            return;
        }

        WordPieceTokenizer.Encoding encoding =
                model.tokenize(text);

        System.out.println(
                "Tokens: " + encoding.tokens
        );

        System.out.println(
                "Input IDs: " +
                Arrays.toString(encoding.inputIds[0])
        );

        System.out.println(
                "Attention mask: " +
                Arrays.toString(
                        encoding.attentionMask[0]
                )
        );

        System.out.println(
                "Token type IDs: " +
                Arrays.toString(
                        encoding.tokenTypeIds[0]
                )
        );

        long start = System.nanoTime();

        float[] embedding = model.embed(text);

        double latency =
                (System.nanoTime() - start)
                / 1_000_000.0;

        System.out.println(
                "Embedding dimensions: " +
                embedding.length
        );

        System.out.println(
                "Embedding vector:"
        );

        System.out.println(
                Arrays.toString(embedding)
        );

        System.out.printf(
                "Vector magnitude: %.6f%n",
                VectorNormalizer.magnitude(embedding)
        );

        System.out.printf(
                "Embedding generation time: %.3f ms%n",
                latency
        );

        Files.createDirectories(Path.of("output"));

        Files.writeString(
                Path.of("output/single_embedding.json"),
                Arrays.toString(embedding)
        );

        System.out.println(
                "Vector saved to output/single_embedding.json"
        );
    }

    private static void compareSentences(
            EmbeddingModel model,
            Scanner scanner
    ) throws Exception {

        System.out.print("Enter first sentence: ");

        String first = scanner.nextLine();

        System.out.print("Enter second sentence: ");

        String second = scanner.nextLine();

        float[] vectorA = model.embed(first);

        float[] vectorB = model.embed(second);

        double similarity =
                CosineSimilarity.calculate(
                        vectorA,
                        vectorB
                );

        System.out.printf(
                "Cosine similarity: %.6f%n",
                similarity
        );
    }

    private static void semanticSearch(
            EmbeddingModel model,
            Scanner scanner,
            List<EmbeddingStore.Document> documents
    ) throws Exception {

        System.out.print("Enter search query: ");

        String query = scanner.nextLine();

        float[] queryEmbedding =
                model.embed(query);

        List<SearchResult> results =
                new ArrayList<>();

        for (EmbeddingStore.Document document
                : documents) {

            double similarity =
                    CosineSimilarity.calculate(
                            queryEmbedding,
                            document.embedding
                    );

            results.add(
                    new SearchResult(
                            document.text,
                            similarity
                    )
            );
        }

        results.sort(
                Comparator.comparingDouble(
                        (SearchResult r) -> r.score
                ).reversed()
        );

        System.out.println(
                "\nTop 3 matching documents:"
        );

        int limit = Math.min(3, results.size());

        for (int i = 0; i < limit; i++) {

            SearchResult result = results.get(i);

            System.out.printf(
                    "%d. [%.4f] %s%n",
                    i + 1,
                    result.score,
                    result.text
            );
        }
    }

    private static void benchmark(
            EmbeddingModel model
    ) throws Exception {

        String text =
                "Why is my vehicle engine overheating?";

        int warmupRuns = 5;

        int measuredRuns = 20;

        for (int i = 0; i < warmupRuns; i++) {

            model.embed(text);
        }

        double[] latencies =
                new double[measuredRuns];

        for (int i = 0; i < measuredRuns; i++) {

            long start = System.nanoTime();

            model.embed(text);

            latencies[i] =
                    (System.nanoTime() - start)
                    / 1_000_000.0;
        }

        Arrays.sort(latencies);

        double average =
                Arrays.stream(latencies)
                      .average()
                      .orElse(0.0);

        int p95Index =
                (int) Math.ceil(
                        measuredRuns * 0.95
                ) - 1;

        System.out.println(
                "\n===== BENCHMARK RESULTS ====="
        );

        System.out.println(
                "Warm-up runs: " + warmupRuns
        );

        System.out.println(
                "Measured runs: " + measuredRuns
        );

        System.out.printf(
                "Average latency: %.3f ms%n",
                average
        );

        System.out.printf(
                "Minimum latency: %.3f ms%n",
                latencies[0]
        );

        System.out.printf(
                "Maximum latency: %.3f ms%n",
                latencies[measuredRuns - 1]
        );

        System.out.printf(
                "P95 latency: %.3f ms%n",
                latencies[p95Index]
        );
    }

    private static class SearchResult {

        final String text;

        final double score;

        SearchResult(String text, double score) {

            this.text = text;
            this.score = score;
        }
    }
}