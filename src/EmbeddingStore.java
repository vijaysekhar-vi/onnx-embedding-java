import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class EmbeddingStore {

    public static class Document {

        public final int id;

        public final String text;

        public final float[] embedding;

        public Document(
                int id,
                String text,
                float[] embedding
        ) {

            this.id = id;
            this.text = text;
            this.embedding = embedding;
        }
    }

    public static List<Document> generate(
            String datasetPath,
            EmbeddingModel model
    ) throws Exception {

        List<String> lines =
                Files.readAllLines(
                        Path.of(datasetPath)
                );

        List<Document> documents =
                new ArrayList<>();

        int id = 1;

        for (String line : lines) {

            if (line.isBlank()) {
                continue;
            }

            float[] embedding = model.embed(line);

            documents.add(
                    new Document(
                            id,
                            line,
                            embedding
                    )
            );

            System.out.println(
                    "Generated embedding for document " + id
            );

            id++;
        }

        return documents;
    }

    private static String escapeJson(String text) {

        return text
                .replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t");
    }

    public static void save(
            List<Document> documents,
            String outputPath
    ) throws Exception {

        StringBuilder json = new StringBuilder();

        json.append("{\n");

        json.append(
                "  \"model\": \"all-MiniLM-L6-v2\",\n"
        );

        json.append(
                "  \"dimensions\": 384,\n"
        );

        json.append(
                "  \"normalized\": true,\n"
        );

        json.append(
                "  \"pooling\": \"mean\",\n"
        );

        json.append(
                "  \"documents\": [\n"
        );

        for (int i = 0; i < documents.size(); i++) {

            Document document = documents.get(i);

            json.append("    {\n");

            json.append(
                    "      \"id\": " +
                    document.id + ",\n"
            );

            json.append(
                    "      \"text\": \"" +
                    escapeJson(document.text) +
                    "\",\n"
            );

            json.append(
                    "      \"embedding\": " +
                    Arrays.toString(document.embedding) +
                    "\n"
            );

            json.append("    }");

            if (i < documents.size() - 1) {
                json.append(",");
            }

            json.append("\n");
        }

        json.append("  ]\n");
        json.append("}\n");

        Path path = Path.of(outputPath);

        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }

        Files.writeString(path, json.toString());

        System.out.println(
                "Embeddings saved to: " + outputPath
        );
    }
}