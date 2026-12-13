public class CosineSimilarity {

    public static double calculate(
            float[] vectorA,
            float[] vectorB
    ) {

        if (vectorA.length != vectorB.length) {

            throw new IllegalArgumentException(
                    "Vector dimensions must match"
            );
        }

        double dotProduct = 0.0;

        double normA = 0.0;

        double normB = 0.0;

        for (int i = 0; i < vectorA.length; i++) {

            dotProduct +=
                    (double) vectorA[i] * vectorB[i];

            normA +=
                    (double) vectorA[i] * vectorA[i];

            normB +=
                    (double) vectorB[i] * vectorB[i];
        }

        double denominator =
                Math.sqrt(normA) * Math.sqrt(normB);

        if (denominator < 1e-12) {
            return 0.0;
        }

        return dotProduct / denominator;
    }
}