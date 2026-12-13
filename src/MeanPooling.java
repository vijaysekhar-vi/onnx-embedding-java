public class MeanPooling {

    public static float[] pool(
            float[][][] tokenEmbeddings,
            long[][] attentionMask
    ) {

        int tokenCount =
                tokenEmbeddings[0].length;

        int embeddingSize =
                tokenEmbeddings[0][0].length;

        float[] sentenceEmbedding =
                new float[embeddingSize];

        long validTokenCount = 0;

        for (int i = 0; i < tokenCount; i++) {

            long mask = attentionMask[0][i];

            if (mask == 0) {
                continue;
            }

            validTokenCount += mask;

            for (int j = 0; j < embeddingSize; j++) {

                sentenceEmbedding[j] +=
                        tokenEmbeddings[0][i][j] * mask;
            }
        }

        if (validTokenCount == 0) {
            return sentenceEmbedding;
        }

        for (int j = 0; j < embeddingSize; j++) {

            sentenceEmbedding[j] /=
                    validTokenCount;
        }

        return sentenceEmbedding;
    }
}