import ai.onnxruntime.*;

import java.util.HashMap;
import java.util.Map;

public class EmbeddingModel implements AutoCloseable {

    private final OrtEnvironment environment;

    private final OrtSession session;

    private final WordPieceTokenizer tokenizer;

    public EmbeddingModel(
            String modelPath,
            String vocabPath
    ) throws Exception {

        environment =
                OrtEnvironment.getEnvironment();

        System.out.println(
                "ONNX Runtime initialized successfully"
        );

        tokenizer =
                new WordPieceTokenizer(vocabPath);

        System.out.println(
                "Tokenizer loaded successfully"
        );

        long start = System.nanoTime();

        try (
            OrtSession.SessionOptions options =
                    new OrtSession.SessionOptions()
        ) {

            options.setIntraOpNumThreads(4);

            session = environment.createSession(
                    modelPath,
                    options
            );
        }

        double loadTime =
                (System.nanoTime() - start)
                / 1_000_000.0;

        System.out.println(
                "Embedding model loaded successfully"
        );

        System.out.printf(
                "Model loading time: %.3f ms%n",
                loadTime
        );

        System.out.println(
                "Model inputs: " +
                session.getInputNames()
        );

        System.out.println(
                "Model outputs: " +
                session.getOutputNames()
        );
    }

    public WordPieceTokenizer.Encoding tokenize(
            String text
    ) {

        return tokenizer.encode(text);
    }

    public float[] embed(String text)
            throws OrtException {

        WordPieceTokenizer.Encoding encoding =
                tokenizer.encode(text);

        try (
            OnnxTensor inputIds =
                    OnnxTensor.createTensor(
                            environment,
                            encoding.inputIds
                    );

            OnnxTensor attentionMask =
                    OnnxTensor.createTensor(
                            environment,
                            encoding.attentionMask
                    );

            OnnxTensor tokenTypeIds =
                    OnnxTensor.createTensor(
                            environment,
                            encoding.tokenTypeIds
                    )
        ) {

            Map<String, OnnxTensor> inputs =
                    new HashMap<>();

            inputs.put("input_ids", inputIds);

            inputs.put(
                    "attention_mask",
                    attentionMask
            );

            if (session.getInputNames()
                    .contains("token_type_ids")) {

                inputs.put(
                        "token_type_ids",
                        tokenTypeIds
                );
            }

            try (
                OrtSession.Result result =
                        session.run(inputs)
            ) {

                float[][][] tokenEmbeddings =
                        (float[][][]) result
                            .get("last_hidden_state")
                            .orElseThrow()
                            .getValue();

                float[] pooledEmbedding =
                        MeanPooling.pool(
                                tokenEmbeddings,
                                encoding.attentionMask
                        );

                return VectorNormalizer.normalize(
                        pooledEmbedding
                );
            }
        }
    }

    @Override
    public void close() throws OrtException {

        session.close();
    }
}