import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Normalizer;
import java.util.*;

public class WordPieceTokenizer {

    private final Map<String, Integer> vocabulary =
            new HashMap<>();

    private static final int MAX_LENGTH = 256;

    private final int clsId;
    private final int sepId;
    private final int unkId;

    public WordPieceTokenizer(String vocabPath)
            throws IOException {

        List<String> lines =
                Files.readAllLines(Path.of(vocabPath));

        for (int i = 0; i < lines.size(); i++) {
            vocabulary.put(lines.get(i), i);
        }

        clsId = vocabulary.get("[CLS]");
        sepId = vocabulary.get("[SEP]");
        unkId = vocabulary.get("[UNK]");

        System.out.println(
                "Vocabulary size: " + vocabulary.size()
        );
    }

    private String normalize(String text) {

        text = text.toLowerCase(Locale.ROOT);

        text = Normalizer.normalize(
                text,
                Normalizer.Form.NFD
        );

        text = text.replaceAll("\\p{Mn}", "");

        text = text.replaceAll("[\\p{Cc}\\p{Cf}]", " ");

        return text;
    }

    private List<String> basicTokenize(String text) {

        text = normalize(text);

        text = text.replaceAll(
                "([\\p{Punct}\\p{P}])",
                " $1 "
        );

        if (text.trim().isEmpty()) {
            return new ArrayList<>();
        }

        return Arrays.asList(
                text.trim().split("\\s+")
        );
    }

    private List<String> wordPiece(String word) {

        List<String> tokens = new ArrayList<>();

        if (word.length() > 100) {
            return List.of("[UNK]");
        }

        int start = 0;

        while (start < word.length()) {

            int end = word.length();

            String matchedToken = null;

            while (start < end) {

                String subword =
                        word.substring(start, end);

                if (start > 0) {
                    subword = "##" + subword;
                }

                if (vocabulary.containsKey(subword)) {

                    matchedToken = subword;
                    break;
                }

                end--;
            }

            if (matchedToken == null) {
                return List.of("[UNK]");
            }

            tokens.add(matchedToken);

            start = end;
        }

        return tokens;
    }

    public List<String> tokenize(String text) {

        List<String> tokens = new ArrayList<>();

        tokens.add("[CLS]");

        for (String word : basicTokenize(text)) {

            tokens.addAll(wordPiece(word));

            if (tokens.size() >= MAX_LENGTH - 1) {
                break;
            }
        }

        if (tokens.size() > MAX_LENGTH - 1) {

            tokens = new ArrayList<>(
                    tokens.subList(0, MAX_LENGTH - 1)
            );
        }

        tokens.add("[SEP]");

        return tokens;
    }

    public Encoding encode(String text) {

        List<String> tokens = tokenize(text);

        int length = tokens.size();

        long[][] inputIds = new long[1][length];

        long[][] attentionMask = new long[1][length];

        long[][] tokenTypeIds = new long[1][length];

        for (int i = 0; i < length; i++) {

            inputIds[0][i] = vocabulary.getOrDefault(
                    tokens.get(i),
                    unkId
            );

            attentionMask[0][i] = 1;

            tokenTypeIds[0][i] = 0;
        }

        return new Encoding(
                tokens,
                inputIds,
                attentionMask,
                tokenTypeIds
        );
    }

    public static class Encoding {

        public final List<String> tokens;

        public final long[][] inputIds;

        public final long[][] attentionMask;

        public final long[][] tokenTypeIds;

        public Encoding(
                List<String> tokens,
                long[][] inputIds,
                long[][] attentionMask,
                long[][] tokenTypeIds
        ) {

            this.tokens = tokens;
            this.inputIds = inputIds;
            this.attentionMask = attentionMask;
            this.tokenTypeIds = tokenTypeIds;
        }
    }
}