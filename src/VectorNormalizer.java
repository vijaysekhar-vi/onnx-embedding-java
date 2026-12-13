public class VectorNormalizer {

    public static double magnitude(float[] vector) {

        double sum = 0.0;

        for (float value : vector) {

            sum += (double) value * value;
        }

        return Math.sqrt(sum);
    }

    public static float[] normalize(float[] vector) {

        double norm = magnitude(vector);

        if (norm < 1e-12) {
            return vector.clone();
        }

        float[] normalized =
                new float[vector.length];

        for (int i = 0; i < vector.length; i++) {

            normalized[i] =
                    (float) (vector[i] / norm);
        }

        return normalized;
    }
}