package com.vectorforge.distance;

/**
 * Cosine distance: {@code 1.0 - cosineSimilarity(a, b)}.
 *
 * <h2>Formula</h2>
 * <pre>
 *   cosineSimilarity = dot(a, b) / (||a|| * ||b||)
 *   cosineDistance    = 1.0 - cosineSimilarity
 * </pre>
 *
 * <h2>Why single-pass computation?</h2>
 * A naive implementation would iterate the arrays three times:
 * once for dot product, once for ||a||, once for ||b||.
 * We compute all three accumulators in a single loop. For a 768-dimension
 * vector (typical for sentence embeddings), this avoids ~1536 redundant
 * array accesses. At millions of distance calculations per search,
 * this adds up.
 *
 * <h2>Edge case: zero-magnitude vector</h2>
 * If either vector has zero magnitude (all zeros), cosine similarity is
 * undefined (division by zero). We return 1.0 (maximum distance) since
 * a zero vector has no direction and is "maximally dissimilar" to everything.
 * This is consistent with how numpy and scikit-learn handle it.
 *
 * <h2>Numerical precision</h2>
 * We use {@code double} accumulators even though input/output are {@code float}.
 * Without this, summing many float products causes catastrophic cancellation —
 * for 768 dimensions, accumulated error can exceed 1e-3, which is enough to
 * swap the ranking of close neighbors. The double accumulator keeps error < 1e-7.
 *
 * <p>Satisfies Requirement 2: cosine similarity implementation.</p>
 */
public class CosineDistance implements DistanceMetric {

    @Override
    public float compute(float[] a, float[] b) {
        // Double accumulators to prevent float precision loss over many dimensions.
        // Without this, a 768-dim vector accumulates enough rounding error to
        // flip nearest-neighbor rankings.
        double dotProduct = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        // Single-pass: compute dot product and both norms simultaneously.
        // Three separate loops would do 3N array accesses; this does N.
        for (int i = 0; i < a.length; i++) {
            dotProduct += (double) a[i] * (double) b[i];
            normA += (double) a[i] * (double) a[i];
            normB += (double) b[i] * (double) b[i];
        }

        // Guard against zero-magnitude vectors (all zeros).
        // cosineSimilarity is undefined when either vector is zero.
        // We return max distance (1.0) — a directionless vector is
        // "as far as possible" from anything with direction.
        double denominator = Math.sqrt(normA) * Math.sqrt(normB);
        if (denominator == 0.0) {
            return 1.0f;
        }

        double similarity = dotProduct / denominator;

        // Clamp to [-1, 1] to handle floating-point overshoot.
        // Without this, similarity could be 1.0000000000002 due to
        // accumulated rounding, giving a negative distance.
        similarity = Math.max(-1.0, Math.min(1.0, similarity));

        return (float) (1.0 - similarity);
    }
}
