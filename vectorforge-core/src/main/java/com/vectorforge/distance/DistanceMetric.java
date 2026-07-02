package com.vectorforge.distance;

/**
 * Pluggable distance metric interface.
 * 
 * <h2>Why "distance" and not "similarity"?</h2>
 * The HNSW algorithm internally uses min-heaps to find nearest neighbors.
 * Min-heaps need "lower = better" semantics. Cosine <em>similarity</em> is
 * "higher = better" (1.0 = identical), which would require a max-heap and
 * inverted comparisons everywhere. By converting to <em>distance</em>
 * (1.0 - similarity), we keep all heap logic uniform: always extract-min,
 * always "lower = closer."
 * 
 * <h2>Contract</h2>
 * <ul>
 *   <li>Return value is a non-negative float where 0.0 = identical vectors</li>
 *   <li>Must be symmetric: compute(a, b) == compute(b, a)</li>
 *   <li>Both input arrays must have the same length (caller enforces this)</li>
 * </ul>
 * 
 * <h2>Extensibility</h2>
 * To add a new metric (e.g., Euclidean), implement this interface and pass it
 * to {@code VectorIndexConfig}. The HNSW graph never references a concrete
 * metric class — it only calls {@code compute()}.
 * 
 * <p>Satisfies Requirement 2: pluggable distance metric interface.</p>
 */
@FunctionalInterface
public interface DistanceMetric {

    /**
     * Computes the distance between two vectors.
     *
     * @param a first vector
     * @param b second vector (must be same length as a)
     * @return distance value where lower = more similar, 0.0 = identical
     */
    float compute(float[] a, float[] b);
}
