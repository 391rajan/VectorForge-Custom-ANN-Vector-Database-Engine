package com.vectorforge.core;

import com.vectorforge.distance.CosineDistance;
import com.vectorforge.distance.DistanceMetric;

import java.nio.file.Path;

/**
 * Configuration for a vector index instance.
 *
 * <h2>Parameter guide</h2>
 * <ul>
 *   <li><b>dimensions</b>: Vector length. Fixed at creation — every inserted vector
 *       must match. Common values: 384 (MiniLM), 768 (BERT), 1536 (OpenAI Ada-002).</li>
 *   <li><b>m</b>: Max bidirectional connections per node per layer during insertion.
 *       Higher M = better recall but more memory and slower inserts. 16 is the sweet spot
 *       from the HNSW paper.</li>
 *   <li><b>mMax</b>: Max connections stored per node for layers 1+. Usually equals M.</li>
 *   <li><b>mMax0</b>: Max connections at layer 0. Paper recommends 2*M because layer 0
 *       has ALL nodes and is where the final (most expensive) search phase runs.</li>
 *   <li><b>efConstruction</b>: Beam width during index building. Higher = better graph
 *       quality but slower inserts. 200 is the paper's recommendation.</li>
 *   <li><b>efSearch</b>: Beam width during queries. Higher = better recall but slower
 *       searches. 50 is a reasonable starting point; tune up for accuracy, down for speed.</li>
 *   <li><b>overSampleFactor</b>: Over-retrieval multiplier for filtered searches. With
 *       factor=3, a k=10 search retrieves 30 candidates before filtering.</li>
 *   <li><b>storagePath</b>: Directory for WAL and snapshots. {@code null} = in-memory only.</li>
 * </ul>
 *
 * <p>Satisfies Requirement 1 (configurable HNSW parameters) and Requirement 2 (pluggable metric).</p>
 */
public record VectorIndexConfig(
        int dimensions,
        int m,
        int mMax,
        int mMax0,
        int efConstruction,
        int efSearch,
        int overSampleFactor,
        DistanceMetric distanceMetric,
        Path storagePath
) {

    /**
     * Creates a config with sensible defaults from the HNSW paper.
     *
     * @param dimensions vector length (must be positive)
     * @return config with M=16, mMax=16, mMax0=32, efConstruction=200, efSearch=50
     */
    public static VectorIndexConfig withDefaults(int dimensions) {
        return new VectorIndexConfig(
                dimensions,
                16,              // M — connections per insert
                16,              // mMax — max connections layers 1+ (= M)
                32,              // mMax0 — max connections layer 0 (= 2*M)
                200,             // efConstruction
                50,              // efSearch
                3,               // overSampleFactor
                new CosineDistance(),
                null             // in-memory only
        );
    }

    /**
     * Creates a config with persistence enabled.
     */
    public static VectorIndexConfig withStorage(int dimensions, Path storagePath) {
        return new VectorIndexConfig(
                dimensions, 16, 16, 32, 200, 50, 3,
                new CosineDistance(), storagePath
        );
    }

    /**
     * Validates configuration parameters.
     * Called from the canonical constructor via compact constructor syntax.
     */
    public VectorIndexConfig {
        if (dimensions <= 0) throw new IllegalArgumentException("dimensions must be positive, got: " + dimensions);
        if (m <= 0) throw new IllegalArgumentException("m must be positive, got: " + m);
        if (mMax <= 0) throw new IllegalArgumentException("mMax must be positive, got: " + mMax);
        if (mMax0 <= 0) throw new IllegalArgumentException("mMax0 must be positive, got: " + mMax0);
        if (efConstruction <= 0) throw new IllegalArgumentException("efConstruction must be positive, got: " + efConstruction);
        if (efSearch <= 0) throw new IllegalArgumentException("efSearch must be positive, got: " + efSearch);
        if (overSampleFactor <= 0) throw new IllegalArgumentException("overSampleFactor must be positive, got: " + overSampleFactor);
        if (distanceMetric == null) throw new IllegalArgumentException("distanceMetric must not be null");
    }
}
