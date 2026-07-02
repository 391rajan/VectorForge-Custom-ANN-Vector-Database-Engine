package com.vectorforge.core;

import java.util.List;
import java.util.Map;

/**
 * Core interface for a vector similarity search index.
 *
 * <h2>Design rationale</h2>
 * This interface defines the contract that all index implementations must satisfy.
 * By coding to this interface (not to {@code HnswIndex} directly), consumers can:
 * <ul>
 *   <li>Swap between HNSW and brute-force implementations at runtime (e.g., for benchmarking)</li>
 *   <li>Test with a simpler implementation and deploy with the optimized one</li>
 *   <li>Add new index types (IVF, PQ, ScaNN) without changing consumer code</li>
 * </ul>
 *
 * <h2>Thread safety</h2>
 * All implementations of this interface MUST be thread-safe. Specifically:
 * <ul>
 *   <li>{@code insert} may be called concurrently from multiple threads</li>
 *   <li>{@code search} may be called concurrently from multiple threads</li>
 *   <li>{@code search} must not block on concurrent {@code insert} where possible</li>
 *   <li>{@code delete} may be called concurrently with both insert and search</li>
 * </ul>
 *
 * <p>Satisfies Requirement 4: core interface for other agents to build APIs around.</p>
 */
public interface VectorIndex extends AutoCloseable {

    /**
     * Inserts a vector with associated metadata into the index.
     *
     * <p>If a vector with the same {@code id} already exists, the behavior is implementation-defined
     * (HNSW will reject the duplicate; brute-force will overwrite).</p>
     *
     * @param id       unique identifier for this vector
     * @param vector   the embedding vector (must match configured dimensions)
     * @param metadata key-value metadata for post-search filtering
     * @throws IllegalArgumentException if vector dimensions don't match config, or id is null/empty
     */
    void insert(String id, float[] vector, Map<String, Object> metadata);

    /**
     * Finds the k nearest neighbors of the query vector, optionally filtered by metadata.
     *
     * <p>Uses the index-level default {@code overSampleFactor} for filtered queries.
     * If the filter is highly selective (few matches), use the overloaded variant
     * to increase the over-sample factor.</p>
     *
     * @param queryVector the query embedding (must match configured dimensions)
     * @param k           number of nearest neighbors to return
     * @param filters     metadata filters (null or empty = no filtering).
     *                    Each entry is a key-value equality match.
     * @return up to k results ordered by similarity (highest first). May return fewer than k
     *         if the index has fewer matching vectors.
     */
    List<SearchResult> search(float[] queryVector, int k, Map<String, Object> filters);

    /**
     * Finds the k nearest neighbors with a per-query over-sample factor.
     *
     * <p>Use this when you know the filter is very selective. For example, if only 1% of
     * vectors match the filter, set {@code overSampleFactor} to 10 or higher.</p>
     *
     * @param queryVector      the query embedding
     * @param k                number of nearest neighbors to return
     * @param filters          metadata filters
     * @param overSampleFactor how many extra candidates to retrieve before filtering (multiplied by k)
     * @return up to k filtered results
     */
    default List<SearchResult> search(float[] queryVector, int k, Map<String, Object> filters, int overSampleFactor) {
        // Default implementation ignores overSampleFactor and delegates to the simple search.
        // HnswIndex overrides this with the adaptive retry logic.
        return search(queryVector, k, filters);
    }

    /**
     * Marks a vector as deleted.
     *
     * <p>The vector is tombstoned (still occupies space, still traversed during search for
     * graph connectivity, but excluded from search results). Actual removal happens during
     * snapshot compaction.</p>
     *
     * @param id the identifier of the vector to delete
     * @throws IllegalArgumentException if id is null or not found
     */
    void delete(String id);

    /**
     * Returns the number of live (non-deleted) vectors in the index.
     */
    int size();

    /**
     * Flushes pending WAL entries, writes a snapshot, and releases resources.
     * Must be called on shutdown for data durability.
     */
    @Override
    void close();
}
