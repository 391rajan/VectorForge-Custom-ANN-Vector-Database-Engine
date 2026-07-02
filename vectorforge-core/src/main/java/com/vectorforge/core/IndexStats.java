package com.vectorforge.core;

/**
 * Statistics snapshot from a vector index.
 *
 * <p>This is an implementation-specific class (not on the {@link VectorIndex} interface)
 * because different implementations may expose different stats. The API layer should
 * use {@code HnswIndex.getStats()} directly.</p>
 *
 * @param totalVectors      total vectors (including deleted)
 * @param liveVectors       live (non-deleted) vectors
 * @param deletedVectors    tombstoned vectors
 * @param dimensions        vector dimensionality
 * @param maxLayer          current maximum graph layer (0-indexed; -1 if empty)
 * @param layerCount        number of layers (maxLayer + 1; 0 if empty)
 * @param m                 M parameter (connections per insert)
 * @param efConstruction    efConstruction parameter
 * @param efSearch          efSearch parameter
 */
public record IndexStats(
        int totalVectors,
        int liveVectors,
        int deletedVectors,
        int dimensions,
        int maxLayer,
        int layerCount,
        int m,
        int efConstruction,
        int efSearch
) {}
