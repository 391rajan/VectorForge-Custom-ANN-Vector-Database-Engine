package com.vectorforge.api.dto;

/**
 * Response body for GET /stats.
 *
 * <h2>Assumptions flagged</h2>
 * <ul>
 *   <li>{@code vectorCount}: sourced from {@code VectorIndex.size()} — this is a live
 *       interface method, no assumption needed.</li>
 *   <li>{@code layerCount}: the {@code VectorIndex} interface does NOT currently expose
 *       layer count. This field is populated by casting to the concrete {@code HnswIndex}
 *       class in {@code StatsController}. If Agent A adds a {@code layerCount()} method
 *       to the interface, remove the cast. Until then, the fallback value is -1.</li>
 *   <li>{@code memoryEstimateBytes}: computed in the API layer as:
 *       {@code vectorCount × dimensions × 4 bytes (float) + graphOverhead}.
 *       graphOverhead is estimated as {@code vectorCount × M × 2 × 8 bytes} (two pointers
 *       per connection per direction). This is a lower-bound; actual JVM heap usage
 *       includes object headers, lock objects, etc.</li>
 * </ul>
 *
 * @param vectorCount          number of live (non-deleted) vectors
 * @param layerCount           HNSW graph layer count (-1 if unavailable from interface)
 * @param memoryEstimateBytes  estimated memory usage in bytes
 * @param indexDimensions      configured dimensionality
 */
public record StatsResponse(
        int vectorCount,
        int layerCount,
        long memoryEstimateBytes,
        int indexDimensions
) {}
