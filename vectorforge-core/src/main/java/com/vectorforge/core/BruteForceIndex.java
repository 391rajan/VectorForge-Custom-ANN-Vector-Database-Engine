package com.vectorforge.core;

import com.vectorforge.distance.DistanceMetric;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

/**
 * A brute-force linear scan implementation of {@link VectorIndex}.
 *
 * <h2>Purpose</h2>
 * This is used primarily for testing and benchmarking. HNSW provides approximate
 * nearest neighbors (ANN). To measure its accuracy (recall), we need a source of
 * truth that guarantees exact nearest neighbors (KNN). This index compares the
 * query against every single vector.
 *
 * <p>It is fully thread-safe but scales poorly (O(N) search time).
 * It does not support persistence (WAL/Snapshots).</p>
 */
public class BruteForceIndex implements VectorIndex {

    private final int dimensions;
    private final DistanceMetric distanceMetric;
    private final ConcurrentHashMap<String, VectorEntry> storage = new ConcurrentHashMap<>();
    private volatile boolean closed = false;

    public BruteForceIndex(int dimensions, DistanceMetric distanceMetric) {
        this.dimensions = dimensions;
        this.distanceMetric = distanceMetric;
    }

    @Override
    public void insert(String id, float[] vector, Map<String, Object> metadata) {
        ensureOpen();
        if (id == null || id.isEmpty()) throw new IllegalArgumentException("id cannot be null/empty");
        if (vector == null) throw new IllegalArgumentException("vector cannot be null");
        if (vector.length != dimensions) {
            throw new IllegalArgumentException("Expected dimensions " + dimensions + ", got " + vector.length);
        }

        VectorEntry existing = storage.putIfAbsent(id, new VectorEntry(id, vector.clone(), metadata));
        if (existing != null) {
            throw new DuplicateIdException(id);
        }
    }

    @Override
    public List<SearchResult> search(float[] queryVector, int k, Map<String, Object> filters) {
        ensureOpen();
        if (queryVector.length != dimensions) {
            throw new IllegalArgumentException("Query dimension mismatch");
        }
        if (k <= 0) throw new IllegalArgumentException("k must be positive");

        boolean hasFilters = filters != null && !filters.isEmpty();

        // 1. Scan all vectors and compute distance, applying filters if needed
        List<SearchResult> results = storage.values().stream()
                .filter(entry -> !entry.deleted)
                .filter(entry -> !hasFilters || matchesFilters(entry.metadata, filters))
                .map(entry -> {
                    float distance = distanceMetric.compute(queryVector, entry.vector);
                    float similarity = 1.0f - distance;
                    return new SearchResult(entry.id, similarity, entry.metadata);
                })
                .collect(Collectors.toList());

        // 2. Sort by similarity descending
        Collections.sort(results);

        // 3. Return top K
        return results.subList(0, Math.min(k, results.size()));
    }

    @Override
    public void delete(String id) {
        ensureOpen();
        VectorEntry entry = storage.get(id);
        if (entry == null) {
            throw new VectorNotFoundException(id);
        }
        entry.deleted = true;
    }

    @Override
    public int size() {
        return (int) storage.values().stream().filter(e -> !e.deleted).count();
    }

    @Override
    public void close() {
        closed = true;
    }

    private boolean matchesFilters(Map<String, Object> metadata, Map<String, Object> filters) {
        if (metadata == null) return false;
        for (Map.Entry<String, Object> filter : filters.entrySet()) {
            if (!filter.getValue().equals(metadata.get(filter.getKey()))) {
                return false;
            }
        }
        return true;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Index is closed");
    }

    private static class VectorEntry {
        final String id;
        final float[] vector;
        final Map<String, Object> metadata;
        volatile boolean deleted = false;

        VectorEntry(String id, float[] vector, Map<String, Object> metadata) {
            this.id = id;
            this.vector = vector;
            this.metadata = metadata == null ? Collections.emptyMap() : Map.copyOf(metadata);
        }
    }
}
