package com.vectorforge.hnsw;

import com.vectorforge.core.IndexStats;
import com.vectorforge.core.SearchResult;
import com.vectorforge.core.VectorIndex;
import com.vectorforge.core.VectorIndexConfig;
import com.vectorforge.core.VectorNotFoundException;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;
import java.util.stream.Collectors;

/**
 * HNSW-based implementation of {@link VectorIndex}.
 *
 * <h2>Responsibilities</h2>
 * This class bridges the public {@link VectorIndex} API with the internal
 * {@link HnswGraph} data structure. It handles:
 * <ul>
 *   <li>Input validation (dimension checks, null checks)</li>
 *   <li>Converting between distance (internal) and similarity (external)</li>
 *   <li>Metadata filtering with adaptive over-retrieval</li>
 *   <li>Delegating to {@link HnswGraph} for the actual graph operations</li>
 * </ul>
 *
 * <h2>Why a separate class from HnswGraph?</h2>
 * Separation of concerns: HnswGraph handles only the HNSW algorithm and data structure.
 * HnswIndex handles user-facing concerns (validation, filtering, persistence).
 * This keeps HnswGraph testable in isolation and makes it easier to add persistence
 * (Phase 6) without touching the algorithm.
 *
 * <p>Satisfies Requirements 1 (HNSW index) and 4 (core interface implementation).</p>
 */
public class HnswIndex implements VectorIndex {

    private static final Logger log = LoggerFactory.getLogger(HnswIndex.class);

    /** Maximum number of over-retrieval retry attempts for filtered search. */
    private static final int MAX_FILTER_RETRIES = 2;

    private final VectorIndexConfig config;
    private final HnswGraph graph;
    private final com.vectorforge.storage.StorageManager storageManager;
    private volatile boolean closed = false;

    public HnswIndex(VectorIndexConfig config) {
        this.config = config;
        
        if (config.storagePath() != null) {
            try {
                this.storageManager = new com.vectorforge.storage.StorageManager(
                        config, com.vectorforge.storage.StorageManager.DEFAULT_SNAPSHOT_INTERVAL);
                this.graph = this.storageManager.recover();
            } catch (java.io.IOException e) {
                throw new RuntimeException("Failed to initialize storage layer", e);
            }
        } else {
            this.storageManager = null;
            this.graph = new HnswGraph(
                    config.m(),
                    config.mMax(),
                    config.mMax0(),
                    config.efConstruction(),
                    config.distanceMetric()
            );
        }
        
        log.info("HnswIndex created: dimensions={}, M={}, efConstruction={}, efSearch={}, storage={}",
                config.dimensions(), config.m(), config.efConstruction(), config.efSearch(),
                (storageManager != null ? "enabled" : "disabled"));
    }

    // ---- Package-private constructor for recovery (snapshot loading) ----
    HnswIndex(VectorIndexConfig config, HnswGraph graph) {
        this.config = config;
        this.graph = graph;
        this.storageManager = null;
    }

    @Override
    public void insert(String id, float[] vector, Map<String, Object> metadata) {
        ensureOpen();
        validateInsert(id, vector);

        // Phase 6: Write to WAL before mutating the in-memory graph
        if (storageManager != null) {
            try {
                storageManager.logInsert(id, vector, metadata);
            } catch (java.io.IOException e) {
                throw new RuntimeException("Failed to write insert to WAL", e);
            }
        }

        // Assign a random layer using the HNSW exponential distribution
        int level = graph.randomLevel();

        HnswNode node = new HnswNode(id, vector, metadata, level);
        graph.insert(node);
    }

    @Override
    public List<SearchResult> search(float[] queryVector, int k, Map<String, Object> filters) {
        return search(queryVector, k, filters, config.overSampleFactor());
    }

    /**
     * Search with per-query over-sample factor and adaptive retry.
     *
     * <h3>Adaptive over-retrieval algorithm</h3>
     * <pre>
     *   factor = overSampleFactor (e.g., 3)
     *   for attempt in 0..MAX_FILTER_RETRIES:
     *       retrieve k * factor candidates from HNSW
     *       filter candidates by metadata
     *       if enough results: return top-k
     *       else: factor *= 2 (double the retrieval)
     *   return whatever we have (may be < k)
     * </pre>
     *
     * <h3>Why return fewer than k instead of throwing?</h3>
     * The caller asked "give me k nearest vectors matching this filter." If only 3
     * matching vectors exist in the entire index, returning 3 is the correct answer.
     * Throwing an exception would be wrong — the operation succeeded, there just
     * aren't enough matching vectors.
     */
    @Override
    public List<SearchResult> search(float[] queryVector, int k, Map<String, Object> filters, int overSampleFactor) {
        ensureOpen();
        validateSearch(queryVector, k);

        boolean hasFilters = filters != null && !filters.isEmpty();

        if (!hasFilters) {
            // No filter: simple search, no over-retrieval needed
            List<Map.Entry<String, Float>> rawResults = graph.search(
                    queryVector, k, config.efSearch()
            );
            return convertResults(rawResults);
        }

        // Filtered search with adaptive retry
        int factor = overSampleFactor;
        List<SearchResult> filteredResults = Collections.emptyList();

        for (int attempt = 0; attempt <= MAX_FILTER_RETRIES; attempt++) {
            int retrieveCount = k * factor;
            int ef = Math.max(config.efSearch(), retrieveCount);

            List<Map.Entry<String, Float>> rawResults = graph.search(queryVector, retrieveCount, ef);
            List<SearchResult> allResults = convertResults(rawResults);

            // Apply metadata filters
            filteredResults = allResults.stream()
                    .filter(result -> matchesFilters(result.metadata(), filters))
                    .limit(k)
                    .collect(Collectors.toList());

            if (filteredResults.size() >= k) {
                return filteredResults; // Got enough results
            }

            // Not enough results — double the factor and retry
            factor *= 2;
            log.debug("Filtered search retry: attempt={}, factor={}, found={}, needed={}",
                    attempt + 1, factor, filteredResults.size(), k);
        }

        // After all retries, return whatever we have (may be < k)
        return filteredResults;
    }

    @Override
    public void delete(String id) {
        ensureOpen();
        if (id == null || id.isEmpty()) {
            throw new IllegalArgumentException("id must not be null or empty");
        }

        HnswNode node = graph.getNode(id);
        if (node == null) {
            throw new VectorNotFoundException(id);
        }

        // Phase 6: Write to WAL before mutating the in-memory graph
        if (storageManager != null) {
            try {
                storageManager.logDelete(id);
            } catch (java.io.IOException e) {
                throw new RuntimeException("Failed to write delete to WAL", e);
            }
        }

        // Tombstone: mark as deleted, don't remove from graph.
        // The node's edges are still traversable (other nodes may depend on them
        // for connectivity), but it won't appear in search results.
        node.markDeleted();
        log.debug("Deleted node: {}", id);
    }

    @Override
    public int size() {
        return graph.size();
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        log.info("HnswIndex closed. Final size: {}", size());
        
        if (storageManager != null) {
            try {
                storageManager.close();
            } catch (java.io.IOException e) {
                log.error("Error closing StorageManager", e);
            }
        }
    }

    // ======== Stats (for API layer's /stats endpoint) ========

    /**
     * Returns a snapshot of index statistics.
     *
     * <p>This method is on {@code HnswIndex} (not on {@link VectorIndex}) because
     * stats are implementation-specific. Agent B's stats endpoint should use
     * {@code HnswIndex} directly, not the generic interface.</p>
     */
    public IndexStats getStats() {
        int total = graph.getNodes().size();
        int live = graph.size();
        int maxLayer = graph.getMaxLevel();
        return new IndexStats(
                total,
                live,
                total - live,
                config.dimensions(),
                maxLayer,
                maxLayer + 1,  // layerCount: layers 0..maxLayer inclusive
                config.m(),
                config.efConstruction(),
                config.efSearch()
        );
    }

    // ======== Internal helpers ========

    /**
     * Converts internal distance results to public SearchResult records.
     * Distance (lower = better) → Similarity (higher = better): score = 1.0 - distance
     */
    private List<SearchResult> convertResults(List<Map.Entry<String, Float>> rawResults) {
        List<SearchResult> results = new ArrayList<>();
        for (Map.Entry<String, Float> entry : rawResults) {
            HnswNode node = graph.getNode(entry.getKey());
            if (node != null && !node.isDeleted()) {
                float similarity = 1.0f - entry.getValue(); // distance → similarity
                results.add(new SearchResult(node.getId(), similarity, node.getMetadata()));
            }
        }
        return results;
    }

    /**
     * Checks if a result's metadata matches all filter criteria.
     * Each filter entry is an equality check: metadata[key] == filterValue.
     */
    private boolean matchesFilters(Map<String, Object> metadata, Map<String, Object> filters) {
        for (Map.Entry<String, Object> filter : filters.entrySet()) {
            Object metaValue = metadata.get(filter.getKey());
            if (metaValue == null || !metaValue.equals(filter.getValue())) {
                return false;
            }
        }
        return true;
    }

    private void validateInsert(String id, float[] vector) {
        if (id == null || id.isEmpty()) {
            throw new IllegalArgumentException("id must not be null or empty");
        }
        if (vector == null) {
            throw new IllegalArgumentException("vector must not be null");
        }
        if (vector.length != config.dimensions()) {
            throw new IllegalArgumentException(
                    "Vector dimension mismatch: expected " + config.dimensions() +
                    " but got " + vector.length
            );
        }
    }

    private void validateSearch(float[] queryVector, int k) {
        if (queryVector == null) {
            throw new IllegalArgumentException("queryVector must not be null");
        }
        if (queryVector.length != config.dimensions()) {
            throw new IllegalArgumentException(
                    "Query vector dimension mismatch: expected " + config.dimensions() +
                    " but got " + queryVector.length
            );
        }
        if (k <= 0) {
            throw new IllegalArgumentException("k must be positive, got: " + k);
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("Index is closed");
        }
    }

    // ======== Accessors for StorageManager and testing ========

    public HnswGraph getGraph() { return graph; }
    public VectorIndexConfig getConfig() { return config; }
}
