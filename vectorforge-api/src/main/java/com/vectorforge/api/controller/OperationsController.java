package com.vectorforge.api.controller;

import com.vectorforge.api.config.IndexReadinessState;
import com.vectorforge.api.dto.HealthResponse;
import com.vectorforge.api.dto.StatsResponse;
import com.vectorforge.api.exception.IndexNotReadyException;
import com.vectorforge.core.IndexStats;
import com.vectorforge.hnsw.HnswIndex;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * REST controller for operational endpoints: /health and /stats.
 *
 * <h2>Why separate from VectorController?</h2>
 * Health and stats are operational/infrastructure concerns.
 * Vector operations (insert, search, delete) are functional concerns.
 * Keeping them separate allows:
 * <ul>
 *   <li>Independent security rules in the future (e.g., /stats requires auth, /health does not)</li>
 *   <li>Independent rate limiting (health checks should never be rate-limited)</li>
 *   <li>Cleaner code organization</li>
 * </ul>
 */
@RestController
public class OperationsController {

    private static final Logger log = LoggerFactory.getLogger(OperationsController.class);

    private final HnswIndex hnswIndex;
    private final IndexReadinessState readiness;

    /**
     * @param hnswIndex injected as {@code HnswIndex} (not the {@code VectorIndex} interface)
     *                  because {@link HnswIndex#getStats()} is an implementation-specific method
     *                  not present on the interface. Agent A's javadoc on {@code IndexStats}
     *                  explicitly states: "API layer should use HnswIndex.getStats() directly".
     */
    public OperationsController(HnswIndex hnswIndex, IndexReadinessState readiness) {
        this.hnswIndex = hnswIndex;
        this.readiness = readiness;
    }

    // =====================================================================
    // GET /health — Liveness/readiness probe
    // =====================================================================

    /**
     * Returns the current health status of the service.
     *
     * <p>Returns 200 OK if status is UP or DEGRADED.
     * Returns 503 Service Unavailable if status is STARTING (WAL replay in progress).
     *
     * <h2>Why return 503 even from /health?</h2>
     * Kubernetes readiness probes use the HTTP status code, not the body.
     * A 503 from /health tells Kubernetes "don't route traffic to this pod yet".
     * A 200 with body {"status": "STARTING"} would be ignored by the probe and
     * traffic would flow to an unready pod. The HTTP status code is authoritative.
     */
    @GetMapping(value = "/health", produces = "application/json")
    public ResponseEntity<HealthResponse> health() {
        HealthResponse body = HealthResponse.from(readiness);
        HttpStatus status = readiness.isReady() ? HttpStatus.OK : HttpStatus.SERVICE_UNAVAILABLE;
        log.trace("GET /health → {}", body.status());
        return ResponseEntity.status(status).body(body);
    }

    // =====================================================================
    // GET /stats — Index statistics
    // =====================================================================

    /**
     * Returns operational statistics for the running index.
     *
     * <h2>HnswIndex.getStats() — the authoritative source</h2>
     * We call {@link HnswIndex#getStats()} directly (Agent A documented this as the intended
     * usage). The returned {@link IndexStats} record gives us:
     * <ul>
     *   <li>{@code liveVectors}    → {@code StatsResponse.vectorCount} (non-deleted vectors only)</li>
     *   <li>{@code layerCount}     → {@code StatsResponse.layerCount} (real value, not -1 fallback)</li>
     *   <li>{@code dimensions}     → {@code StatsResponse.indexDimensions}</li>
     *   <li>{@code totalVectors}   → used in memory estimate (includes tombstoned nodes still in graph)</li>
     * </ul>
     *
     * <h2>Memory estimate formula</h2>
     * We base the estimate on {@code totalVectors} (not just live) because tombstoned nodes
     * still occupy memory in the graph until the next compaction snapshot:
     * <pre>
     *   vectorData    = totalVectors × dimensions × 4 bytes (float32 per element)
     *   graphOverhead = totalVectors × mMax0 × 2 × 8 bytes  (link refs at layer 0)
     *   memEstimate   = vectorData + graphOverhead
     * </pre>
     */
    @GetMapping(value = "/stats", produces = "application/json")
    public ResponseEntity<StatsResponse> stats() {
        if (!readiness.isReady()) {
            throw new IndexNotReadyException();
        }

        // ---- Call HnswIndex.getStats() ----
        // File:   vectorforge-core/.../hnsw/HnswIndex.java  line 190
        // Method: public IndexStats getStats()
        // Returns: IndexStats record with totalVectors, liveVectors, deletedVectors,
        //          dimensions, maxLayer, layerCount, m, efConstruction, efSearch
        IndexStats stats = hnswIndex.getStats();

        // Memory estimate — based on total allocated nodes (tombstoned nodes still hold memory)
        int mMax0 = hnswIndex.getConfig().mMax0();
        long vectorDataBytes    = (long) stats.totalVectors() * stats.dimensions() * Float.BYTES;
        long graphOverheadBytes = (long) stats.totalVectors() * mMax0 * 2L * Long.BYTES;
        long memEstimate = vectorDataBytes + graphOverheadBytes;

        log.debug("GET /stats → live={}, deleted={}, layers={}, memEst={}MB",
                stats.liveVectors(), stats.deletedVectors(), stats.layerCount(),
                memEstimate / (1024 * 1024));

        return ResponseEntity.ok(new StatsResponse(
                stats.liveVectors(),
                stats.layerCount(),
                memEstimate,
                stats.dimensions()
        ));
    }
}
