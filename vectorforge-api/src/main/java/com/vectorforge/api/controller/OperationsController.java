package com.vectorforge.api.controller;

import com.vectorforge.api.config.IndexReadinessState;
import com.vectorforge.api.config.VectorIndexProperties;
import com.vectorforge.api.dto.HealthResponse;
import com.vectorforge.api.dto.StatsResponse;
import com.vectorforge.api.exception.IndexNotReadyException;
import com.vectorforge.core.VectorIndex;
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

    private final VectorIndex index;
    private final IndexReadinessState readiness;
    private final VectorIndexProperties properties;

    public OperationsController(VectorIndex index,
                                IndexReadinessState readiness,
                                VectorIndexProperties properties) {
        this.index = index;
        this.readiness = readiness;
        this.properties = properties;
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
     * <h2>VectorIndex interface coupling</h2>
     * <ul>
     *   <li>{@code VectorIndex.size()} — line 93 of VectorIndex.java — returns live vector count.
     *       If Agent A renames this to {@code count()} or {@code liveVectorCount()}, update here.</li>
     *   <li>{@code layerCount} — ASSUMPTION: not in the VectorIndex interface. We attempt a cast
     *       to HnswIndex. If cast succeeds, call getLayerCount(). Otherwise fallback to -1.
     *       ASSUMPTION: HnswIndex has a public getLayerCount() method. If it doesn't, replace
     *       with -1 and add a comment for Agent A to expose it.</li>
     * </ul>
     *
     * <h2>Memory estimate formula</h2>
     * <pre>
     *   vectorData     = vectorCount × dimensions × 4 bytes  (float32 per element)
     *   graphOverhead  = vectorCount × mMax0 × 2 × 8 bytes   (two long refs per connection at layer 0)
     *                    approximately: vectorCount × 32 × 16 = vectorCount × 512 bytes
     *   memEstimate    = vectorData + graphOverhead
     * </pre>
     * This is a lower-bound estimate. JVM object headers (~16 bytes per object),
     * ArrayList backing arrays, and ReentrantReadWriteLock objects add additional
     * overhead not captured here.
     */
    @GetMapping(value = "/stats", produces = "application/json")
    public ResponseEntity<StatsResponse> stats() {
        if (!readiness.isReady()) {
            throw new IndexNotReadyException();
        }

        // ---- vectorCount from VectorIndex.size() ----
        // File:   vectorforge-core/src/main/java/com/vectorforge/core/VectorIndex.java  line 93
        // Method: int size()
        int vectorCount = index.size();

        // ---- layerCount: not in interface, try cast to HnswIndex ----
        // ASSUMPTION: This is the ONE place in the API module that casts to HnswIndex directly.
        // All other code uses VectorIndex (the interface). This cast is isolated here so that
        // if Agent A exposes layerCount() on the interface, only this block changes.
        int layerCount = -1;
        if (index instanceof HnswIndex hnswIndex) {
            // ASSUMPTION: HnswIndex has getLayerCount(). If this method doesn't exist,
            // compilation will fail — which is better than a silent wrong value.
            // Fallback: remove this block and hardcode layerCount = -1.
            try {
                layerCount = hnswIndex.getLayerCount();
            } catch (Exception e) {
                log.warn("Could not retrieve layerCount from HnswIndex: {}", e.getMessage());
                layerCount = -1;
            }
        }

        // ---- Memory estimate ----
        int dimensions = properties.dimensions();
        int mMax0 = properties.mMax0();
        long vectorDataBytes = (long) vectorCount * dimensions * Float.BYTES;  // Float.BYTES = 4
        long graphOverheadBytes = (long) vectorCount * mMax0 * 2L * Long.BYTES; // refs in layer 0
        long memEstimate = vectorDataBytes + graphOverheadBytes;

        log.debug("GET /stats → count={}, layers={}, memEst={}MB",
                vectorCount, layerCount, memEstimate / (1024 * 1024));

        return ResponseEntity.ok(new StatsResponse(vectorCount, layerCount, memEstimate, dimensions));
    }
}
