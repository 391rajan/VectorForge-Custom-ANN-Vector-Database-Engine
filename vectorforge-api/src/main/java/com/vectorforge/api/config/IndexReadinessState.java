package com.vectorforge.api.config;

import org.springframework.stereotype.Component;

import java.time.Instant;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Tracks whether the VectorIndex is ready to serve requests.
 *
 * <h2>Why this exists</h2>
 * The HNSW index may replay its Write-Ahead Log (WAL) on startup before it
 * can safely serve inserts or searches. During this replay window:
 * <ul>
 *   <li>Calling insert() would try to add vectors to a partially-reconstructed graph — corruption risk</li>
 *   <li>Calling search() might return incorrect results (graph is incomplete)</li>
 * </ul>
 * We track readiness here (not in the VectorIndex itself) because readiness is an
 * infrastructure concern, not a core index concern. The core interface doesn't need to
 * know about HTTP 503 or WAL replay from the API's perspective.
 *
 * <h2>Why AtomicReference and not a boolean flag?</h2>
 * {@code AtomicReference<Status>} allows us to add more states in the future
 * (e.g., SHUTTING_DOWN, DEGRADED) without breaking the type contract.
 * A simple boolean can only represent two states.
 *
 * <h2>Thread safety</h2>
 * {@code AtomicReference} provides volatile-like visibility guarantees.
 * When the WAL replay thread calls {@code markReady()}, the HTTP request
 * threads will immediately see the READY state without additional synchronization.
 */
@Component
public class IndexReadinessState {

    public enum Status { STARTING, UP, DEGRADED }

    private final AtomicReference<Status> status = new AtomicReference<>(Status.STARTING);
    private final Instant startTime = Instant.now();

    /**
     * Called by {@link VectorForgeConfig} once the VectorIndex is fully initialized.
     */
    public void markReady() {
        status.set(Status.UP);
    }

    /**
     * Called by controllers to check if the index is ready before forwarding requests.
     */
    public boolean isReady() {
        return status.get() == Status.UP;
    }

    public Status getStatus() {
        return status.get();
    }

    /**
     * Returns seconds since application startup.
     * Used by the /health endpoint for the uptimeSeconds field.
     */
    public long uptimeSeconds() {
        return java.time.Duration.between(startTime, Instant.now()).getSeconds();
    }
}
