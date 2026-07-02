package com.vectorforge.api.exception;

/**
 * Thrown by controllers when a request arrives during WAL replay (index not ready).
 *
 * <p>Mapped to HTTP 503 Service Unavailable with a Retry-After header
 * by {@link GlobalExceptionHandler}.</p>
 */
public class IndexNotReadyException extends RuntimeException {
    public IndexNotReadyException() {
        super("VectorIndex is not ready — WAL replay is in progress");
    }
}
