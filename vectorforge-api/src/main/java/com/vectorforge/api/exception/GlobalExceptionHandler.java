package com.vectorforge.api.exception;

import com.vectorforge.api.dto.ApiError;
import com.vectorforge.api.validation.EmbeddingValidator.EmbeddingValidationException;
import com.vectorforge.core.DuplicateIdException;
import com.vectorforge.core.VectorNotFoundException;
import jakarta.servlet.http.HttpServletRequest;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

import java.util.stream.Collectors;

/**
 * Centralized exception → HTTP response mapping for all REST controllers.
 *
 * <h2>Why @RestControllerAdvice instead of per-controller try/catch?</h2>
 * Without this class, every controller method would need its own try/catch blocks
 * for each exception type. That's repetitive, easy to forget, and produces inconsistent
 * error shapes. {@code @RestControllerAdvice} is a cross-cutting concern — it intercepts
 * exceptions thrown anywhere in any @RestController and applies uniform mapping.
 *
 * <h2>How Spring selects the right handler</h2>
 * Spring's {@code ExceptionHandlerExceptionResolver} walks the exception's class hierarchy
 * and finds the most specific {@code @ExceptionHandler} that matches. So if HnswIndex
 * throws an {@code IllegalArgumentException}, Spring finds the handler for
 * {@code IllegalArgumentException} specifically.
 *
 * <h2>Exception → HTTP status mapping rationale</h2>
 * <ul>
 *   <li>{@code EmbeddingValidationException} → 400: API-boundary validation failed (NaN, dimension)</li>
 *   <li>{@code IllegalArgumentException} → 400: core engine rejected the input (dimension mismatch,
 *       null id) — these are client errors, not server bugs</li>
 *   <li>{@code VectorNotFoundException} → 404: DELETE /vectors/{id} for a missing ID</li>
 *   <li>{@code DuplicateVectorException} → 409: inserting an ID that already exists</li>
 *   <li>{@code IndexNotReadyException} → 503: WAL replay in progress</li>
 *   <li>{@code MethodArgumentNotValidException} → 400: Spring Bean Validation (@NotBlank, @Min etc.)</li>
 *   <li>{@code HttpMessageNotReadableException} → 400: malformed JSON body (unparseable)</li>
 *   <li>{@code Exception} → 500: unexpected errors — logged with stack trace, generic message to client</li>
 * </ul>
 */
@RestControllerAdvice
public class GlobalExceptionHandler {

    private static final Logger log = LoggerFactory.getLogger(GlobalExceptionHandler.class);

    // ---- 400: API-layer embedding validation (NaN, Infinity, dimension mismatch) ----

    /**
     * Handles NaN/Infinity/dimension failures from {@link EmbeddingValidator}.
     * These are caught BEFORE the core engine is called — fast fail at API boundary.
     */
    @ExceptionHandler(EmbeddingValidationException.class)
    public ResponseEntity<ApiError> handleEmbeddingValidation(
            EmbeddingValidationException ex, HttpServletRequest request) {
        log.debug("Embedding validation failed: {}", ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.BAD_REQUEST)
                .body(ApiError.badRequest(ex.getMessage(), request.getRequestURI()));
    }

    // ---- 409: Duplicate vector ID on insert (typed exception from core engine) ----

    /**
     * Handles {@link DuplicateIdException} — thrown by {@code HnswGraph.insert()} when a
     * vector with the given ID already exists in the index.
     *
     * <h2>Why this handler exists separately from IllegalArgumentException</h2>
     * {@code DuplicateIdException extends IllegalArgumentException}, so Spring's
     * ExceptionHandler resolver always selects the <em>most specific</em> matching type
     * in the exception hierarchy. This handler fires for duplicates; the generic
     * {@code IllegalArgumentException} handler below fires for everything else (null id,
     * dimension mismatch, etc.).
     *
     * <p>This replaces the old message-sniffing workaround
     * ({@code ex.getMessage().contains("already exists")}) that was fragile because
     * it depended on Agent A's exception message wording staying stable. Now we depend
     * on the type, which is a compile-time contract.</p>
     *
     * <p>Source: {@code com.vectorforge.core.DuplicateIdException}, thrown from
     * {@code com.vectorforge.hnsw.HnswGraph.insert()} line 131.</p>
     */
    @ExceptionHandler(DuplicateIdException.class)
    public ResponseEntity<ApiError> handleDuplicateId(
            DuplicateIdException ex, HttpServletRequest request) {
        log.debug("Duplicate vector id='{}': {}", ex.getDuplicateId(), ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.CONFLICT)
                .body(ApiError.conflict(ex.getMessage(), request.getRequestURI()));
    }

    // ---- 400: Core engine rejects the input (non-duplicate argument errors) ----

    /**
     * Handles {@code IllegalArgumentException} thrown by the core engine for non-duplicate
     * errors: null/empty id, dimension mismatch (safety net after EmbeddingValidator),
     * or null queryVector.
     *
     * <p>Note: {@link DuplicateIdException} (a subclass) is handled by the more specific
     * handler above and will NOT reach this handler.</p>
     */
    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<ApiError> handleIllegalArgument(
            IllegalArgumentException ex, HttpServletRequest request) {
        log.debug("IllegalArgumentException from core engine: {}", ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.BAD_REQUEST)
                .body(ApiError.badRequest(ex.getMessage(), request.getRequestURI()));
    }

    // ---- 404: Vector not found on delete ----

    @ExceptionHandler(VectorNotFoundException.class)
    public ResponseEntity<ApiError> handleVectorNotFound(
            VectorNotFoundException ex, HttpServletRequest request) {
        log.debug("Vector not found: {}", ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.NOT_FOUND)
                .body(ApiError.notFound(ex.getMessage(), request.getRequestURI()));
    }

    // ---- 503: WAL replay in progress ----

    @ExceptionHandler(IndexNotReadyException.class)
    public ResponseEntity<ApiError> handleNotReady(
            IndexNotReadyException ex, HttpServletRequest request) {
        log.info("Request rejected — index not ready (WAL replay in progress)");
        return ResponseEntity
                .status(HttpStatus.SERVICE_UNAVAILABLE)
                // Retry-After header: tell the client to wait 10 seconds
                // ASSUMPTION: 10 seconds is a reasonable retry hint for WAL replay.
                // In production this could be derived from an estimated replay progress metric.
                .header("Retry-After", "10")
                .body(ApiError.serviceUnavailable(
                        "Index is replaying WAL, not ready yet. Retry after 10 seconds.",
                        request.getRequestURI()));
    }

    // ---- 400: Spring Bean Validation failures (@NotBlank, @Min, etc.) ----

    /**
     * Handles @Valid failures on @RequestBody parameters.
     * Collects ALL field errors into a single readable message.
     *
     * <p>Example output: "id: must not be blank; embedding: must not be null"</p>
     */
    @ExceptionHandler(MethodArgumentNotValidException.class)
    public ResponseEntity<ApiError> handleBeanValidation(
            MethodArgumentNotValidException ex, HttpServletRequest request) {
        String message = ex.getBindingResult()
                .getFieldErrors()
                .stream()
                .map(fe -> fe.getField() + ": " + fe.getDefaultMessage())
                .collect(Collectors.joining("; "));
        log.debug("Bean validation failed: {}", message);
        return ResponseEntity
                .status(HttpStatus.BAD_REQUEST)
                .body(ApiError.badRequest(message, request.getRequestURI()));
    }

    // ---- 400: Malformed JSON body ----

    /**
     * Handles unparseable JSON bodies (e.g., sending a string where an array is expected).
     * Without this, Spring returns its own default error format which doesn't match ApiError.
     */
    @ExceptionHandler(HttpMessageNotReadableException.class)
    public ResponseEntity<ApiError> handleMessageNotReadable(
            HttpMessageNotReadableException ex, HttpServletRequest request) {
        log.debug("Malformed request body: {}", ex.getMessage());
        return ResponseEntity
                .status(HttpStatus.BAD_REQUEST)
                .body(ApiError.badRequest(
                        "Request body is malformed or not valid JSON. " +
                        "Ensure Content-Type is application/json.",
                        request.getRequestURI()));
    }

    // ---- 500: Unexpected errors ----

    /**
     * Catch-all for anything not handled above.
     * We log the full stack trace internally but return a generic message externally
     * — never leak implementation details (stack traces, class names) to API clients.
     */
    @ExceptionHandler(Exception.class)
    public ResponseEntity<ApiError> handleUnexpected(
            Exception ex, HttpServletRequest request) {
        log.error("Unexpected error processing request to {}", request.getRequestURI(), ex);
        return ResponseEntity
                .status(HttpStatus.INTERNAL_SERVER_ERROR)
                .body(ApiError.internalError(
                        "An unexpected error occurred. Please try again or contact support.",
                        request.getRequestURI()));
    }
}
