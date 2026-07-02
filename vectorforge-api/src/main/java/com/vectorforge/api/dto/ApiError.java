package com.vectorforge.api.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import org.springframework.http.HttpStatus;

import java.time.Instant;

/**
 * Uniform error response envelope.
 *
 * <h2>Why a uniform error shape?</h2>
 * Every non-2xx response from this API uses this exact shape. This allows clients
 * to write a single error-handling interceptor (e.g., in Axios, OkHttp, or gRPC interceptors)
 * without switch-casing on different error body formats per endpoint.
 *
 * <h2>Why include {@code status} in the body?</h2>
 * The HTTP status code is available in the response line, but many HTTP clients
 * (e.g., AWS ALB, some proxies) can strip or rewrite status codes. Having the
 * code in the body ensures the original status is always recoverable.
 *
 * @param status    HTTP status code (mirrored in body)
 * @param error     machine-readable error code (SCREAMING_SNAKE_CASE) — clients switch on this
 * @param message   human-readable description
 * @param path      request path that produced this error
 * @param timestamp ISO-8601 timestamp (nullable — included for logging convenience)
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
public record ApiError(
        int status,
        String error,
        String message,
        String path,
        String timestamp
) {

    // ---- Static factory methods for common error cases ----

    public static ApiError badRequest(String message, String path) {
        return new ApiError(400, "BAD_REQUEST", message, path, Instant.now().toString());
    }

    public static ApiError notFound(String message, String path) {
        return new ApiError(404, "NOT_FOUND", message, path, Instant.now().toString());
    }

    public static ApiError conflict(String message, String path) {
        return new ApiError(409, "CONFLICT", message, path, Instant.now().toString());
    }

    public static ApiError serviceUnavailable(String message, String path) {
        return new ApiError(503, "SERVICE_UNAVAILABLE", message, path, Instant.now().toString());
    }

    public static ApiError internalError(String message, String path) {
        return new ApiError(500, "INTERNAL_SERVER_ERROR", message, path, Instant.now().toString());
    }
}
