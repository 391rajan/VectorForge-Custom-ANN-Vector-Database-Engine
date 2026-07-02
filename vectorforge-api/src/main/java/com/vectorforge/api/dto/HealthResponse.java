package com.vectorforge.api.dto;

import com.vectorforge.api.config.IndexReadinessState;

/**
 * Response body for GET /health.
 *
 * @param status        current operational status (UP / STARTING / DEGRADED)
 * @param version       application version string
 * @param uptimeSeconds seconds since the application started
 */
public record HealthResponse(
        String status,
        String version,
        long uptimeSeconds
) {
    public static final String APP_VERSION = "0.1.0";

    public static HealthResponse from(IndexReadinessState readiness) {
        return new HealthResponse(
                readiness.getStatus().name(),
                APP_VERSION,
                readiness.uptimeSeconds()
        );
    }
}
