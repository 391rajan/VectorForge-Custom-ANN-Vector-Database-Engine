package com.vectorforge.api.dto;

import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.Map;

/**
 * Request body for POST /search.
 *
 * @param embedding        query vector — must match the configured index dimensionality
 * @param k                number of nearest neighbors to return — must be ≥ 1
 * @param filters          optional metadata equality filters — null = no filtering
 * @param overSampleFactor optional per-query over-sample factor for filtered searches —
 *                         null means use the index-level default (configured in VectorIndexConfig)
 */
public record SearchRequest(
        @NotNull(message = "embedding must not be null")
        @Size(min = 1, message = "embedding must not be empty")
        float[] embedding,

        @Min(value = 1, message = "k must be at least 1")
        int k,

        // null = no filter. We intentionally do NOT annotate this as @NotNull
        // so clients can omit the field entirely.
        Map<String, Object> filters,

        // null = use index-level default overSampleFactor from VectorIndexConfig.
        // If provided, must be ≥ 1.
        // We validate this manually in VectorController because @Min doesn't
        // apply to Integer (boxed type) for null values — it would reject null.
        Integer overSampleFactor
) {}
