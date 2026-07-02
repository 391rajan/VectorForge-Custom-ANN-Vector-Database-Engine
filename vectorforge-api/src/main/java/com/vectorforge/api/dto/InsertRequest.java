package com.vectorforge.api.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.Map;

/**
 * Request body for POST /vectors.
 *
 * <h2>Why a separate DTO and not reuse the core engine's types?</h2>
 * The core engine takes {@code float[]} for the vector, but HTTP clients send JSON
 * arrays that Jackson deserializes as {@code float[]} via {@code Float[]}.
 * Having a DTO layer lets us:
 * <ul>
 *   <li>Apply Bean Validation annotations ({@code @NotBlank}, {@code @NotNull}) declaratively</li>
 *   <li>Evolve the HTTP API shape independently of the core engine interface</li>
 *   <li>Rename or reshape fields for the API without touching core code</li>
 * </ul>
 *
 * <h2>Bean Validation vs. manual validation</h2>
 * {@code @NotBlank} and {@code @NotNull} are checked by Spring's {@code @Valid} processing
 * BEFORE our controller code runs. This gives us free "field is missing" 400 errors.
 * However, NaN/Infinity and dimension checks CANNOT be expressed as Bean Validation
 * annotations — they require knowledge of the runtime configuration (configured dimensions).
 * Those checks live in {@link com.vectorforge.api.validation.EmbeddingValidator}.
 *
 * @param id        unique identifier — must be non-null and non-blank
 * @param embedding the embedding vector — must be non-null and non-empty
 * @param metadata  optional metadata — null is treated as empty map downstream
 */
public record InsertRequest(
        @NotBlank(message = "id must not be null or empty")
        String id,

        @NotNull(message = "embedding must not be null")
        @Size(min = 1, message = "embedding must not be empty")
        float[] embedding,

        // metadata is optional — null is explicitly allowed
        Map<String, Object> metadata
) {}
