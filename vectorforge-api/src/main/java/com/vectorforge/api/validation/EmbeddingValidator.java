package com.vectorforge.api.validation;

import com.vectorforge.api.config.VectorIndexProperties;
import org.springframework.stereotype.Component;

/**
 * Validates embedding vectors before they reach the core engine.
 *
 * <h2>Why validate at the API boundary instead of the core engine?</h2>
 * The core engine (HnswIndex) does validate dimensionality and throws
 * {@code IllegalArgumentException} on mismatch. But there are important reasons
 * to add a SECOND layer of validation here at the API boundary:
 *
 * <ol>
 *   <li><b>Fail fast:</b> We reject bad input before acquiring any index locks,
 *       before doing any heap allocations in the core engine. This is cheaper.</li>
 *   <li><b>Better error messages:</b> The API layer knows the HTTP context — it can
 *       say "expected 768, got 512 at field 'embedding'" whereas the core engine
 *       just says "dimension mismatch". The API can pinpoint which field failed.</li>
 *   <li><b>NaN/Infinity are NOT caught by the core engine:</b> The HNSW index
 *       does NOT validate NaN or Infinity. If we let NaN through:
 *       - Cosine distance computation returns NaN (any float op involving NaN = NaN)
 *       - The heap ordering in search breaks (NaN comparisons return false,
 *         corrupting the priority queue ordering)
 *       - The corrupted vector is now permanently in the graph
 *       - Future searches near that vector return garbage results silently
 *       This is an index corruption bug — silent, hard to diagnose in production.</li>
 *   <li><b>Infinity similarly corrupts distance calculations:</b>
 *       Infinity × anything = Infinity, so dot products overflow.
 *       cosineDistance(Infinity-vector, normal-vector) = NaN, corrupting search results.</li>
 * </ol>
 *
 * <h2>What each check catches</h2>
 * <ul>
 *   <li>{@link #validateEmbedding} — dimension mismatch AND NaN/Infinity scan</li>
 *   <li>Dimension check: catches wrong-model embeddings (e.g., client sending
 *       384-dim MiniLM vectors to a 768-dim BERT index)</li>
 *   <li>NaN/Infinity scan: catches training bugs (embeddings that failed to normalize),
 *       serialization errors (JSON parsers that represent missing values as NaN),
 *       or numerical overflow in the client's embedding model</li>
 * </ul>
 *
 * <h2>What would happen if each check were missing</h2>
 * <ul>
 *   <li>Missing dimension check: {@code IllegalArgumentException} from deep inside
 *       {@code HnswIndex.insert()} — the error is caught by our exception handler, but
 *       we've already allocated memory and held locks unnecessarily.</li>
 *   <li>Missing NaN check: the NaN vector is inserted into the graph. Distance from
 *       NaN-vector to any other vector is NaN. NaN comparisons in the priority queue
 *       during search are undefined — the queue ordering becomes arbitrary. Results
 *       near the NaN vector are silently wrong. No exception is thrown. Very hard
 *       to diagnose: users see degraded search quality, not an error.</li>
 *   <li>Missing Infinity check: similar to NaN — Infinity in a dot product cascades
 *       to Infinity or NaN in subsequent operations. Same corruption, same silent failure.</li>
 * </ul>
 */
@Component
public class EmbeddingValidator {

    private final int configuredDimensions;

    /**
     * @param properties injected from application.yaml via {@code VectorIndexProperties}
     */
    public EmbeddingValidator(VectorIndexProperties properties) {
        this.configuredDimensions = properties.dimensions();
    }

    /**
     * Validates an embedding vector.
     *
     * <p>Checks, in order:
     * <ol>
     *   <li>Not null (should be caught by @NotNull, but belt-and-suspenders)</li>
     *   <li>Dimension matches the configured index dimensionality</li>
     *   <li>No NaN values — would corrupt cosine distance computation</li>
     *   <li>No Infinity values — would overflow dot products in distance calculation</li>
     * </ol>
     *
     * @param embedding the vector to validate
     * @param fieldName name of the field for error messages (e.g., "embedding", "queryVector")
     * @throws EmbeddingValidationException if any check fails, with a precise error message
     */
    public void validateEmbedding(float[] embedding, String fieldName) {
        if (embedding == null) {
            throw new EmbeddingValidationException(
                    fieldName + " must not be null");
        }

        // ---- Check 1: Dimensionality ----
        // Why check this here AND let the core engine check it?
        // We check here for the fast-fail + better error message reason.
        // The core engine check is the final safety net in case someone calls
        // VectorIndex.insert() directly (bypassing the API layer).
        if (embedding.length != configuredDimensions) {
            throw new EmbeddingValidationException(String.format(
                    "Embedding dimension mismatch for field '%s': expected %d, got %d. " +
                    "Ensure your embedding model produces %d-dimensional vectors.",
                    fieldName, configuredDimensions, embedding.length, configuredDimensions));
        }

        // ---- Check 2: NaN and Infinity scan ----
        // Why iterate the full vector? Because NaN/Infinity can appear at any index.
        // We use Float.isFinite() which returns true ONLY for non-NaN, non-Infinity values.
        // This is the canonical Java idiom: faster than (isNaN || isInfinite) because
        // it's a single intrinsic operation on most JVMs.
        //
        // Performance note: For 768-dim vectors, this is a sequential scan of 768 floats =
        // ~768 cache line accesses. Modern CPUs can auto-vectorize this with SIMD. The cost
        // is negligible compared to the actual HNSW insert (~O(log N) graph traversals).
        for (int i = 0; i < embedding.length; i++) {
            if (!Float.isFinite(embedding[i])) {
                throw new EmbeddingValidationException(String.format(
                        "Non-finite value at %s[%d] = %f. " +
                        "Embedding vectors must contain only finite float values (no NaN or Infinity). " +
                        "Check your embedding model's output normalization.",
                        fieldName, i, embedding[i]));
            }
        }
    }

    /**
     * Validates the overSampleFactor if provided.
     * A value of 0 or negative is invalid — the engine would retrieve 0 candidates before filtering.
     *
     * @param overSampleFactor nullable; null is valid (means "use index default")
     * @throws EmbeddingValidationException if provided and < 1
     */
    public void validateOverSampleFactor(Integer overSampleFactor) {
        if (overSampleFactor != null && overSampleFactor < 1) {
            throw new EmbeddingValidationException(
                    "overSampleFactor must be at least 1 if provided, got: " + overSampleFactor);
        }
    }

    /**
     * Typed exception for validation failures.
     * Caught by {@link com.vectorforge.api.exception.GlobalExceptionHandler} and mapped to HTTP 400.
     */
    public static class EmbeddingValidationException extends RuntimeException {
        public EmbeddingValidationException(String message) {
            super(message);
        }
    }
}
