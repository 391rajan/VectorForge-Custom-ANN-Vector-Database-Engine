package com.vectorforge.core;

import java.util.Map;

/**
 * A single result from a vector similarity search.
 *
 * <h2>Score semantics</h2>
 * {@code score} is cosine <em>similarity</em> (0.0 to 1.0, higher = more similar),
 * even though the engine internally uses cosine <em>distance</em> for heap ordering.
 * The conversion happens at the boundary: {@code score = 1.0 - internalDistance}.
 * This is what users expect — "0.95 means 95% similar" is intuitive;
 * "0.05 means a distance of 0.05" is not.
 *
 * <h2>Why Comparable?</h2>
 * Ordered by score descending (most similar first). This lets callers sort results
 * naturally with {@code Collections.sort()} and matches the expected "best first" order.
 *
 * <p>Satisfies Requirement 4: search result type.</p>
 *
 * @param id       the unique identifier of the matching vector
 * @param score    cosine similarity score (0.0 to 1.0, higher = more similar)
 * @param metadata the metadata map associated with this vector
 */
public record SearchResult(
        String id,
        float score,
        Map<String, Object> metadata
) implements Comparable<SearchResult> {

    /**
     * Natural ordering: higher score first (descending).
     * If scores are equal, break ties by ID for deterministic ordering in tests.
     */
    @Override
    public int compareTo(SearchResult other) {
        int cmp = Float.compare(other.score, this.score); // descending by score
        if (cmp != 0) return cmp;
        return this.id.compareTo(other.id); // ascending by ID for determinism
    }
}
