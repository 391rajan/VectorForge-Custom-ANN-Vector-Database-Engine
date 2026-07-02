package com.vectorforge.api.dto;

import com.vectorforge.core.SearchResult;

import java.util.List;
import java.util.Map;

/**
 * Response body for POST /search.
 *
 * <h2>Why include queryTimeMs?</h2>
 * Search latency is the primary metric clients care about for tuning efSearch
 * and overSampleFactor. Including it in the response (alongside X-Query-Time-Ms header)
 * means clients can log it without parsing response headers.
 *
 * @param results      ordered list of nearest neighbors (most similar first)
 * @param queryTimeMs  time to execute the search in milliseconds
 * @param totalResults number of results returned (convenience = results.size())
 */
public record SearchResponse(
        List<SearchResultItem> results,
        double queryTimeMs,
        int totalResults
) {

    /**
     * A single search result item.
     *
     * <h2>Score semantics</h2>
     * score is cosine SIMILARITY [0.0, 1.0]. This is NOT distance.
     * The core engine's SearchResult already does the conversion:
     * {@code score = 1.0 - cosineDistance}. We just pass it through here.
     *
     * Sourced from: {@code com.vectorforge.core.SearchResult}
     * Fields: {@code SearchResult.id()}, {@code SearchResult.score()}, {@code SearchResult.metadata()}
     *
     * @param id       matching vector's unique identifier
     * @param score    cosine similarity [0.0, 1.0]
     * @param metadata metadata associated with the vector at insert time
     */
    public record SearchResultItem(String id, float score, Map<String, Object> metadata) {

        /**
         * Factory method to convert from the core engine's SearchResult record
         * to the API DTO.
         *
         * This is the ONLY place where we depend on the SearchResult type from
         * vectorforge-core. If Agent A renames or restructures SearchResult,
         * this method is the single change point in the API layer.
         *
         * @param result the core engine search result
         * @return API DTO form
         */
        public static SearchResultItem from(SearchResult result) {
            return new SearchResultItem(result.id(), result.score(), result.metadata());
        }
    }
}
