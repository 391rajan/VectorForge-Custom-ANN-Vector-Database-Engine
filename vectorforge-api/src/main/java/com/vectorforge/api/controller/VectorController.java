package com.vectorforge.api.controller;

import com.vectorforge.api.config.IndexReadinessState;
import com.vectorforge.api.dto.InsertRequest;
import com.vectorforge.api.dto.InsertResponse;
import com.vectorforge.api.dto.SearchRequest;
import com.vectorforge.api.dto.SearchResponse;
import com.vectorforge.api.dto.SearchResponse.SearchResultItem;
import com.vectorforge.api.exception.IndexNotReadyException;
import com.vectorforge.api.validation.EmbeddingValidator;
import com.vectorforge.core.VectorIndex;
import jakarta.validation.Valid;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.net.URI;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * REST controller for vector insert, search, and delete operations.
 *
 * <h2>Request lifecycle — tracing a POST /vectors request end-to-end</h2>
 * <pre>
 * HTTP POST /vectors (JSON body arrives at Tomcat)
 *   → Spring DispatcherServlet routes to VectorController.insertVector()
 *   → @Valid triggers Bean Validation: @NotBlank on id, @NotNull on embedding
 *       (if fails → MethodArgumentNotValidException → GlobalExceptionHandler → 400)
 *   → readiness check: if STARTING → throw IndexNotReadyException → 503
 *   → EmbeddingValidator.validateEmbedding():
 *       check dimension: embedding.length == configuredDimensions
 *       (if fails → EmbeddingValidationException → GlobalExceptionHandler → 400)
 *       scan for NaN/Infinity
 *       (if fails → EmbeddingValidationException → GlobalExceptionHandler → 400)
 *   → metadata null-safety: null → empty Map
 *   → VectorIndex.insert(id, embedding, metadata)   ← CORE ENGINE CALL
 *       [this is com.vectorforge.core.VectorIndex#insert(String, float[], Map)]
 *       [implemented by com.vectorforge.hnsw.HnswIndex]
 *       if id already exists → IllegalArgumentException("already exists")
 *           → controller catches it → throws DuplicateVectorException → 409
 *       if dimension mismatch (safety net) → IllegalArgumentException → 400
 *       success → void return
 *   → controller builds InsertResponse and returns 201 Created
 *       with Location: /vectors/{id} header
 * </pre>
 *
 * <h2>Interface coupling points</h2>
 * <ul>
 *   <li>{@code VectorIndex.insert(String, float[], Map)} — line ~105 below.
 *       If Agent A changes insert() to return a boolean, add a weight parameter,
 *       or throws a different exception for duplicates, ONLY this method changes.</li>
 *   <li>{@code VectorIndex.search(float[], int, Map)} — line ~150 below.
 *       If Agent A changes the search return type from List&lt;SearchResult&gt; to something
 *       else, ONLY the lambda in the stream().map() call changes.</li>
 *   <li>{@code VectorIndex.delete(String)} — line ~185 below.
 *       If Agent A throws a typed NoSuchVectorException instead of IllegalArgumentException,
 *       remove the message-inspection workaround and catch the typed exception directly.</li>
 * </ul>
 */
@RestController
public class VectorController {

    private static final Logger log = LoggerFactory.getLogger(VectorController.class);

    // The core engine interface — injected by Spring.
    // We depend on VectorIndex (interface), NOT HnswIndex (implementation).
    // This is the ONLY reference to the core engine in this controller.
    private final VectorIndex index;
    private final EmbeddingValidator validator;
    private final IndexReadinessState readiness;

    public VectorController(VectorIndex index,
                            EmbeddingValidator validator,
                            IndexReadinessState readiness) {
        this.index = index;
        this.validator = validator;
        this.readiness = readiness;
    }

    // =====================================================================
    // POST /vectors — Insert a vector
    // =====================================================================

    /**
     * Inserts a vector into the HNSW index.
     *
     * <p>Every validation check is applied before the core engine is called:</p>
     * <ol>
     *   <li>Bean validation (@Valid): id not blank, embedding not null (free, declarative)</li>
     *   <li>Readiness check: index is UP (not replaying WAL)</li>
     *   <li>EmbeddingValidator: dimension match + NaN/Infinity scan</li>
     *   <li>Then and only then: VectorIndex.insert()</li>
     * </ol>
     *
     * @param request parsed and @Valid-checked request body
     * @return 201 Created with Location header and InsertResponse body
     */
    @PostMapping(value = "/vectors",
                 consumes = "application/json",
                 produces = "application/json")
    public ResponseEntity<InsertResponse> insertVector(@Valid @RequestBody InsertRequest request) {
        log.debug("POST /vectors id={} dim={}", request.id(), request.embedding().length);

        // ---- Step 1: Readiness check ----
        // Must happen before EmbeddingValidator because the configured dimensions
        // might not be stable if the index is still replaying WAL.
        if (!readiness.isReady()) {
            throw new IndexNotReadyException();
        }

        // ---- Step 2: Validate embedding (dimension + NaN/Inf) ----
        // Throws EmbeddingValidationException → GlobalExceptionHandler → 400
        validator.validateEmbedding(request.embedding(), "embedding");

        // ---- Step 3: Null-safe metadata ----
        // VectorIndex.insert() accepts null metadata (maps to empty map in HnswNode constructor).
        // We pass null through as-is — the core engine handles it.
        Map<String, Object> metadata = request.metadata() != null
                ? request.metadata()
                : Collections.emptyMap();

        // ---- Step 4: Call the core engine ----
        // File:   vectorforge-core/src/main/java/com/vectorforge/core/VectorIndex.java  line 42
        // Method: void insert(String id, float[] vector, Map<String, Object> metadata)
        // Impl:   com.vectorforge.hnsw.HnswIndex → delegates to HnswGraph.insert()
        //
        // DuplicateIdException (extends IllegalArgumentException) is thrown by HnswGraph.insert()
        // line 131 if the ID already exists. It propagates directly to GlobalExceptionHandler
        // which maps it to 409 Conflict — no catch block needed here.
        //
        // Other IllegalArgumentExceptions (dimension mismatch safety net, null id) also propagate
        // to GlobalExceptionHandler → 400 Bad Request.
        index.insert(request.id(), request.embedding(), metadata);

        log.info("Inserted vector id={}", request.id());

        // ---- Step 5: Build 201 response ----
        return ResponseEntity
                .created(URI.create("/vectors/" + request.id()))
                .body(new InsertResponse(request.id(), "Vector inserted successfully"));
    }

    // =====================================================================
    // POST /search — k-nearest-neighbor search
    // =====================================================================

    /**
     * Performs approximate nearest-neighbor search.
     *
     * <p>Routes to the 3-arg or 4-arg {@code VectorIndex.search()} overload
     * depending on whether {@code overSampleFactor} is present in the request.</p>
     *
     * <p>Why POST and not GET? See the OpenAPI spec comment on /search.</p>
     *
     * @param request parsed search request with embedding, k, optional filters + overSampleFactor
     * @return 200 OK with ordered search results and timing
     */
    @PostMapping(value = "/search",
                 consumes = "application/json",
                 produces = "application/json")
    public ResponseEntity<SearchResponse> searchVectors(@Valid @RequestBody SearchRequest request) {
        log.debug("POST /search k={} dim={} filters={} overSampleFactor={}",
                request.k(), request.embedding().length,
                request.filters() != null, request.overSampleFactor());

        if (!readiness.isReady()) {
            throw new IndexNotReadyException();
        }

        // Validate the query embedding (dimension + NaN/Infinity)
        validator.validateEmbedding(request.embedding(), "embedding");

        // Validate optional overSampleFactor (must be ≥ 1 if provided)
        validator.validateOverSampleFactor(request.overSampleFactor());

        Map<String, Object> filters = request.filters() != null
                ? request.filters()
                : Collections.emptyMap();

        long startNanos = System.nanoTime();

        // ---- Core engine call ----
        // File:   vectorforge-core/src/main/java/com/vectorforge/core/VectorIndex.java
        // Method (3-arg): List<SearchResult> search(float[], int, Map)           — line 58
        // Method (4-arg): List<SearchResult> search(float[], int, Map, int)      — line 72 (default)
        // Impl:   com.vectorforge.hnsw.HnswIndex (4-arg overrides the default)
        //
        // If Agent A changes the return type of search() from List<SearchResult> to something
        // else, ONLY the stream mapping below (SearchResultItem::from) needs updating.
        List<com.vectorforge.core.SearchResult> rawResults;
        if (request.overSampleFactor() != null) {
            // 4-arg overload: caller-specified overSampleFactor
            rawResults = index.search(
                    request.embedding(),
                    request.k(),
                    filters,
                    request.overSampleFactor()
            );
        } else {
            // 3-arg overload: use index-level default overSampleFactor (from VectorIndexConfig)
            rawResults = index.search(request.embedding(), request.k(), filters);
        }

        double queryTimeMs = (System.nanoTime() - startNanos) / 1_000_000.0;

        // Convert core SearchResult → API SearchResultItem DTO
        // SearchResultItem.from() is the single change point if SearchResult structure changes.
        List<SearchResultItem> results = rawResults.stream()
                .map(SearchResultItem::from)
                .toList();

        log.debug("Search returned {} results in {:.2f}ms", results.size(), queryTimeMs);

        return ResponseEntity.ok(new SearchResponse(results, queryTimeMs, results.size()));
    }

    // =====================================================================
    // DELETE /vectors/{id} — Remove a vector
    // =====================================================================

    /**
     * Tombstones a vector by ID.
     *
     * <h2>Why 204 No Content and not 200 OK?</h2>
     * A successful delete has nothing meaningful to return. 204 is the standard
     * HTTP idiom for "it worked, nothing to say". 200 would imply a body is coming.
     *
     * <h2>How we distinguish 404 from 400 for IllegalArgumentException</h2>
     * The {@code VectorIndex.delete()} contract says it throws {@code IllegalArgumentException}
     * for both null ids AND missing ids. We inspect the exception message:
     * <ul>
     *   <li>"not found" → VectorNotFoundException → 404</li>
     *   <li>anything else (null id etc.) → IllegalArgumentException propagates → 400</li>
     * </ul>
     * ASSUMPTION: This message-sniffing is fragile if Agent A changes the exception message.
     * A cleaner solution is for Agent A to throw a typed exception for missing IDs.
     *
     * @param id the vector ID from the path
     * @return 204 No Content on success
     */
    @DeleteMapping(value = "/vectors/{id}", produces = "application/json")
    public ResponseEntity<Void> deleteVector(@PathVariable String id) {
        log.debug("DELETE /vectors/{}", id);

        if (!readiness.isReady()) {
            throw new IndexNotReadyException();
        }

        if (id == null || id.isBlank()) {
            throw new IllegalArgumentException("Vector id must not be null or empty");
        }

        // ---- Core engine call ----
        // File:   vectorforge-core/src/main/java/com/vectorforge/core/VectorIndex.java  line 88
        // Method: void delete(String id)
        // Impl:   com.vectorforge.hnsw.HnswIndex
        //
        // HnswIndex.delete() throws IllegalArgumentException in two cases:
        //   "id must not be null or empty"   → 400 (caught above before reaching here)
        //   "No vector found with id: <id>"  → 404 (we map to VectorNotFoundException below)
        try {
            index.delete(id);
        } catch (IllegalArgumentException ex) {
            // Match the exact message from HnswIndex.delete() line 157:
            //   throw new IllegalArgumentException("No vector found with id: " + id)
            // We check the prefix rather than the full message so the ID value doesn't affect matching.
            String msg = ex.getMessage() != null ? ex.getMessage() : "";
            if (msg.startsWith("No vector found with id:")) {
                throw new VectorNotFoundException(id);
            }
            // Other argument problems → 400
            throw ex;
        }

        log.info("Deleted vector id={}", id);
        return ResponseEntity.noContent().build();
    }
}
