package com.vectorforge.api.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectorforge.api.config.IndexReadinessState;
import com.vectorforge.api.config.VectorIndexProperties;
import com.vectorforge.api.dto.InsertRequest;
import com.vectorforge.api.dto.SearchRequest;
import com.vectorforge.api.exception.GlobalExceptionHandler;
import com.vectorforge.api.validation.EmbeddingValidator;
import com.vectorforge.core.DuplicateIdException;
import com.vectorforge.core.SearchResult;
import com.vectorforge.core.VectorIndex;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import java.util.List;
import java.util.Map;

import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/**
 * Unit tests for VectorController using MockMvc (no real HTTP server needed).
 *
 * <h2>Testing strategy</h2>
 * We use @WebMvcTest which loads ONLY the web layer (controllers, filters, exception handlers).
 * The VectorIndex is mocked — we test the HTTP layer in isolation, not the index.
 * This keeps tests fast (no Spring context startup, no file I/O, no WAL replay).
 *
 * <h2>What we're specifically testing</h2>
 * <ul>
 *   <li>HTTP method + path routing works</li>
 *   <li>Request body deserialization works (Jackson)</li>
 *   <li>Validation errors produce 400 with ApiError body</li>
 *   <li>NaN/Infinity rejection produces 400</li>
 *   <li>STARTING state produces 503</li>
 *   <li>Successful operations produce correct status codes and response shapes</li>
 *   <li>Delete 404 for missing IDs</li>
 * </ul>
 */
@WebMvcTest(controllers = {VectorController.class})
@Import({EmbeddingValidator.class, GlobalExceptionHandler.class})
class VectorControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    // Mock the core engine — we control what it returns/throws
    @MockBean
    private VectorIndex vectorIndex;

    // Mock the properties to configure 4-dimensional index for tests
    @MockBean
    private VectorIndexProperties properties;

    @MockBean
    private IndexReadinessState readiness;

    @BeforeEach
    void setUp() {
        // Default: index is ready and configured for 4 dimensions
        when(readiness.isReady()).thenReturn(true);
        when(properties.dimensions()).thenReturn(4);
    }

    // =====================================================================
    // POST /vectors tests
    // =====================================================================

    @Nested
    @DisplayName("POST /vectors")
    class InsertTests {

        @Test
        @DisplayName("returns 201 and Location header for valid insert")
        void insertSuccess() throws Exception {
            doNothing().when(vectorIndex).insert(anyString(), any(float[].class), anyMap());

            var body = new InsertRequest("vec-1", new float[]{0.1f, 0.2f, 0.3f, 0.4f},
                    Map.of("source", "test"));

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isCreated())
                    .andExpect(header().string("Location", "/vectors/vec-1"))
                    .andExpect(jsonPath("$.id").value("vec-1"))
                    .andExpect(jsonPath("$.message").value("Vector inserted successfully"));

            verify(vectorIndex).insert(eq("vec-1"), any(float[].class), anyMap());
        }

        @Test
        @DisplayName("returns 400 when id is blank")
        void insertBlankId() throws Exception {
            var body = Map.of("id", "", "embedding", new float[]{0.1f, 0.2f, 0.3f, 0.4f});

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isBadRequest())
                    .andExpect(jsonPath("$.status").value(400))
                    .andExpect(jsonPath("$.error").value("BAD_REQUEST"));

            verifyNoInteractions(vectorIndex);
        }

        @Test
        @DisplayName("returns 400 when embedding contains NaN")
        void insertNaNEmbedding() throws Exception {
            // JSON: "embedding": [0.1, NaN, 0.3, 0.4] — NaN is invalid JSON per spec,
            // but Java serializes Float.NaN as "NaN" which some parsers allow.
            // We construct the request manually.
            String body = """
                    {"id": "vec-nan", "embedding": [0.1, "NaN", 0.3, 0.4]}
                    """;

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(body))
                    .andExpect(status().isBadRequest());
        }

        @Test
        @DisplayName("returns 400 when embedding dimension is wrong")
        void insertWrongDimension() throws Exception {
            // Index is 4-dim, sending 3-dim vector
            var body = Map.of("id", "vec-dim", "embedding", new float[]{0.1f, 0.2f, 0.3f});

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isBadRequest())
                    .andExpect(jsonPath("$.error").value("BAD_REQUEST"))
                    .andExpect(jsonPath("$.message").value(org.hamcrest.Matchers.containsString("dimension mismatch")));

            verifyNoInteractions(vectorIndex);
        }

        @Test
        @DisplayName("returns 409 when ID already exists in index")
        void insertDuplicateId() throws Exception {
            // DuplicateIdException (from vectorforge-core) is now thrown directly
            // by HnswGraph.insert() and propagates to GlobalExceptionHandler → 409.
            doThrow(new DuplicateIdException("vec-dup"))
                    .when(vectorIndex).insert(anyString(), any(float[].class), anyMap());

            var body = new InsertRequest("vec-dup", new float[]{0.1f, 0.2f, 0.3f, 0.4f}, null);

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isConflict())
                    .andExpect(jsonPath("$.error").value("CONFLICT"));
        }

        @Test
        @DisplayName("returns 503 when index is replaying WAL")
        void insertWhenNotReady() throws Exception {
            when(readiness.isReady()).thenReturn(false);

            var body = new InsertRequest("vec-1", new float[]{0.1f, 0.2f, 0.3f, 0.4f}, null);

            mockMvc.perform(post("/vectors")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isServiceUnavailable())
                    .andExpect(header().exists("Retry-After"))
                    .andExpect(jsonPath("$.error").value("SERVICE_UNAVAILABLE"));

            verifyNoInteractions(vectorIndex);
        }
    }

    // =====================================================================
    // POST /search tests
    // =====================================================================

    @Nested
    @DisplayName("POST /search")
    class SearchTests {

        @Test
        @DisplayName("returns 200 with results for valid search")
        void searchSuccess() throws Exception {
            var mockResults = List.of(
                    new SearchResult("vec-1", 0.98f, Map.of("source", "test")),
                    new SearchResult("vec-2", 0.87f, Map.of("source", "other"))
            );
            when(vectorIndex.search(any(float[].class), eq(5), anyMap()))
                    .thenReturn(mockResults);

            var body = new SearchRequest(new float[]{0.1f, 0.2f, 0.3f, 0.4f}, 5, null, null);

            mockMvc.perform(post("/search")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isOk())
                    .andExpect(jsonPath("$.results").isArray())
                    .andExpect(jsonPath("$.results.length()").value(2))
                    .andExpect(jsonPath("$.results[0].id").value("vec-1"))
                    .andExpect(jsonPath("$.results[0].score").value(0.98f))
                    .andExpect(jsonPath("$.totalResults").value(2))
                    .andExpect(jsonPath("$.queryTimeMs").isNumber());
        }

        @Test
        @DisplayName("routes to 4-arg overload when overSampleFactor is provided")
        void searchWithOverSampleFactor() throws Exception {
            when(vectorIndex.search(any(float[].class), eq(3), anyMap(), eq(10)))
                    .thenReturn(List.of());

            var body = new SearchRequest(new float[]{0.1f, 0.2f, 0.3f, 0.4f}, 3, null, 10);

            mockMvc.perform(post("/search")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isOk());

            // Verify the 4-arg overload was called, NOT the 3-arg
            verify(vectorIndex).search(any(float[].class), eq(3), anyMap(), eq(10));
            verify(vectorIndex, never()).search(any(float[].class), eq(3), anyMap());
        }

        @Test
        @DisplayName("returns 400 when k is 0")
        void searchKZero() throws Exception {
            var body = Map.of("embedding", new float[]{0.1f, 0.2f, 0.3f, 0.4f}, "k", 0);

            mockMvc.perform(post("/search")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content(objectMapper.writeValueAsString(body)))
                    .andExpect(status().isBadRequest())
                    .andExpect(jsonPath("$.error").value("BAD_REQUEST"));
        }
    }

    // =====================================================================
    // DELETE /vectors/{id} tests
    // =====================================================================

    @Nested
    @DisplayName("DELETE /vectors/{id}")
    class DeleteTests {

        @Test
        @DisplayName("returns 204 for successful delete")
        void deleteSuccess() throws Exception {
            doNothing().when(vectorIndex).delete("vec-1");

            mockMvc.perform(delete("/vectors/vec-1"))
                    .andExpect(status().isNoContent());

            verify(vectorIndex).delete("vec-1");
        }

        @Test
        @DisplayName("returns 404 when vector does not exist")
        void deleteNotFound() throws Exception {
            doThrow(new IllegalArgumentException("id not found: vec-missing"))
                    .when(vectorIndex).delete("vec-missing");

            mockMvc.perform(delete("/vectors/vec-missing"))
                    .andExpect(status().isNotFound())
                    .andExpect(jsonPath("$.error").value("NOT_FOUND"))
                    .andExpect(jsonPath("$.message").value(
                            org.hamcrest.Matchers.containsString("vec-missing")));
        }

        @Test
        @DisplayName("returns 503 when index is starting up")
        void deleteWhenNotReady() throws Exception {
            when(readiness.isReady()).thenReturn(false);

            mockMvc.perform(delete("/vectors/vec-1"))
                    .andExpect(status().isServiceUnavailable())
                    .andExpect(jsonPath("$.error").value("SERVICE_UNAVAILABLE"));

            verifyNoInteractions(vectorIndex);
        }
    }
}
