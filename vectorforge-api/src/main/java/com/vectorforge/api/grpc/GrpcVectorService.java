package com.vectorforge.api.grpc;

import com.google.protobuf.Struct;
import com.google.protobuf.Value;
import com.vectorforge.api.config.IndexReadinessState;
import com.vectorforge.api.validation.EmbeddingValidator;
import com.vectorforge.api.validation.EmbeddingValidator.EmbeddingValidationException;
import com.vectorforge.core.DuplicateIdException;
import com.vectorforge.core.IndexStats;
import com.vectorforge.core.SearchResult;
import com.vectorforge.core.VectorIndex;
import com.vectorforge.core.VectorNotFoundException;
import com.vectorforge.hnsw.HnswIndex;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;
import net.devh.boot.grpc.server.service.GrpcService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import vectorforge.v1.VectorForgeServiceGrpc;
import vectorforge.v1.VectorforgeProto.*;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * gRPC service implementation — mirrors the REST controllers but speaks Protocol Buffers.
 *
 * <h2>Why duplicate validation logic here instead of sharing with REST controllers?</h2>
 * gRPC and REST are two separate transport protocols. A gRPC client NEVER goes through
 * the Spring MVC DispatcherServlet — gRPC requests arrive on a different port (9090)
 * via Netty, entirely bypassing the HTTP stack. That means:
 * <ul>
 *   <li>Spring's @Valid / Bean Validation does NOT run for gRPC</li>
 *   <li>GlobalExceptionHandler does NOT intercept gRPC exceptions</li>
 *   <li>We must validate inputs and handle errors explicitly in gRPC handlers</li>
 * </ul>
 * We reuse {@link EmbeddingValidator} (same bean) to avoid duplicating the NaN/dimension
 * logic. Error mapping uses gRPC Status codes instead of HTTP status codes.
 *
 * <h2>gRPC error code mapping</h2>
 * <pre>
 *   EmbeddingValidationException → Status.INVALID_ARGUMENT (= HTTP 400)
 *   IllegalArgumentException     → Status.INVALID_ARGUMENT (= HTTP 400)
 *   DuplicateIdException         → Status.ALREADY_EXISTS   (= HTTP 409, caught by type — no message sniffing)
 *   VectorNotFoundException      → Status.NOT_FOUND        (= HTTP 404)
 *   IndexNotReady                → Status.UNAVAILABLE      (= HTTP 503)
 *   Unexpected Exception         → Status.INTERNAL         (= HTTP 500)
 * </pre>
 *
 * <h2>Core engine interface coupling</h2>
 * Same coupling points as VectorController:
 * <ul>
 *   <li>VectorIndex.insert(String, float[], Map) — in Insert() RPC handler</li>
 *   <li>VectorIndex.search(float[], int, Map) / search(float[], int, Map, int) — in Search()</li>
 *   <li>VectorIndex.delete(String) — in Delete()</li>
 *   <li>HnswIndex.getStats() — in Stats() (not on VectorIndex interface; injected as HnswIndex)</li>
 * </ul>
 *
 * <h2>Protobuf ↔ Java type conversions</h2>
 * The tricky conversions are:
 * <ul>
 *   <li>repeated float → float[]: {@code listToFloatArray()} helper below</li>
 *   <li>google.protobuf.Struct → Map<String, Object>: {@code structToMap()} helper</li>
 *   <li>Map<String, Object> → google.protobuf.Struct: {@code mapToStruct()} helper</li>
 * </ul>
 * These conversions are isolated in helper methods so they can be tested independently.
 */
@GrpcService
public class GrpcVectorService extends VectorForgeServiceGrpc.VectorForgeServiceImplBase {

    private static final Logger log = LoggerFactory.getLogger(GrpcVectorService.class);

    private final VectorIndex index;
    private final HnswIndex hnswIndex;
    private final EmbeddingValidator validator;
    private final IndexReadinessState readiness;

    /**
     * @param index     injected as {@code VectorIndex} for insert/search/delete
     * @param hnswIndex injected as {@code HnswIndex} for stats — {@code getStats()} is
     *                  not on the interface (Agent A documented HnswIndex as the direct consumer)
     */
    public GrpcVectorService(VectorIndex index,
                             HnswIndex hnswIndex,
                             EmbeddingValidator validator,
                             IndexReadinessState readiness) {
        this.index = index;
        this.hnswIndex = hnswIndex;
        this.validator = validator;
        this.readiness = readiness;
    }

    // =====================================================================
    // Insert RPC — mirrors POST /vectors
    // =====================================================================

    @Override
    public void insert(InsertRequest request, StreamObserver<InsertResponse> responseObserver) {
        log.debug("gRPC Insert id={}", request.getId());

        // ---- Readiness check → UNAVAILABLE ----
        if (!readiness.isReady()) {
            responseObserver.onError(Status.UNAVAILABLE
                    .withDescription("Index is replaying WAL, not ready yet")
                    .asRuntimeException());
            return;
        }

        // ---- Input validation ----
        if (request.getId().isBlank()) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription("id must not be null or empty")
                    .asRuntimeException());
            return;
        }

        float[] embedding = listToFloatArray(request.getEmbeddingList());

        try {
            // Dimension check + NaN/Infinity scan
            // Throws EmbeddingValidationException on failure
            validator.validateEmbedding(embedding, "embedding");
        } catch (EmbeddingValidationException ex) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        }

        Map<String, Object> metadata = request.hasMetadata()
                ? structToMap(request.getMetadata())
                : Collections.emptyMap();

        // ---- Core engine call ----
        // VectorIndex.insert(String, float[], Map)
        // Sourced from: vectorforge-core VectorIndex.java line 42
        //
        // DuplicateIdException (extends IllegalArgumentException) is thrown by HnswGraph.insert()
        // line 131 when the ID already exists. We catch it by TYPE — no message sniffing.
        // Other IllegalArgumentExceptions (null id, dimension mismatch) → INVALID_ARGUMENT.
        try {
            index.insert(request.getId(), embedding, metadata);
        } catch (DuplicateIdException ex) {
            // Caught specifically — maps to gRPC ALREADY_EXISTS (= HTTP 409)
            responseObserver.onError(Status.ALREADY_EXISTS
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        } catch (IllegalArgumentException ex) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        } catch (Exception ex) {
            log.error("Unexpected error during gRPC Insert id={}", request.getId(), ex);
            responseObserver.onError(Status.INTERNAL
                    .withDescription("An unexpected error occurred")
                    .asRuntimeException());
            return;
        }

        log.info("gRPC: Inserted vector id={}", request.getId());
        responseObserver.onNext(InsertResponse.newBuilder()
                .setId(request.getId())
                .setMessage("Vector inserted successfully")
                .build());
        responseObserver.onCompleted();
    }

    // =====================================================================
    // Search RPC — mirrors POST /search
    // =====================================================================

    @Override
    public void search(SearchRequest request, StreamObserver<SearchResponse> responseObserver) {
        log.debug("gRPC Search k={}", request.getK());

        if (!readiness.isReady()) {
            responseObserver.onError(Status.UNAVAILABLE
                    .withDescription("Index is replaying WAL, not ready yet")
                    .asRuntimeException());
            return;
        }

        if (request.getK() < 1) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription("k must be at least 1, got: " + request.getK())
                    .asRuntimeException());
            return;
        }

        float[] embedding = listToFloatArray(request.getEmbeddingList());

        try {
            validator.validateEmbedding(embedding, "embedding");
        } catch (EmbeddingValidationException ex) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        }

        // Validate overSampleFactor if present
        if (request.hasOverSampleFactor()) {
            int osf = request.getOverSampleFactor().getValue();
            if (osf < 1) {
                responseObserver.onError(Status.INVALID_ARGUMENT
                        .withDescription("overSampleFactor must be at least 1, got: " + osf)
                        .asRuntimeException());
                return;
            }
        }

        Map<String, Object> filters = request.hasFilters()
                ? structToMap(request.getFilters())
                : Collections.emptyMap();

        long startNanos = System.nanoTime();

        // ---- Core engine call ----
        // VectorIndex.search() — 3-arg or 4-arg overload
        // Sourced from: vectorforge-core VectorIndex.java lines 58 and 72
        List<SearchResult> rawResults;
        try {
            if (request.hasOverSampleFactor()) {
                rawResults = index.search(embedding, request.getK(), filters,
                        request.getOverSampleFactor().getValue());
            } else {
                rawResults = index.search(embedding, request.getK(), filters);
            }
        } catch (IllegalArgumentException ex) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        } catch (Exception ex) {
            log.error("Unexpected error during gRPC Search", ex);
            responseObserver.onError(Status.INTERNAL
                    .withDescription("An unexpected error occurred")
                    .asRuntimeException());
            return;
        }

        double queryTimeMs = (System.nanoTime() - startNanos) / 1_000_000.0;

        // Build response — convert SearchResult → SearchResultItem proto message
        SearchResponse.Builder responseBuilder = SearchResponse.newBuilder()
                .setQueryTimeMs(queryTimeMs)
                .setTotalResults(rawResults.size());

        for (SearchResult result : rawResults) {
            responseBuilder.addResults(SearchResultItem.newBuilder()
                    .setId(result.id())
                    .setScore(result.score())
                    .setMetadata(mapToStruct(result.metadata()))
                    .build());
        }

        responseObserver.onNext(responseBuilder.build());
        responseObserver.onCompleted();
    }

    // =====================================================================
    // Delete RPC — mirrors DELETE /vectors/{id}
    // =====================================================================

    @Override
    public void delete(DeleteRequest request, StreamObserver<DeleteResponse> responseObserver) {
        log.debug("gRPC Delete id={}", request.getId());

        if (!readiness.isReady()) {
            responseObserver.onError(Status.UNAVAILABLE
                    .withDescription("Index is replaying WAL, not ready yet")
                    .asRuntimeException());
            return;
        }

        if (request.getId().isBlank()) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription("id must not be null or empty")
                    .asRuntimeException());
            return;
        }

        // ---- Core engine call ----
        // VectorIndex.delete(String) — HnswIndex.java line 149
        // VectorNotFoundException → NOT_FOUND
        // "id must not be null or empty"  → INVALID_ARGUMENT
        try {
            index.delete(request.getId());
        } catch (VectorNotFoundException ex) {
            responseObserver.onError(Status.NOT_FOUND
                    .withDescription("Vector with id '" + request.getId() + "' not found")
                    .asRuntimeException());
            return;
        } catch (IllegalArgumentException ex) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription(ex.getMessage())
                    .asRuntimeException());
            return;
        } catch (Exception ex) {
            log.error("Unexpected error during gRPC Delete id={}", request.getId(), ex);
            responseObserver.onError(Status.INTERNAL
                    .withDescription("An unexpected error occurred")
                    .asRuntimeException());
            return;
        }

        log.info("gRPC: Deleted vector id={}", request.getId());
        responseObserver.onNext(DeleteResponse.newBuilder()
                .setMessage("Vector deleted successfully")
                .build());
        responseObserver.onCompleted();
    }

    // =====================================================================
    // Health RPC — mirrors GET /health
    // =====================================================================

    @Override
    public void health(HealthRequest request, StreamObserver<HealthResponse> responseObserver) {
        HealthResponse.Status grpcStatus = switch (readiness.getStatus()) {
            case UP -> HealthResponse.Status.UP;
            case STARTING -> HealthResponse.Status.STARTING;
            case DEGRADED -> HealthResponse.Status.DEGRADED;
        };

        responseObserver.onNext(HealthResponse.newBuilder()
                .setStatus(grpcStatus)
                .setVersion(com.vectorforge.api.dto.HealthResponse.APP_VERSION)
                .setUptimeSeconds(readiness.uptimeSeconds())
                .build());
        responseObserver.onCompleted();
    }

    // =====================================================================
    // Stats RPC — mirrors GET /stats
    // =====================================================================

    @Override
    public void stats(StatsRequest request, StreamObserver<StatsResponse> responseObserver) {
        if (!readiness.isReady()) {
            responseObserver.onError(Status.UNAVAILABLE
                    .withDescription("Index is replaying WAL, not ready yet")
                    .asRuntimeException());
            return;
        }

        // ---- Call HnswIndex.getStats() directly ----
        // File: vectorforge-core/.../hnsw/HnswIndex.java  line 190
        // Returns IndexStats with totalVectors, liveVectors, deletedVectors,
        //         dimensions, maxLayer, layerCount, m, efConstruction, efSearch
        IndexStats stats = hnswIndex.getStats();

        int mMax0 = hnswIndex.getConfig().mMax0();
        long vectorDataBytes    = (long) stats.totalVectors() * stats.dimensions() * Float.BYTES;
        long graphOverheadBytes = (long) stats.totalVectors() * mMax0 * 2L * Long.BYTES;
        long memEstimate = vectorDataBytes + graphOverheadBytes;

        responseObserver.onNext(StatsResponse.newBuilder()
                .setVectorCount(stats.liveVectors())
                .setLayerCount(stats.layerCount())
                .setMemoryEstimateBytes(memEstimate)
                .setIndexDimensions(stats.dimensions())
                .build());
        responseObserver.onCompleted();
    }

    // =====================================================================
    // Type conversion helpers
    // =====================================================================

    /**
     * Converts a protobuf {@code List<Float>} (from repeated float field) to {@code float[]}.
     *
     * <h2>Why not just use toArray()?</h2>
     * Java generics don't allow {@code List<Float>.toArray(float[])} — generics only work
     * with boxed types. We must iterate and unbox manually. This is a known Java limitation.
     */
    private static float[] listToFloatArray(List<Float> list) {
        float[] arr = new float[list.size()];
        for (int i = 0; i < list.size(); i++) {
            arr[i] = list.get(i);
        }
        return arr;
    }

    /**
     * Converts a {@code google.protobuf.Struct} to {@code Map<String, Object>}.
     *
     * <p>Struct supports nested values (nested Struct, list, bool, number, string, null).
     * We handle the common scalar types here. Nested Struct fields are recursively converted.
     *
     * <p>ASSUMPTION: Metadata values are flat key-value pairs (string/number/boolean).
     * If clients send nested objects as metadata, they will be converted to a nested Map.
     * The core engine stores them as {@code Map<String, Object>} without further interpretation.
     */
    private static Map<String, Object> structToMap(Struct struct) {
        Map<String, Object> map = new HashMap<>();
        for (Map.Entry<String, Value> entry : struct.getFieldsMap().entrySet()) {
            map.put(entry.getKey(), valueToObject(entry.getValue()));
        }
        return Collections.unmodifiableMap(map);
    }

    private static Object valueToObject(Value value) {
        return switch (value.getKindCase()) {
            case STRING_VALUE  -> value.getStringValue();
            case NUMBER_VALUE  -> value.getNumberValue();
            case BOOL_VALUE    -> value.getBoolValue();
            case STRUCT_VALUE  -> structToMap(value.getStructValue());
            case LIST_VALUE    -> value.getListValue().getValuesList()
                                       .stream().map(GrpcVectorService::valueToObject).toList();
            case NULL_VALUE, KIND_NOT_SET -> null;
        };
    }

    /**
     * Converts a {@code Map<String, Object>} to {@code google.protobuf.Struct}.
     * Needed for returning metadata in SearchResultItem and returning it to gRPC clients.
     */
    private static Struct mapToStruct(Map<String, Object> map) {
        if (map == null || map.isEmpty()) return Struct.getDefaultInstance();
        Struct.Builder builder = Struct.newBuilder();
        for (Map.Entry<String, Object> entry : map.entrySet()) {
            builder.putFields(entry.getKey(), objectToValue(entry.getValue()));
        }
        return builder.build();
    }

    private static Value objectToValue(Object obj) {
        if (obj == null)               return Value.newBuilder().setNullValue(com.google.protobuf.NullValue.NULL_VALUE).build();
        if (obj instanceof String s)   return Value.newBuilder().setStringValue(s).build();
        if (obj instanceof Number n)   return Value.newBuilder().setNumberValue(n.doubleValue()).build();
        if (obj instanceof Boolean b)  return Value.newBuilder().setBoolValue(b).build();
        if (obj instanceof Map<?,?> m) {
            @SuppressWarnings("unchecked")
            Map<String, Object> typedMap = (Map<String, Object>) m;
            return Value.newBuilder().setStructValue(mapToStruct(typedMap)).build();
        }
        // Fallback: serialize as string
        return Value.newBuilder().setStringValue(obj.toString()).build();
    }
}
