package com.vectorforge.api.config;

import com.vectorforge.core.VectorIndex;
import com.vectorforge.core.VectorIndexConfig;
import com.vectorforge.distance.CosineDistance;
import com.vectorforge.hnsw.HnswIndex;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Primary;

import java.nio.file.Path;

/**
 * Spring configuration that wires the VectorForge core engine into the application context.
 *
 * <h2>Separation of concerns</h2>
 * This class is the ONLY place in the API module that knows about {@code HnswIndex}
 * (the concrete implementation class). All controllers and gRPC services depend on
 * {@code VectorIndex} (the interface). This means:
 * <ul>
 *   <li>If Agent A adds a new implementation (e.g., IvfIndex), we change one line here</li>
 *   <li>Controllers never need to change</li>
 *   <li>Tests can swap in a mock VectorIndex without touching controller code</li>
 * </ul>
 *
 * <h2>Why @Bean and not @Component on HnswIndex?</h2>
 * {@code @Component} on HnswIndex would require the core module to know about Spring,
 * violating the "framework-agnostic library" principle. By declaring it as a @Bean
 * here (in the API module), the core library stays clean.
 *
 * <h2>Interface coupling points</h2>
 * The {@code VectorIndex} interface exposed here has four methods:
 * <pre>
 *   insert(String id, float[] vector, Map<String, Object> metadata)
 *   search(float[] queryVector, int k, Map<String, Object> filters)
 *   search(float[] queryVector, int k, Map<String, Object> filters, int overSampleFactor)
 *   delete(String id)
 *   int size()
 * </pre>
 * If Agent A changes ANY of these signatures (e.g., adds a weight parameter to insert()),
 * the following files in THIS module need updating:
 * <ul>
 *   <li>{@code VectorController.java} — the insert() call in the POST /vectors handler</li>
 *   <li>{@code GrpcVectorService.java} — the insert() call in the Insert RPC handler</li>
 *   <li>{@code vectorforge.proto} — if the new parameter is user-facing, update InsertRequest</li>
 *   <li>{@code openapi.yaml} — if user-facing, update the InsertRequest schema</li>
 * </ul>
 */
@Configuration
@EnableConfigurationProperties(VectorIndexProperties.class)
public class VectorForgeConfig {

    private static final Logger log = LoggerFactory.getLogger(VectorForgeConfig.class);

    /**
     * Creates the {@link HnswIndex} singleton and registers it as a Spring bean under
     * the concrete type. This is the canonical instance — both beans below share it.
     *
     * <h2>Why expose two beans for the same object?</h2>
     * <ul>
     *   <li>{@code hnswIndex()} → typed as {@code HnswIndex} — for consumers that need
     *       implementation-specific methods: {@link OperationsController} and
     *       {@link com.vectorforge.api.grpc.GrpcVectorService} call
     *       {@code HnswIndex.getStats()} which is NOT on the {@code VectorIndex} interface.
     *       Agent A explicitly documented this: "API layer should use HnswIndex directly".</li>
     *   <li>{@code vectorIndex()} → typed as {@code VectorIndex} — for functional consumers
     *       ({@link com.vectorforge.api.controller.VectorController}) that must remain
     *       decoupled from the implementation so a swap to a different index type only
     *       requires changing this config class, not the controllers.</li>
     * </ul>
     * Both beans point to the same underlying object — Spring creates it once here.
     *
     * @param properties bound from vectorforge.index.* in application.yaml
     * @param readiness  readiness state tracker — set to UP after construction completes
     * @return the fully initialised HnswIndex instance
     */
    @Bean
    public HnswIndex hnswIndex(VectorIndexProperties properties, IndexReadinessState readiness) {
        VectorIndexConfig config = buildConfig(properties);
        log.info("Initializing HnswIndex: dimensions={}, m={}, efConstruction={}, storagePath={}",
                config.dimensions(), config.m(), config.efConstruction(),
                config.storagePath() == null ? "in-memory" : config.storagePath());

        HnswIndex index = new HnswIndex(config);

        // WAL replay happens synchronously inside the HnswIndex constructor.
        // Once the constructor returns the index is fully ready to serve.
        readiness.markReady();
        log.info("HnswIndex ready. WAL replay complete.");

        return index;
    }

    /**
     * Exposes the same {@link HnswIndex} instance as a {@link VectorIndex} bean.
     *
     * <p>{@code @Primary} ensures that when Spring sees an injection point typed as
     * {@code VectorIndex} it uses this bean (the HnswIndex) rather than complaining
     * about ambiguity. Injection points typed as {@code HnswIndex} receive the concrete
     * bean directly from {@link #hnswIndex}.</p>
     */
    @Bean
    @Primary
    public VectorIndex vectorIndex(HnswIndex hnswIndex) {
        // The same object, just exposed under the interface type.
        return hnswIndex;
    }

    private VectorIndexConfig buildConfig(VectorIndexProperties props) {
        Path storagePath = (props.storagePath() == null || props.storagePath().isBlank())
                ? null
                : Path.of(props.storagePath());

        return new VectorIndexConfig(
                props.dimensions(),
                props.m(),
                props.mMax(),
                props.mMax0(),
                props.efConstruction(),
                props.efSearch(),
                props.overSampleFactor(),
                new com.vectorforge.distance.CosineDistance(),
                storagePath
        );
    }
}
