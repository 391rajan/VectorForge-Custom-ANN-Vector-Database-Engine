package com.vectorforge.api.config;

import com.vectorforge.core.VectorIndex;
import com.vectorforge.core.VectorIndexConfig;
import com.vectorforge.hnsw.HnswIndex;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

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
     * Creates and registers the VectorIndex as a Spring singleton bean.
     *
     * <p>ASSUMPTION: The HnswIndex class exists in the com.vectorforge.hnsw package
     * and has a constructor that takes {@code VectorIndexConfig}. If Agent A changes
     * the HnswIndex constructor signature, this method needs updating.</p>
     *
     * <p>The bean is declared to return {@code VectorIndex} (the interface), not
     * {@code HnswIndex} (the implementation). This enforces that Spring injects
     * the interface type everywhere, not the concrete class.</p>
     *
     * @param properties bound from vectorforge.index.* in application.yaml
     * @param readiness  the readiness state tracker — set to STARTING during WAL replay
     * @return the configured VectorIndex instance
     */
    @Bean
    public VectorIndex vectorIndex(VectorIndexProperties properties, IndexReadinessState readiness) {
        VectorIndexConfig config = buildConfig(properties);
        log.info("Initializing VectorIndex: dimensions={}, m={}, efConstruction={}, storagePath={}",
                config.dimensions(), config.m(), config.efConstruction(),
                config.storagePath() == null ? "in-memory" : config.storagePath());

        // ASSUMPTION: HnswIndex exists and its constructor accepts VectorIndexConfig.
        // If the class is named differently, update the import and instantiation here.
        // All other code in this module is decoupled from this assumption.
        HnswIndex index = new HnswIndex(config);

        // ASSUMPTION: HnswIndex does WAL replay synchronously in its constructor.
        // If it does replay asynchronously (returns before replay is done), we would need
        // to call a separate index.awaitReady() method and set state to UP only then.
        // For now: constructor returns → replay done → safe to serve.
        readiness.markReady();
        log.info("VectorIndex ready. WAL replay complete.");

        return index;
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
