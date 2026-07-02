package com.vectorforge.api.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Typed configuration properties for the VectorForge index.
 *
 * <h2>Why @ConfigurationProperties instead of @Value?</h2>
 * {@code @Value("${vectorforge.index.dimensions}")} works for a single property,
 * but with 8+ properties, it means 8+ field annotations scattered across the class.
 * {@code @ConfigurationProperties} binds the entire {@code vectorforge.index.*} block
 * to a single POJO with:
 * <ul>
 *   <li>Type safety — Spring validates that "768" parses as int at startup, not at runtime</li>
 *   <li>IDE autocomplete — {@code spring-boot-configuration-processor} generates metadata</li>
 *   <li>Testability — you can instantiate this record in tests with known values</li>
 *   <li>Relaxed binding — {@code mMax} in YAML binds to {@code mMax} in Java (camelCase)</li>
 * </ul>
 *
 * <h2>Why a record?</h2>
 * Records are immutable by default. Once Spring binds the properties at startup,
 * nothing should mutate the config. Using a record enforces that at the language level.
 * IMPORTANT: Spring Boot's ConfigurationProperties binding for records requires
 * all-args constructor binding — enabled via @ConstructorBinding (implicit in Spring Boot 3.x
 * for records with @ConfigurationProperties).
 *
 * <p>Registered as a Spring bean in {@link VectorForgeConfig}.</p>
 */
@ConfigurationProperties(prefix = "vectorforge.index")
public record VectorIndexProperties(
        int dimensions,
        int m,
        int mMax,
        int mMax0,
        int efConstruction,
        int efSearch,
        int overSampleFactor,
        String storagePath
) {
    /**
     * Default values for any properties not set in application.yaml.
     * Called by Spring's constructor binding if values are missing.
     * ASSUMPTION: We provide a zero-arg canonical constructor with defaults
     * so that partial configuration is safe.
     */
    public VectorIndexProperties() {
        this(768, 16, 16, 32, 200, 50, 3, "");
    }
}
