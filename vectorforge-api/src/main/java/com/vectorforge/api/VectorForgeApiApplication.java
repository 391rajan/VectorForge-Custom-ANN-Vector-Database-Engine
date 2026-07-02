package com.vectorforge.api;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Spring Boot application entry point for the VectorForge API layer.
 *
 * <h2>What this class does</h2>
 * {@code @SpringBootApplication} is a meta-annotation that combines:
 * <ul>
 *   <li>{@code @Configuration} — this class can define {@code @Bean} methods</li>
 *   <li>{@code @EnableAutoConfiguration} — Spring Boot will auto-configure a web server,
 *       Jackson, grpc-server-starter, etc. based on what's on the classpath</li>
 *   <li>{@code @ComponentScan} — scans {@code com.vectorforge.api} and subpackages
 *       for {@code @RestController}, {@code @Service}, {@code @GrpcService}, etc.</li>
 * </ul>
 *
 * <h2>Startup sequence</h2>
 * <ol>
 *   <li>Spring Boot starts and scans components</li>
 *   <li>{@code VectorIndexBean} is constructed — this may trigger WAL replay
 *       (slow operation, seconds to minutes for large indexes)</li>
 *   <li>While WAL replay runs, {@code IndexReadinessState} is set to STARTING</li>
 *   <li>HTTP server starts — requests during STARTING phase return 503</li>
 *   <li>WAL replay completes → state transitions to UP → requests are served</li>
 * </ol>
 */
@SpringBootApplication
public class VectorForgeApiApplication {

    public static void main(String[] args) {
        SpringApplication.run(VectorForgeApiApplication.class, args);
    }
}
