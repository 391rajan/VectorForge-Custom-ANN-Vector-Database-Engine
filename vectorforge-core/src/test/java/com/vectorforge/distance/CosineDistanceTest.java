package com.vectorforge.distance;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class CosineDistanceTest {

    private final CosineDistance metric = new CosineDistance();

    @Test
    void testIdenticalVectors() {
        float[] a = {1.0f, 2.0f, 3.0f};
        float[] b = {1.0f, 2.0f, 3.0f};
        
        // similarity = 1.0, distance = 0.0
        assertEquals(0.0f, metric.compute(a, b), 1e-6f);
    }

    @Test
    void testOrthogonalVectors() {
        float[] a = {1.0f, 0.0f};
        float[] b = {0.0f, 1.0f};
        
        // dot = 0, similarity = 0.0, distance = 1.0
        assertEquals(1.0f, metric.compute(a, b), 1e-6f);
    }

    @Test
    void testOppositeVectors() {
        float[] a = {1.0f, 2.0f};
        float[] b = {-1.0f, -2.0f};
        
        // similarity = -1.0, distance = 2.0
        assertEquals(2.0f, metric.compute(a, b), 1e-6f);
    }

    @Test
    void testZeroVector() {
        float[] a = {1.0f, 2.0f};
        float[] zero = {0.0f, 0.0f};
        
        // By definition in our implementation, zero vector distance is 1.0
        assertEquals(1.0f, metric.compute(a, zero), 1e-6f);
        assertEquals(1.0f, metric.compute(zero, a), 1e-6f);
        assertEquals(1.0f, metric.compute(zero, zero), 1e-6f);
    }

    @Test
    void testMagnitudeInvariance() {
        float[] a = {1.0f, 1.0f};
        float[] b = {100.0f, 100.0f}; // Same direction, different magnitude
        
        // Cosine distance only cares about angle, not magnitude
        assertEquals(0.0f, metric.compute(a, b), 1e-6f);
    }
}
