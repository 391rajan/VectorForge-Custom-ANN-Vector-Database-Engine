package com.vectorforge.core;

import com.vectorforge.distance.CosineDistance;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class BruteForceIndexTest {

    private BruteForceIndex index;

    @BeforeEach
    void setUp() {
        index = new BruteForceIndex(2, new CosineDistance());
    }

    @Test
    void testBasicOperations() {
        index.insert("v1", new float[]{1.0f, 0.0f}, Map.of("tag", "a"));
        index.insert("v2", new float[]{0.0f, 1.0f}, Map.of("tag", "b"));
        
        assertEquals(2, index.size());
        
        List<SearchResult> results = index.search(new float[]{1.0f, 0.0f}, 1, null);
        assertEquals(1, results.size());
        assertEquals("v1", results.get(0).id());
        
        index.delete("v1");
        assertEquals(1, index.size());
        
        results = index.search(new float[]{1.0f, 0.0f}, 1, null);
        assertEquals("v2", results.get(0).id()); // v1 is deleted
    }

    @Test
    void testFilters() {
        index.insert("v1", new float[]{1.0f, 0.0f}, Map.of("color", "red"));
        index.insert("v2", new float[]{1.0f, 0.0f}, Map.of("color", "blue"));
        
        List<SearchResult> results = index.search(
                new float[]{1.0f, 0.0f}, 
                10, 
                Map.of("color", "blue")
        );
        
        assertEquals(1, results.size());
        assertEquals("v2", results.get(0).id());
    }
}
