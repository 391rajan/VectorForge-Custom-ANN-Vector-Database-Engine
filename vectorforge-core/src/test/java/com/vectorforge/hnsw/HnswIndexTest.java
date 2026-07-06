package com.vectorforge.hnsw;

import com.vectorforge.core.SearchResult;
import com.vectorforge.core.VectorIndexConfig;
import com.vectorforge.core.DuplicateIdException;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class HnswIndexTest {

    private HnswIndex index;

    @BeforeEach
    void setUp() {
        // Dimension 2 for easy reasoning in tests
        VectorIndexConfig config = VectorIndexConfig.withDefaults(2);
        index = new HnswIndex(config);
    }

    @AfterEach
    void tearDown() {
        index.close();
    }

    @Test
    void testBasicInsertAndSearch() {
        index.insert("vec1", new float[]{1.0f, 0.0f}, null);
        index.insert("vec2", new float[]{0.0f, 1.0f}, null);
        
        // Exact match for vec1
        List<SearchResult> results = index.search(new float[]{1.0f, 0.0f}, 1, null);
        
        assertEquals(1, results.size());
        assertEquals("vec1", results.get(0).id());
        assertEquals(1.0f, results.get(0).score(), 1e-5f);
    }

    @Test
    void testDuplicateInsertThrows() {
        index.insert("vec1", new float[]{1.0f, 0.0f}, null);
        
        assertThrows(DuplicateIdException.class, () -> 
            index.insert("vec1", new float[]{0.0f, 1.0f}, null)
        );
    }

    @Test
    void testDeleteAndSearch() {
        index.insert("vec1", new float[]{1.0f, 0.0f}, null);
        index.insert("vec2", new float[]{0.9f, 0.1f}, null); // Very close to vec1
        
        // Before delete, searching near vec1 returns vec1 first
        List<SearchResult> results1 = index.search(new float[]{1.0f, 0.0f}, 1, null);
        assertEquals("vec1", results1.get(0).id());
        
        // Delete vec1
        index.delete("vec1");
        
        // After delete, searching near vec1 returns vec2
        List<SearchResult> results2 = index.search(new float[]{1.0f, 0.0f}, 1, null);
        assertEquals(1, results2.size());
        assertEquals("vec2", results2.get(0).id());
        
        // Size should reflect deletion
        assertEquals(1, index.size());
    }

    @Test
    void testFilteredSearch() {
        index.insert("red1", new float[]{1.0f, 0.0f}, Map.of("color", "red"));
        index.insert("blue1", new float[]{0.9f, 0.0f}, Map.of("color", "blue")); // Closer but wrong color
        
        // Search exactly at red1, but filter for blue
        List<SearchResult> results = index.search(
                new float[]{1.0f, 0.0f}, 
                1, 
                Map.of("color", "blue")
        );
        
        assertEquals(1, results.size());
        assertEquals("blue1", results.get(0).id());
    }
}
