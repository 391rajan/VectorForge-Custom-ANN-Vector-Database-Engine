package com.vectorforge.storage;

import com.vectorforge.distance.CosineDistance;
import com.vectorforge.distance.DistanceMetric;
import com.vectorforge.hnsw.HnswGraph;
import com.vectorforge.hnsw.HnswNode;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class SnapshotManagerTest {

    private Path tempDir;
    private SnapshotManager snapshotManager;
    private DistanceMetric metric;

    @BeforeEach
    void setUp() throws IOException {
        tempDir = Files.createTempDirectory("vectorforge-snapshot-test");
        snapshotManager = new SnapshotManager(tempDir);
        metric = new CosineDistance();
    }

    @AfterEach
    void tearDown() throws IOException {
        Files.walk(tempDir)
             .sorted(Comparator.reverseOrder())
             .map(Path::toFile)
             .forEach(java.io.File::delete);
    }

    @Test
    void testSaveAndLoadSnapshot() throws IOException {
        // 1. Build a graph
        HnswGraph originalGraph = new HnswGraph(16, 16, 32, 200, metric);
        
        HnswNode n1 = new HnswNode("v1", new float[]{1.0f, 0.0f}, Map.of("color", "red"), 1);
        HnswNode n2 = new HnswNode("v2", new float[]{0.0f, 1.0f}, null, 0);
        
        // Manually set some connections to test structure persistence
        n1.addConnection(0, "v2");
        n2.addConnection(0, "v1");
        
        originalGraph.addNodeDirect(n1);
        originalGraph.addNodeDirect(n2);
        originalGraph.setEntryPoint(n1, 1);
        
        long walSeqNo = 42L;

        // 2. Save snapshot
        Path snapshotPath = snapshotManager.saveSnapshot(originalGraph, 2, 16, 200, walSeqNo);
        assertTrue(Files.exists(snapshotPath));

        // 3. Load snapshot
        Optional<SnapshotManager.SnapshotLoadResult> resultOpt = snapshotManager.loadLatestSnapshot(metric);
        assertTrue(resultOpt.isPresent());
        
        SnapshotManager.SnapshotLoadResult result = resultOpt.get();
        assertEquals(walSeqNo, result.walSequenceNumber());
        assertEquals(2, result.dimensions());
        assertEquals(16, result.m());
        
        HnswGraph loadedGraph = result.graph();
        assertEquals(2, loadedGraph.size());
        assertEquals(1, loadedGraph.getMaxLevel());
        assertEquals("v1", loadedGraph.getEntryPoint().getId());
        
        // Verify node data
        HnswNode loadedN1 = loadedGraph.getNode("v1");
        assertNotNull(loadedN1);
        assertEquals(1, loadedN1.getMaxLayer());
        assertEquals("red", loadedN1.getMetadata().get("color"));
        
        // Verify structure (connections)
        assertTrue(loadedN1.getConnections(0).contains("v2"));
    }
}
