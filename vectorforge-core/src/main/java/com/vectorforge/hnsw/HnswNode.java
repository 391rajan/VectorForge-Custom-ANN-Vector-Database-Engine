package com.vectorforge.hnsw;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * A single node in the HNSW graph.
 *
 * <h2>What this represents</h2>
 * Each node is one vector in the index. It holds:
 * <ul>
 *   <li>The vector data and metadata (immutable after creation)</li>
 *   <li>A connection list per layer (mutable, protected by the node's lock)</li>
 *   <li>A tombstone flag for soft deletion</li>
 * </ul>
 *
 * <h2>Why per-node locking?</h2>
 * The alternative is per-layer locking: one lock per graph layer. But that
 * serializes ALL inserts at the same layer, even if they're modifying nodes
 * in completely different regions of the graph. With M=16 and 1 million nodes,
 * that's a massive bottleneck — every insert at layer 0 would wait for every
 * other concurrent insert at layer 0.
 *
 * Per-node locking allows two inserts to proceed in parallel as long as they
 * don't modify the same node's neighbor list. The cost is ~48 bytes per node
 * (one {@link ReentrantReadWriteLock}), which is trivial compared to a 768-dim
 * float vector (3,072 bytes).
 *
 * <h2>Why ReentrantReadWriteLock instead of synchronized?</h2>
 * Two reasons:
 * <ol>
 *   <li><b>Read parallelism:</b> Multiple search threads can read a node's neighbor
 *       list concurrently (read lock). Only inserts need exclusive access (write lock).
 *       Searches are the dominant operation — in production, reads outnumber writes 100:1.</li>
 *   <li><b>Virtual thread compatibility:</b> In Java 21, {@code synchronized} blocks
 *       "pin" virtual threads to platform threads, defeating the purpose of virtual threads.
 *       {@code ReentrantReadWriteLock} does not pin.</li>
 * </ol>
 *
 * <h2>Why volatile boolean instead of AtomicBoolean for deleted?</h2>
 * The {@code deleted} flag is only ever set from false→true (never toggled back).
 * We don't need compare-and-swap semantics — just visibility across threads.
 * {@code volatile} provides exactly that guarantee with zero object overhead
 * (AtomicBoolean allocates a wrapper object per node).
 *
 * <p>Satisfies Requirement 1: HNSW node structure with fine-grained locking.</p>
 */
public class HnswNode {

    private final String id;
    private final float[] vector;
    private final Map<String, Object> metadata;
    private final int maxLayer;

    /**
     * Neighbor connections per layer.
     * {@code connections.get(layer)} is the list of neighbor IDs at that layer.
     *
     * <p>We use {@link ArrayList} (not {@link java.util.concurrent.ConcurrentSkipListSet})
     * because:</p>
     * <ol>
     *   <li>Lists are small (M=16 or 2M=32 entries) — O(n) operations are fast</li>
     *   <li>The RWLock already provides thread safety — no need for concurrent collections</li>
     *   <li>ArrayList is cache-friendly for iteration during search (contiguous memory)</li>
     *   <li>ConcurrentSkipListSet has 64+ bytes overhead per entry — wasteful for 16 elements</li>
     * </ol>
     */
    private final List<List<String>> connections;

    /**
     * Per-node read-write lock.
     * <ul>
     *   <li>Read lock: acquired by search threads reading this node's neighbor list</li>
     *   <li>Write lock: acquired by insert threads modifying this node's neighbor list</li>
     * </ul>
     */
    private final ReentrantReadWriteLock lock;

    /**
     * Tombstone flag for soft deletion.
     * When true, this node is excluded from search results but still traversed
     * during graph search (because its edges may be the only path to live nodes).
     *
     * <p>volatile ensures visibility across threads without locking.</p>
     */
    private volatile boolean deleted;

    /**
     * Creates a new HNSW node.
     *
     * @param id       unique identifier
     * @param vector   embedding vector (defensive copy is made)
     * @param metadata metadata map (defensive copy is made)
     * @param maxLayer highest layer this node appears on (0 = layer 0 only)
     */
    public HnswNode(String id, float[] vector, Map<String, Object> metadata, int maxLayer) {
        this.id = id;
        this.vector = vector.clone();  // Defensive copy — caller can't mutate our data
        this.metadata = metadata == null
                ? Collections.emptyMap()
                : Collections.unmodifiableMap(Map.copyOf(metadata));
        this.maxLayer = maxLayer;
        this.lock = new ReentrantReadWriteLock();
        this.deleted = false;

        // Pre-allocate connection lists for each layer.
        // Each layer starts with an empty ArrayList that will hold neighbor IDs.
        this.connections = new ArrayList<>(maxLayer + 1);
        for (int i = 0; i <= maxLayer; i++) {
            this.connections.add(new ArrayList<>());
        }
    }

    // ========== Accessors ==========

    public String getId() { return id; }
    public float[] getVector() { return vector; }  // No copy — internal use only, perf critical
    public Map<String, Object> getMetadata() { return metadata; }
    public int getMaxLayer() { return maxLayer; }
    public boolean isDeleted() { return deleted; }
    public void markDeleted() { this.deleted = true; }

    // ========== Connection Management ==========
    // All connection methods assume the caller holds the appropriate lock.

    /**
     * Returns the neighbor IDs at the given layer.
     * Caller must hold at least the READ lock.
     */
    public List<String> getConnections(int layer) {
        return connections.get(layer);
    }

    /**
     * Replaces the neighbor list at the given layer.
     * Caller must hold the WRITE lock.
     */
    public void setConnections(int layer, List<String> newConnections) {
        connections.set(layer, new ArrayList<>(newConnections));
    }

    /**
     * Adds a neighbor at the given layer if not already present.
     * Caller must hold the WRITE lock.
     *
     * @return true if the neighbor was added (not a duplicate)
     */
    public boolean addConnection(int layer, String neighborId) {
        List<String> layerConnections = connections.get(layer);
        if (!layerConnections.contains(neighborId)) {
            layerConnections.add(neighborId);
            return true;
        }
        return false;
    }

    // ========== Lock Access ==========

    /**
     * Returns this node's read-write lock.
     * Callers use this to acquire/release read or write locks explicitly.
     */
    public ReentrantReadWriteLock getLock() { return lock; }

    @Override
    public String toString() {
        return "HnswNode{id='" + id + "', maxLayer=" + maxLayer +
               ", deleted=" + deleted + ", dim=" + vector.length + "}";
    }
}
