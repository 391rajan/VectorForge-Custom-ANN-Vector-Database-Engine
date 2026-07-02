package com.vectorforge.hnsw;

import com.vectorforge.distance.DistanceMetric;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * The core HNSW (Hierarchical Navigable Small World) graph data structure.
 *
 * <h2>Algorithm overview</h2>
 * HNSW is a multi-layer graph where each layer is a navigable small-world graph.
 * The top layer is sparse (few nodes), each subsequent layer adds more nodes,
 * and layer 0 contains ALL nodes. This creates a "highway" system:
 * <ul>
 *   <li>Upper layers: long-range "highways" for fast coarse navigation</li>
 *   <li>Lower layers: dense "local roads" for precise nearest-neighbor search</li>
 * </ul>
 *
 * Search descends from the top layer to layer 0, narrowing in on the target region.
 * This gives O(log N) search complexity, similar to skip lists.
 *
 * <h2>Concurrency model</h2>
 * <ul>
 *   <li><b>Node map:</b> {@link ConcurrentHashMap} — lock-free reads, fine-grained writes</li>
 *   <li><b>Entry point:</b> {@link ReentrantLock} — protects the rare entry-point updates</li>
 *   <li><b>Neighbor lists:</b> Per-node {@link ReentrantReadWriteLock} — searches take read
 *       locks, inserts take write locks on individual nodes they modify</li>
 *   <li><b>Deadlock prevention:</b> When locking multiple nodes, always lock in
 *       lexicographic ID order</li>
 * </ul>
 *
 * <p>Satisfies Requirement 1: HNSW graph with concurrent insert/search.</p>
 */
public class HnswGraph {

    private static final Logger log = LoggerFactory.getLogger(HnswGraph.class);

    private final int m;               // connections per insert
    private final int mMax;            // max connections for layers 1+
    private final int mMax0;           // max connections for layer 0 (2*M)
    private final int efConstruction;  // beam width during insert
    private final double mL;           // level normalization factor: 1/ln(M)
    private final DistanceMetric distanceMetric;
    private final NeighborSelection neighborSelection;

    // ======== Shared mutable state ========

    /** All nodes in the graph. ConcurrentHashMap for lock-free lookups during search. */
    private final ConcurrentHashMap<String, HnswNode> nodes = new ConcurrentHashMap<>();

    /** 
     * Current entry point (the node at the highest layer).
     * Volatile for visibility; mutations protected by entryPointLock. 
     */
    private volatile HnswNode entryPoint;

    /** Current maximum layer in the graph. Volatile for same reason as entryPoint. */
    private volatile int maxLevel = -1;

    /**
     * Protects entry point updates.
     *
     * WHY A SEPARATE LOCK (not the entry point node's RWLock)?
     * The entry point lock protects a STATE TRANSITION (changing which node IS the entry point),
     * not a data modification on a specific node. Using the entry point node's own lock would
     * be wrong because after the update, that node is no longer the entry point — the lock
     * would protect the wrong thing. This lock protects the POINTER, not the node.
     *
     * RACE CONDITION PREVENTED:
     * Thread A inserts node at layer=3, Thread B inserts at layer=4. Both see maxLevel=2.
     * Without this lock: both try to become entry point. If A writes last, entry point = A
     * (layer 3) but B (layer 4) is orphaned — searches starting from A will never visit
     * B's layer 4. With the lock: only one thread updates at a time, the higher layer wins.
     */
    private final ReentrantLock entryPointLock = new ReentrantLock();

    public HnswGraph(int m, int mMax, int mMax0, int efConstruction, DistanceMetric distanceMetric) {
        this.m = m;
        this.mMax = mMax;
        this.mMax0 = mMax0;
        this.efConstruction = efConstruction;
        this.distanceMetric = distanceMetric;
        this.neighborSelection = new NeighborSelection(distanceMetric);

        // mL = 1/ln(M) — the normalization factor for random layer assignment.
        // This gives an exponential distribution of layers, mirroring skip lists.
        // With M=16: mL ≈ 0.3607
        //   P(layer >= 1) ≈ 1/16 ≈ 6.25%
        //   P(layer >= 2) ≈ 1/256 ≈ 0.39%
        //   P(layer >= 3) ≈ 1/4096 ≈ 0.024%
        this.mL = 1.0 / Math.log(m);
    }

    // ======================================================================
    //  INSERT — Algorithm 1 from Malkov & Yashunin
    // ======================================================================

    /**
     * Inserts a new node into the HNSW graph.
     *
     * <h3>Algorithm walkthrough</h3>
     * <ol>
     *   <li>Assign a random layer L to the new node (exponential distribution)</li>
     *   <li>Phase 1 (Descent): From the top layer down to L+1, greedily find the
     *       single closest node to use as entry point for the next layer</li>
     *   <li>Phase 2 (Insert): From min(L, maxLevel) down to layer 0, find the
     *       efConstruction nearest neighbors at each layer and add bidirectional edges</li>
     *   <li>Phase 3 (Entry point update): If L > maxLevel, update the entry point</li>
     * </ol>
     *
     * <h3>Concurrency: what gets locked and when</h3>
     * <ul>
     *   <li>Phase 1 (descent): NO LOCKS. Read-only traversal. We read neighbor lists
     *       under read locks on individual nodes.</li>
     *   <li>Phase 2 (insert): WRITE LOCK on each neighbor node when adding edges.
     *       Locks are acquired in lexicographic ID order to prevent deadlocks.</li>
     *   <li>Phase 3 (entry point): entryPointLock (ReentrantLock) for the CAS-like update.</li>
     * </ul>
     */
    public void insert(HnswNode newNode) {
        // Add to the node map first. ConcurrentHashMap.putIfAbsent is atomic.
        HnswNode existing = nodes.putIfAbsent(newNode.getId(), newNode);
        if (existing != null) {
            throw new com.vectorforge.core.DuplicateIdException(newNode.getId());
        }

        // Special case: first node in an empty graph.
        if (entryPoint == null) {
            entryPointLock.lock();
            try {
                if (entryPoint == null) {
                    // Double-checked locking: another thread may have set the entry point
                    // between our null check above and acquiring the lock.
                    entryPoint = newNode;
                    maxLevel = newNode.getMaxLayer();
                    log.debug("First node inserted: {} at layer {}", newNode.getId(), maxLevel);
                    return;
                }
            } finally {
                entryPointLock.unlock();
            }
        }

        // Snapshot the current state. These are volatile reads — we see the latest values
        // even if another thread just updated them.
        HnswNode currentEntryPoint = this.entryPoint;
        int currentMaxLevel = this.maxLevel;
        int newNodeLevel = newNode.getMaxLayer();

        // ---- Phase 1: Greedy descent from top layer to newNodeLevel+1 ----
        // At each layer above the new node's max layer, we just find the single
        // closest node (ef=1). This is fast — we're just navigating the "highway"
        // to get to the right neighborhood before doing the real work.
        String currentNearestId = currentEntryPoint.getId();
        for (int layer = currentMaxLevel; layer > newNodeLevel; layer--) {
            List<Map.Entry<String, Float>> nearest = searchLayer(
                    newNode.getVector(), currentNearestId, 1, layer
            );
            if (!nearest.isEmpty()) {
                currentNearestId = nearest.get(0).getKey();
            }
        }

        // ---- Phase 2: Insert at each layer from min(newNodeLevel, currentMaxLevel) to 0 ----
        // This is where the real work happens. At each layer:
        //   1. Find efConstruction nearest neighbors (beam search)
        //   2. Select M neighbors using the heuristic
        //   3. Add bidirectional edges (new node ↔ each neighbor)
        //   4. If any neighbor now has too many connections, shrink its list
        for (int layer = Math.min(newNodeLevel, currentMaxLevel); layer >= 0; layer--) {
            // Beam search to find candidates at this layer
            List<Map.Entry<String, Float>> candidates = searchLayer(
                    newNode.getVector(), currentNearestId, efConstruction, layer
            );

            // Build candidate map for neighbor selection
            Map<String, HnswNode> candidateNodes = new LinkedHashMap<>();
            for (Map.Entry<String, Float> candidate : candidates) {
                HnswNode node = nodes.get(candidate.getKey());
                if (node != null && !node.isDeleted()) {
                    candidateNodes.put(candidate.getKey(), node);
                }
            }

            // Select neighbors using the diversity heuristic
            int maxConnections = (layer == 0) ? mMax0 : mMax;
            List<String> selectedNeighbors = neighborSelection.selectNeighborsHeuristic(
                    newNode.getVector(), candidateNodes, m, true
            );

            // Add bidirectional edges.
            // 
            // LOCK ORDERING (deadlock prevention):
            // When we need to lock multiple nodes (to add edges), we lock in
            // lexicographic order of their IDs. This prevents circular-wait deadlocks.
            //
            // Example: Thread A inserting node X locks neighbors {B, D, A} in order A→B→D.
            //          Thread B inserting node Y locks neighbors {D, A, C} in order A→C→D.
            //          No circular dependency is possible.
            //
            // We first set the new node's connections (we own it, no lock needed yet),
            // then lock each neighbor to add the reverse edge.

            // Set forward edges: newNode → selected neighbors
            newNode.getLock().writeLock().lock();
            try {
                newNode.setConnections(layer, selectedNeighbors);
            } finally {
                newNode.getLock().writeLock().unlock();
            }

            // Set reverse edges: each neighbor → newNode
            // Lock each neighbor individually, in lexicographic order.
            List<String> sortedNeighborIds = new ArrayList<>(selectedNeighbors);
            Collections.sort(sortedNeighborIds);

            for (String neighborId : sortedNeighborIds) {
                HnswNode neighbor = nodes.get(neighborId);
                if (neighbor == null) continue;

                neighbor.getLock().writeLock().lock();
                try {
                    // RACE CONDITION PREVENTED:
                    // Without this lock, two concurrent inserts both adding edges to the
                    // same neighbor could interleave:
                    //   Thread A reads neighbor's connections: {P, Q}
                    //   Thread B reads neighbor's connections: {P, Q}
                    //   Thread A writes: {P, Q, X}
                    //   Thread B writes: {P, Q, Y}  ← Thread A's edge to X is LOST
                    //
                    // With the write lock, only one thread modifies at a time:
                    //   Thread A acquires lock, reads {P, Q}, writes {P, Q, X}, releases
                    //   Thread B acquires lock, reads {P, Q, X}, writes {P, Q, X, Y}, releases
                    //   Both edges preserved.

                    neighbor.addConnection(layer, newNode.getId());

                    // If the neighbor now has too many connections, shrink.
                    // This happens when the neighbor already had maxConnections edges
                    // and we just added one more. We use the same heuristic to pick
                    // which edges to keep.
                    List<String> neighborConnections = neighbor.getConnections(layer);
                    if (neighborConnections.size() > maxConnections) {
                        shrinkConnections(neighbor, layer, maxConnections);
                    }
                } finally {
                    neighbor.getLock().writeLock().unlock();
                }
            }

            // Update entry point for next layer's search
            if (!candidates.isEmpty()) {
                currentNearestId = candidates.get(0).getKey();
            }
        }

        // ---- Phase 3: Update entry point if new node is at a higher layer ----
        if (newNodeLevel > currentMaxLevel) {
            entryPointLock.lock();
            try {
                // Double-check under lock: another concurrent insert may have already
                // updated maxLevel to something even higher.
                if (newNodeLevel > this.maxLevel) {
                    this.entryPoint = newNode;
                    this.maxLevel = newNodeLevel;
                    log.debug("New entry point: {} at layer {}", newNode.getId(), newNodeLevel);
                }
            } finally {
                entryPointLock.unlock();
            }
        }
    }

    // ======================================================================
    //  SEARCH — Algorithm 5 from Malkov & Yashunin (K-NN Query)
    // ======================================================================

    /**
     * Finds the k nearest neighbors of a query vector.
     *
     * <h3>Algorithm</h3>
     * <ol>
     *   <li>Phase 1 (Descent): From top layer down to layer 1, greedily find the closest
     *       node (ef=1) to use as starting point for the next layer</li>
     *   <li>Phase 2 (Search): At layer 0, run beam search with ef=efSearch to find
     *       the efSearch closest candidates</li>
     *   <li>Phase 3 (Result): Return the top-k from those candidates</li>
     * </ol>
     *
     * <h3>Concurrency: no write locks needed</h3>
     * Search only reads neighbor lists. It acquires READ locks on individual nodes,
     * which are compatible with other read locks (multiple searches can proceed
     * concurrently on the same node). Search only blocks if an insert is actively
     * holding a WRITE lock on a specific node.
     *
     * @param queryVector the query embedding
     * @param k           number of nearest neighbors to return
     * @param efSearch    beam width (higher = better recall, slower search)
     * @return list of (nodeId, distance) pairs, sorted by distance ascending
     */
    public List<Map.Entry<String, Float>> search(float[] queryVector, int k, int efSearch) {
        if (entryPoint == null || nodes.isEmpty()) {
            return Collections.emptyList();
        }

        // ef must be >= k, otherwise we can't return k results from the beam
        int ef = Math.max(efSearch, k);

        HnswNode currentEntryPoint = this.entryPoint;
        int currentMaxLevel = this.maxLevel;

        // Phase 1: Greedy descent from top layer to layer 1 (ef=1)
        String currentNearestId = currentEntryPoint.getId();
        for (int layer = currentMaxLevel; layer >= 1; layer--) {
            List<Map.Entry<String, Float>> nearest = searchLayer(
                    queryVector, currentNearestId, 1, layer
            );
            if (!nearest.isEmpty()) {
                currentNearestId = nearest.get(0).getKey();
            }
        }

        // Phase 2: Full beam search at layer 0
        List<Map.Entry<String, Float>> results = searchLayer(
                queryVector, currentNearestId, ef, 0
        );

        // Phase 3: Return top-k results (already sorted by distance ascending)
        return results.subList(0, Math.min(k, results.size()));
    }

    // ======================================================================
    //  SEARCH-LAYER — Algorithm 2 (Beam search within a single layer)
    // ======================================================================

    /**
     * Beam search within a single layer of the graph.
     *
     * <h3>How it works</h3>
     * This is a modified BFS with a bounded result set:
     * <ul>
     *   <li><b>candidates</b> (min-heap): unexplored nodes, closest first</li>
     *   <li><b>results</b> (max-heap): best results so far, farthest first
     *       (so we can quickly check/remove the worst result)</li>
     *   <li><b>visited</b> (set): prevents re-visiting nodes</li>
     * </ul>
     *
     * At each step, we pop the closest unvisited candidate, examine its neighbors,
     * and add promising ones to both the candidate queue and result set.
     * We stop when the closest remaining candidate is farther than the worst result —
     * no further exploration can improve the result set.
     *
     * <h3>Why two heaps?</h3>
     * The candidates heap finds the "most promising direction to explore" (min-heap).
     * The results heap tracks "the current worst accepted result" (max-heap).
     * When results overflow ef, we remove the farthest. This bounded-size approach
     * is why HNSW search is O(ef * M) per layer, not O(N).
     *
     * @param queryVector  the query embedding
     * @param entryPointId starting node ID for this layer's search
     * @param ef           beam width (number of candidates to track)
     * @param layer        which graph layer to search
     * @return up to ef results sorted by distance ascending (closest first)
     */
    private List<Map.Entry<String, Float>> searchLayer(
            float[] queryVector, String entryPointId, int ef, int layer
    ) {
        HnswNode epNode = nodes.get(entryPointId);
        if (epNode == null) {
            return Collections.emptyList();
        }

        float epDist = distanceMetric.compute(queryVector, epNode.getVector());

        // Visited set: prevents cycles and redundant distance computations
        Set<String> visited = new HashSet<>();
        visited.add(entryPointId);

        // Candidates: min-heap (closest unvisited candidates first)
        // We explore from the closest candidate outward.
        PriorityQueue<Map.Entry<String, Float>> candidates = new PriorityQueue<>(
                Comparator.comparingDouble(Map.Entry::getValue)
        );
        candidates.add(Map.entry(entryPointId, epDist));

        // Results: max-heap (farthest accepted result first)
        // We keep at most ef results, removing the farthest when full.
        PriorityQueue<Map.Entry<String, Float>> results = new PriorityQueue<>(
                (a, b) -> Float.compare(b.getValue(), a.getValue()) // max-heap
        );
        results.add(Map.entry(entryPointId, epDist));

        while (!candidates.isEmpty()) {
            // Pop the closest unvisited candidate
            Map.Entry<String, Float> closest = candidates.poll();
            float closestDist = closest.getValue();

            // TERMINATION CONDITION:
            // If the closest remaining candidate is farther than the worst result,
            // no further exploration can improve the result set. All remaining
            // candidates (and their neighbors) are even farther.
            float farthestResultDist = results.peek().getValue();
            if (closestDist > farthestResultDist) {
                break;
            }

            // Explore neighbors of the closest candidate.
            // We acquire a READ lock on the node to safely iterate its neighbor list.
            HnswNode closestNode = nodes.get(closest.getKey());
            if (closestNode == null) continue;

            List<String> neighbors;
            closestNode.getLock().readLock().lock();
            try {
                // RACE CONDITION PREVENTED (torn reads):
                // Without this read lock, an insert thread could be modifying
                // closestNode's neighbor list while we iterate it. In Java,
                // ArrayList iteration during concurrent modification throws
                // ConcurrentModificationException. Even without the exception,
                // we might see a partially-updated list (some new neighbors
                // present, some not yet added), leading to inconsistent search.
                //
                // With the read lock, we see a consistent snapshot of the
                // neighbor list. Multiple search threads can hold read locks
                // simultaneously — searches don't block each other.
                if (closestNode.getMaxLayer() >= layer) {
                    neighbors = new ArrayList<>(closestNode.getConnections(layer));
                } else {
                    neighbors = Collections.emptyList();
                }
            } finally {
                closestNode.getLock().readLock().unlock();
            }

            for (String neighborId : neighbors) {
                if (visited.contains(neighborId)) continue;
                visited.add(neighborId);

                HnswNode neighborNode = nodes.get(neighborId);
                if (neighborNode == null) continue;

                float neighborDist = distanceMetric.compute(queryVector, neighborNode.getVector());

                // Add to candidates and results if this neighbor is promising:
                // either it's closer than the worst result, or we haven't filled ef slots yet.
                farthestResultDist = results.peek().getValue();
                if (neighborDist < farthestResultDist || results.size() < ef) {
                    candidates.add(Map.entry(neighborId, neighborDist));
                    results.add(Map.entry(neighborId, neighborDist));

                    // Keep results bounded at ef
                    if (results.size() > ef) {
                        results.poll(); // Remove farthest (max-heap polls the max)
                    }
                }
            }
        }

        // Convert results to a sorted list (closest first)
        List<Map.Entry<String, Float>> sortedResults = new ArrayList<>(results);
        sortedResults.sort(Comparator.comparingDouble(Map.Entry::getValue));
        return sortedResults;
    }

    // ======================================================================
    //  Helper methods
    // ======================================================================

    /**
     * Shrinks a node's connection list at a given layer to maxConnections
     * using the diversity heuristic.
     *
     * <p>Caller MUST hold the node's write lock.</p>
     */
    private void shrinkConnections(HnswNode node, int layer, int maxConnections) {
        List<String> currentConnections = node.getConnections(layer);
        if (currentConnections.size() <= maxConnections) return;

        // Build candidate map from current connections
        Map<String, HnswNode> candidateNodes = new LinkedHashMap<>();
        for (String connId : currentConnections) {
            HnswNode connNode = nodes.get(connId);
            if (connNode != null) {
                candidateNodes.put(connId, connNode);
            }
        }

        // Use the same heuristic that selected them originally
        List<String> shrunk = neighborSelection.selectNeighborsHeuristic(
                node.getVector(), candidateNodes, maxConnections, true
        );
        node.setConnections(layer, shrunk);
    }

    /**
     * Generates a random layer for a new node using the HNSW exponential distribution.
     *
     * <pre>
     *   level = floor(-ln(uniform(0,1)) * mL)    where mL = 1/ln(M)
     * </pre>
     *
     * This mirrors skip-list layer assignment: most nodes go to layer 0,
     * ~1/M go to layer 1, ~1/M² go to layer 2, etc.
     *
     * @return the max layer for a new node (0 = layer 0 only)
     */
    public int randomLevel() {
        // ThreadLocalRandom avoids contention on Random's internal AtomicLong seed.
        // With a shared Random, concurrent inserts would contend on the seed CAS,
        // causing unnecessary retries. ThreadLocalRandom is per-thread, zero contention.
        double r = ThreadLocalRandom.current().nextDouble();

        // Guard: r could theoretically be 0.0, which makes ln(0) = -infinity.
        // Clamp to a tiny positive value.
        if (r == 0.0) r = 1e-10;

        return (int) Math.floor(-Math.log(r) * mL);
    }

    // ======== Accessors for StorageManager and HnswIndex ========

    public HnswNode getNode(String id) { return nodes.get(id); }
    public ConcurrentHashMap<String, HnswNode> getNodes() { return nodes; }
    public HnswNode getEntryPoint() { return entryPoint; }
    public int getMaxLevel() { return maxLevel; }
    public int size() {
        return (int) nodes.values().stream().filter(n -> !n.isDeleted()).count();
    }

    /** Sets the entry point directly (used during snapshot recovery). */
    public void setEntryPoint(HnswNode node, int level) {
        entryPointLock.lock();
        try {
            this.entryPoint = node;
            this.maxLevel = level;
        } finally {
            entryPointLock.unlock();
        }
    }

    /** Adds a node directly without HNSW insert logic (used during snapshot recovery). */
    public void addNodeDirect(HnswNode node) {
        nodes.put(node.getId(), node);
    }
}
