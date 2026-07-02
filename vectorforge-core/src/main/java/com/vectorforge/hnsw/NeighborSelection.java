package com.vectorforge.hnsw;

import com.vectorforge.distance.DistanceMetric;

import java.util.*;

/**
 * Neighbor selection strategies for HNSW graph construction.
 *
 * <h2>Why this exists</h2>
 * When inserting a new node, we find its nearest neighbors and add bidirectional edges.
 * But which neighbors should we pick? The naive approach (closest M) creates "clumpy"
 * graphs where nodes in dense clusters only connect to nearby cluster members.
 * The heuristic approach creates a more navigable graph with "shortcut" edges.
 *
 * <h2>Simple vs. Heuristic selection</h2>
 * <ul>
 *   <li><b>Simple (Algorithm 3):</b> Pick the M closest neighbors. Fast but creates
 *       redundant edges — all M neighbors may cover the same region of space.</li>
 *   <li><b>Heuristic (Algorithm 4):</b> Pick neighbors that cover <em>different directions</em>
 *       from the query node. This creates a graph where every node can reach every region
 *       of the vector space in O(log N) hops. We use this one.</li>
 * </ul>
 *
 * <h2>The key check: Voronoi cell interpretation</h2>
 * For each candidate neighbor {@code e}, the heuristic checks:
 * <pre>   distance(e, query) &lt; distance(e, anyAlreadySelectedNeighbor)</pre>
 * Geometrically, this means {@code e} is in the Voronoi cell of {@code query} relative
 * to the already-selected neighbors. If {@code e} is closer to an existing neighbor
 * than to the query, it would be "redundant" — that direction is already covered.
 *
 * <p>Satisfies Requirement 1: neighbor selection for HNSW graph construction.</p>
 */
public class NeighborSelection {

    private final DistanceMetric distanceMetric;

    public NeighborSelection(DistanceMetric distanceMetric) {
        this.distanceMetric = distanceMetric;
    }

    /**
     * Heuristic neighbor selection (Algorithm 4 from Malkov & Yashunin).
     *
     * <p>Selects up to {@code maxConnections} neighbors from the candidate set,
     * preferring diversity over pure proximity.</p>
     *
     * <h3>Algorithm walkthrough</h3>
     * <ol>
     *   <li>Sort candidates by distance to {@code query} (closest first)</li>
     *   <li>For each candidate, check: is it closer to the query than to ANY
     *       already-selected neighbor?</li>
     *   <li>If yes → select it (it covers a new "direction" from the query)</li>
     *   <li>If no → discard it (redundant, too close to an existing selection)</li>
     *   <li>If we couldn't fill all M slots, backfill from discarded candidates
     *       ({@code keepPruned=true}). This prevents dead-end nodes with too few edges.</li>
     * </ol>
     *
     * <h3>Why keepPruned?</h3>
     * Without backfill, the heuristic can be too aggressive — a node might end up
     * with only 3 connections when M=16. That node becomes a "dead end" in the graph:
     * search paths that reach it have few options to continue. Backfilling from
     * discarded candidates ensures every node has close to M connections.
     *
     * @param queryVector    the vector of the node being inserted (or whose neighbors are being trimmed)
     * @param candidates     map of candidate node ID → candidate node
     * @param maxConnections maximum number of neighbors to select (M or Mmax0)
     * @param keepPruned     if true, backfill remaining slots from discarded candidates
     * @return ordered list of selected neighbor IDs (closest first)
     */
    public List<String> selectNeighborsHeuristic(
            float[] queryVector,
            Map<String, HnswNode> candidates,
            int maxConnections,
            boolean keepPruned
    ) {
        if (candidates.isEmpty()) {
            return Collections.emptyList();
        }

        // Sort candidates by distance to query (ascending = closest first).
        // This ordering ensures we consider the best candidates first.
        List<Map.Entry<String, Float>> sorted = new ArrayList<>();
        for (Map.Entry<String, HnswNode> entry : candidates.entrySet()) {
            float dist = distanceMetric.compute(queryVector, entry.getValue().getVector());
            sorted.add(Map.entry(entry.getKey(), dist));
        }
        sorted.sort(Comparator.comparingDouble(Map.Entry::getValue));

        List<String> selected = new ArrayList<>();           // R: result set
        List<Map.Entry<String, Float>> discarded = new ArrayList<>(); // Wd: pruned candidates

        for (Map.Entry<String, Float> candidate : sorted) {
            if (selected.size() >= maxConnections) {
                break;
            }

            String candidateId = candidate.getKey();
            float distToQuery = candidate.getValue();
            HnswNode candidateNode = candidates.get(candidateId);

            // THE KEY CHECK (Voronoi cell test):
            // Is this candidate closer to the query than to ALL already-selected neighbors?
            // If yes: it covers a new direction → select it.
            // If no: it's redundant (too close to an existing selection) → discard it.
            boolean isCloserToQuery = true;
            for (String selectedId : selected) {
                HnswNode selectedNode = candidates.get(selectedId);
                if (selectedNode != null) {
                    float distToSelected = distanceMetric.compute(
                            candidateNode.getVector(), selectedNode.getVector()
                    );
                    if (distToSelected < distToQuery) {
                        // Candidate is closer to an already-selected neighbor than to query.
                        // Selecting it would be redundant — that direction is already covered.
                        isCloserToQuery = false;
                        break;
                    }
                }
            }

            if (isCloserToQuery) {
                selected.add(candidateId);
            } else {
                discarded.add(candidate);
            }
        }

        // Backfill from discarded candidates if we couldn't fill M slots.
        // Without this, some nodes end up with very few connections, creating
        // "dead ends" that hurt search recall.
        if (keepPruned) {
            for (Map.Entry<String, Float> pruned : discarded) {
                if (selected.size() >= maxConnections) {
                    break;
                }
                selected.add(pruned.getKey());
            }
        }

        return selected;
    }

    /**
     * Simple neighbor selection (Algorithm 3): just pick the M closest.
     * Used for comparison/testing — the heuristic version is preferred for real use.
     */
    public List<String> selectNeighborsSimple(
            float[] queryVector,
            Map<String, HnswNode> candidates,
            int maxConnections
    ) {
        List<Map.Entry<String, Float>> sorted = new ArrayList<>();
        for (Map.Entry<String, HnswNode> entry : candidates.entrySet()) {
            float dist = distanceMetric.compute(queryVector, entry.getValue().getVector());
            sorted.add(Map.entry(entry.getKey(), dist));
        }
        sorted.sort(Comparator.comparingDouble(Map.Entry::getValue));

        List<String> result = new ArrayList<>();
        for (int i = 0; i < Math.min(maxConnections, sorted.size()); i++) {
            result.add(sorted.get(i).getKey());
        }
        return result;
    }
}
