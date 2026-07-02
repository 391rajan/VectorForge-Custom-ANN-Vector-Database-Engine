package com.vectorforge.storage;

import java.util.Map;

/**
 * Represents a single entry in the Write-Ahead Log (WAL).
 *
 * <h2>Why a sealed interface?</h2>
 * Java 21's sealed types give us exhaustive pattern matching:
 * when we add a new WAL entry type (e.g., UpdateEntry), the compiler
 * forces us to handle it everywhere — in serialization, deserialization,
 * and replay. This prevents the "forgot to handle the new case" bug class.
 *
 * <h2>What goes in the WAL vs. what doesn't</h2>
 * Only MUTATIONS go in the WAL: insert and delete. Searches are read-only
 * and don't need logging. The WAL captures the minimum information needed
 * to replay the mutation — for insert, that's the vector data and metadata;
 * for delete, just the ID.
 *
 * <p>Satisfies Requirement 3: WAL entries for every insert/delete.</p>
 */
public sealed interface WalEntry {

    /** The WAL sequence number for this entry (assigned by the WAL writer). */
    long sequenceNumber();

    /**
     * An insert operation. Contains everything needed to reconstruct the vector.
     *
     * <p>Note: we do NOT store the HNSW layer assignment or neighbor connections.
     * On replay, the vector is re-inserted into the graph, which assigns a new
     * random layer and finds new neighbors. This is correct because the graph
     * structure is derived data — only the raw vectors + metadata are the
     * "source of truth."</p>
     */
    record InsertEntry(
            long sequenceNumber,
            long timestamp,
            String id,
            float[] vector,
            Map<String, Object> metadata
    ) implements WalEntry {}

    /**
     * A delete operation. Only the ID is needed — we mark it as deleted on replay.
     */
    record DeleteEntry(
            long sequenceNumber,
            long timestamp,
            String id
    ) implements WalEntry {}
}
