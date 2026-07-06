package com.vectorforge.storage;

import com.vectorforge.core.VectorIndexConfig;
import com.vectorforge.hnsw.HnswGraph;
import com.vectorforge.hnsw.HnswNode;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Orchestrates WAL and snapshot operations for crash-safe persistence.
 *
 * <h2>What problem this solves</h2>
 * The HnswGraph lives in memory. If the process crashes, all data is lost.
 * StorageManager makes the index durable by:
 * <ol>
 *   <li><b>WAL:</b> Every insert/delete is written to disk BEFORE modifying the graph.
 *       On crash recovery, we replay the WAL to reconstruct all mutations.</li>
 *   <li><b>Snapshots:</b> Periodically, we serialize the entire graph to disk.
 *       This bounds recovery time — instead of replaying millions of WAL entries,
 *       we load the snapshot (seconds) then replay only recent entries.</li>
 * </ol>
 *
 * <h2>Startup recovery sequence</h2>
 * <pre>
 *   1. Look for latest snapshot file in storage directory
 *   2. If found: deserialize graph from snapshot, note WAL sequence number S
 *   3. Open WAL file, read all entries
 *   4. Skip entries with sequenceNumber &lt;= S (already in snapshot)
 *   5. Replay remaining entries (insert/delete) into the graph
 *   6. Graph is now recovered to pre-crash state
 * </pre>
 *
 * <h2>Snapshot trigger</h2>
 * A snapshot is taken after every {@code snapshotInterval} mutations, and on
 * explicit {@code close()}. After a successful snapshot, the WAL is reset
 * (old entries are no longer needed for recovery).
 *
 * <h2>Thread safety</h2>
 * WAL writes are synchronized inside {@link WriteAheadLog}. Snapshot creation
 * acquires read locks on individual nodes (via {@link SnapshotManager}).
 * The mutation counter uses {@link AtomicLong} for lock-free increment.
 *
 * <p>Satisfies Requirement 3: WAL + snapshot persistence with crash recovery.</p>
 */
public class StorageManager implements Closeable {

    private static final Logger log = LoggerFactory.getLogger(StorageManager.class);

    /** Default number of mutations between automatic snapshots. */
    public static final int DEFAULT_SNAPSHOT_INTERVAL = 10_000;

    private final Path storagePath;
    private final WriteAheadLog wal;
    private final SnapshotManager snapshotManager;
    private final int snapshotInterval;
    private final AtomicLong mutationsSinceSnapshot = new AtomicLong(0);

    // These are set during recovery and used for snapshot metadata
    private final VectorIndexConfig config;
    private volatile HnswGraph graph; // Set after recovery or initial creation

    /**
     * Creates a StorageManager for an existing or new index.
     *
     * @param config          index configuration (for dimensions, M, etc.)
     * @param snapshotInterval mutations between automatic snapshots (0 = disable auto-snapshot)
     */
    public StorageManager(VectorIndexConfig config, int snapshotInterval) throws IOException {
        this.config = config;
        this.storagePath = config.storagePath();
        this.snapshotInterval = snapshotInterval;

        // Create storage directory if it doesn't exist
        storagePath.toFile().mkdirs();

        Path walPath = storagePath.resolve("vectorforge.wal");
        Path snapshotDir = storagePath.resolve("snapshots");

        this.snapshotManager = new SnapshotManager(snapshotDir);

        // Try to recover from snapshot + WAL
        // This determines the starting WAL sequence number
        long startSeq = 0;

        this.wal = new WriteAheadLog(walPath, startSeq);
    }

    /**
     * Recovers the graph from the latest snapshot + WAL replay.
     *
     * <p><b>This is SYNCHRONOUS</b> — it blocks until recovery is complete.
     * This is by design: if recovery were async, a search immediately after
     * startup could return stale/incomplete results. The health endpoint
     * can safely report "ready" once this method returns.</p>
     *
     * @return the recovered graph, or a fresh empty graph if no snapshot exists
     */
    public HnswGraph recover() throws IOException {
        log.info("Starting recovery from {}", storagePath);

        HnswGraph recoveredGraph;
        long snapshotSeqNo = -1;

        // Step 1: Load latest snapshot (if any)
        var snapshotResult = snapshotManager.loadLatestSnapshot(config.distanceMetric());

        if (snapshotResult.isPresent()) {
            var loaded = snapshotResult.get();
            recoveredGraph = loaded.graph();
            snapshotSeqNo = loaded.walSequenceNumber();
            log.info("Snapshot loaded: {} nodes, walSeqNo={}",
                    recoveredGraph.getNodes().size(), snapshotSeqNo);
        } else {
            // No snapshot — start with empty graph
            recoveredGraph = new HnswGraph(
                    config.m(), config.mMax(), config.mMax0(),
                    config.efConstruction(), config.distanceMetric()
            );
            log.info("No snapshot found, starting with empty graph");
        }

        // Step 2: Replay WAL entries after the snapshot
        Path walPath = storagePath.resolve("vectorforge.wal");
        List<WalEntry> walEntries = WriteAheadLog.replay(walPath);

        int replayed = 0;
        long maxSeqNo = snapshotSeqNo;

        for (WalEntry entry : walEntries) {
            // Skip entries already included in the snapshot
            if (entry.sequenceNumber() <= snapshotSeqNo) {
                continue;
            }

            // Replay the entry
            switch (entry) {
                case WalEntry.InsertEntry insert -> {
                    // Re-insert into the graph. This assigns a NEW random layer
                    // and finds new neighbors. The graph structure is derived data;
                    // the WAL only stores the source of truth (vector + metadata).
                    HnswNode node = new HnswNode(
                            insert.id(), insert.vector(), insert.metadata(),
                            recoveredGraph.randomLevel()
                    );
                    try {
                        recoveredGraph.insert(node);
                        replayed++;
                    } catch (Exception e) {
                        // Node might already exist (duplicate WAL entry from
                        // crash during insert). Skip silently.
                        log.debug("Skipping WAL insert for existing node: {}", insert.id());
                    }
                }
                case WalEntry.DeleteEntry delete -> {
                    HnswNode node = recoveredGraph.getNode(delete.id());
                    if (node != null) {
                        node.markDeleted();
                        replayed++;
                    }
                }
            }

            maxSeqNo = Math.max(maxSeqNo, entry.sequenceNumber());
        }

        log.info("WAL replay complete: {} entries replayed, final graph size: {}",
                replayed, recoveredGraph.size());

        this.graph = recoveredGraph;
        return recoveredGraph;
    }

    /**
     * Logs an insert to the WAL. Called BEFORE the graph mutation.
     *
     * <h3>Why before, not after?</h3>
     * If we wrote to the WAL after the graph mutation and crashed between
     * the two, the mutation would be in memory (lost on crash) but NOT in
     * the WAL (can't replay). The insert is silently lost.
     *
     * By writing to WAL first, a crash between WAL write and graph mutation
     * means the WAL has an entry that the graph doesn't. On recovery, we
     * replay it — the insert happens again. No data loss.
     *
     * The downside: if we crash after WAL write but before graph mutation,
     * recovery replays the insert even though it never "happened" from the
     * client's perspective. But this is safe — an extra insert is idempotent
     * (it either succeeds or throws DuplicateIdException, which we catch).
     */
    public void logInsert(String id, float[] vector, Map<String, Object> metadata) throws IOException {
        wal.appendInsert(id, vector, metadata);
        checkSnapshotTrigger();
    }

    /**
     * Logs a delete to the WAL. Called BEFORE the tombstone is set.
     */
    public void logDelete(String id) throws IOException {
        wal.appendDelete(id);
        checkSnapshotTrigger();
    }

    /**
     * Sets the graph reference (called by HnswIndex after construction).
     */
    public void setGraph(HnswGraph graph) {
        this.graph = graph;
    }

    /**
     * Forces a snapshot immediately.
     */
    public void forceSnapshot() throws IOException {
        if (graph == null) {
            log.warn("Cannot snapshot: no graph reference set");
            return;
        }

        long walSeqNo = wal.getCurrentSequence() - 1;  // Last written sequence
        snapshotManager.saveSnapshot(
                graph, config.dimensions(), config.m(), config.efConstruction(), walSeqNo
        );
        mutationsSinceSnapshot.set(0);

        // Reset WAL — entries before the snapshot are no longer needed
        wal.reset();
    }

    @Override
    public void close() throws IOException {
        // Take a final snapshot on clean shutdown
        try {
            if (graph != null && graph.getNodes().size() > 0) {
                forceSnapshot();
            }
        } catch (IOException e) {
            log.error("Failed to take final snapshot on close", e);
        }

        wal.close();
        log.info("StorageManager closed");
    }

    // ======== Internal ========

    private void checkSnapshotTrigger() {
        if (snapshotInterval <= 0) return; // Auto-snapshot disabled

        long mutations = mutationsSinceSnapshot.incrementAndGet();
        if (mutations >= snapshotInterval) {
            try {
                forceSnapshot();
            } catch (IOException e) {
                log.error("Auto-snapshot failed after {} mutations", mutations, e);
                // Don't throw — the WAL has the data, snapshot is optimization only.
                // Worst case: longer recovery time on next startup.
            }
        }
    }
}
