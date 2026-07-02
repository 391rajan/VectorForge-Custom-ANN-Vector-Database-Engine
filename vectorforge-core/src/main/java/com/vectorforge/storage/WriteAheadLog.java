package com.vectorforge.storage;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Write-Ahead Log for crash recovery.
 *
 * <h2>What problem this solves</h2>
 * Without a WAL, a crash after an insert means the data is lost. The in-memory
 * HNSW graph is gone. With a WAL, every mutation is written to disk BEFORE it's
 * applied to the graph. On crash recovery, we replay the WAL to reconstruct
 * the graph to its pre-crash state.
 *
 * <h2>File format</h2>
 * The WAL file is a sequence of length-prefixed entries:
 * <pre>
 *   [4 bytes] entry length (int, NOT including this 4-byte prefix)
 *   [N bytes] entry data (serialized by BinaryCodec, including CRC32)
 *   [4 bytes] entry length
 *   [N bytes] entry data
 *   ...
 * </pre>
 *
 * Length-prefixing lets us skip entries without deserializing them (for fast
 * forward to a sequence number) and detect truncated entries (length says 500
 * bytes but only 300 remain → partial write, discard).
 *
 * <h2>Durability guarantees</h2>
 * Every write is followed by {@code fsync()} (via {@code FileChannel.force(true)}).
 * Without fsync, the OS may buffer writes in its page cache — a crash would lose
 * buffered entries. fsync forces the OS to flush to physical storage.
 *
 * <h3>Why not batch syncs?</h3>
 * Batching (sync every N entries or every K milliseconds) would be faster but
 * risks losing the last batch on crash. For a correctness-first v1, we sync
 * every entry. Typical fsync latency on SSD: ~0.5-1ms. Throughput: ~1000-2000
 * inserts/sec. For higher throughput, a v2 could use group commit.
 *
 * <h2>Thread safety</h2>
 * {@code append()} is synchronized on the WAL instance. This serializes writes
 * but WAL writes are tiny (< 1ms each), so this isn't the bottleneck — the
 * HNSW graph insert (distance computations) is orders of magnitude slower.
 *
 * <p>Satisfies Requirement 3: WAL for every insert/delete, replayable on crash recovery.</p>
 */
public class WriteAheadLog implements Closeable {

    private static final Logger log = LoggerFactory.getLogger(WriteAheadLog.class);

    private final Path walPath;
    private FileChannel channel;
    private final AtomicLong sequenceCounter;
    private volatile boolean closed = false;

    /**
     * Opens or creates a WAL file.
     *
     * @param walPath       path to the WAL file
     * @param startSequence initial sequence number (typically lastSnapshotSeqNo + 1)
     */
    public WriteAheadLog(Path walPath, long startSequence) throws IOException {
        this.walPath = walPath;
        this.sequenceCounter = new AtomicLong(startSequence);

        // CREATE if not exists, APPEND if it does.
        // DSYNC: every write is flushed to storage before returning.
        // This is equivalent to write + fsync but potentially faster on some
        // filesystems because the OS can optimize for the DSYNC open mode.
        this.channel = FileChannel.open(walPath,
                StandardOpenOption.CREATE,
                StandardOpenOption.WRITE,
                StandardOpenOption.APPEND,
                StandardOpenOption.DSYNC  // Guarantees durability without explicit fsync
        );

        log.info("WAL opened at {} with start sequence {}", walPath, startSequence);
    }

    /**
     * Appends an insert entry to the WAL.
     *
     * @return the assigned sequence number
     */
    public synchronized long appendInsert(String id, float[] vector, Map<String, Object> metadata) throws IOException {
        ensureOpen();
        long seqNo = sequenceCounter.getAndIncrement();

        WalEntry.InsertEntry entry = new WalEntry.InsertEntry(
                seqNo, System.currentTimeMillis(), id, vector, metadata
        );

        writeEntry(entry);
        return seqNo;
    }

    /**
     * Appends a delete entry to the WAL.
     *
     * @return the assigned sequence number
     */
    public synchronized long appendDelete(String id) throws IOException {
        ensureOpen();
        long seqNo = sequenceCounter.getAndIncrement();

        WalEntry.DeleteEntry entry = new WalEntry.DeleteEntry(
                seqNo, System.currentTimeMillis(), id
        );

        writeEntry(entry);
        return seqNo;
    }

    /**
     * Replays all valid WAL entries from the file.
     *
     * <h3>Crash recovery behavior</h3>
     * Reads entries sequentially. If an entry's CRC check fails or the entry
     * is truncated (declared length > remaining bytes), replay stops at that
     * point. All entries before the corruption are valid and returned.
     *
     * <h3>Why we don't throw on corruption</h3>
     * A corrupted last entry is expected after a crash — the process died
     * mid-write. The CRC check catches this. All preceding entries have valid
     * CRCs, so they were fully written before the crash.
     *
     * @param walPath path to the WAL file
     * @return list of valid entries in order
     */
    public static List<WalEntry> replay(Path walPath) throws IOException {
        List<WalEntry> entries = new ArrayList<>();

        if (!walPath.toFile().exists()) {
            return entries;
        }

        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(walPath.toFile())))) {

            while (dis.available() > 0) {
                // Read entry length prefix
                int entryLength;
                try {
                    entryLength = dis.readInt();
                } catch (EOFException e) {
                    // Truncated length prefix — crash during write
                    log.warn("WAL truncated at entry length prefix, stopping replay");
                    break;
                }

                // Sanity check: entry length should be positive and reasonable
                if (entryLength <= 0 || entryLength > 100_000_000) { // 100MB max per entry
                    log.warn("WAL entry has invalid length {}, stopping replay", entryLength);
                    break;
                }

                // Read entry data
                byte[] entryData = new byte[entryLength];
                int bytesRead;
                try {
                    bytesRead = dis.read(entryData);
                } catch (EOFException e) {
                    // Truncated entry data — crash during write
                    log.warn("WAL entry truncated (expected {} bytes), stopping replay", entryLength);
                    break;
                }

                if (bytesRead < entryLength) {
                    log.warn("WAL entry truncated (expected {} bytes, got {}), stopping replay",
                            entryLength, bytesRead);
                    break;
                }

                // Deserialize and validate CRC
                Optional<WalEntry> entry = BinaryCodec.deserializeWalEntry(entryData);
                if (entry.isEmpty()) {
                    log.warn("WAL entry failed CRC check at offset, stopping replay");
                    break;
                }

                entries.add(entry.get());
            }
        }

        log.info("WAL replay complete: {} entries recovered from {}", entries.size(), walPath);
        return entries;
    }

    /**
     * Returns the current sequence number (the next number that will be assigned).
     */
    public long getCurrentSequence() {
        return sequenceCounter.get();
    }

    @Override
    public synchronized void close() throws IOException {
        if (closed) return;
        closed = true;
        if (channel != null && channel.isOpen()) {
            channel.close();
        }
        log.info("WAL closed at sequence {}", sequenceCounter.get());
    }

    /** Deletes the WAL file. Used after a successful snapshot (WAL can be reset). */
    public void reset() throws IOException {
        close();
        walPath.toFile().delete();
        // Reopen for new writes
        this.channel = FileChannel.open(walPath,
                StandardOpenOption.CREATE,
                StandardOpenOption.WRITE,
                StandardOpenOption.APPEND,
                StandardOpenOption.DSYNC
        );
        this.closed = false;
        log.info("WAL reset (file deleted and reopened)");
    }

    // ======== Internal ========

    private void writeEntry(WalEntry entry) throws IOException {
        byte[] serialized = BinaryCodec.serializeWalEntry(entry);

        // Write as: [4-byte length prefix] [entry bytes]
        ByteBuffer buffer = ByteBuffer.allocate(4 + serialized.length);
        buffer.putInt(serialized.length);
        buffer.put(serialized);
        buffer.flip();

        // Single write call for atomicity — the length prefix and data
        // go to the OS in one syscall, minimizing the window for partial writes.
        channel.write(buffer);

        // Note: we opened the channel with DSYNC, so this write is durable
        // without an explicit fsync/force call. The OS guarantees the data
        // reached physical storage before write() returns.
    }

    private void ensureOpen() throws IOException {
        if (closed) {
            throw new IOException("WAL is closed");
        }
    }
}
