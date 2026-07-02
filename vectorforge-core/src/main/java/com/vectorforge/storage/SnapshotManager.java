package com.vectorforge.storage;

import com.vectorforge.distance.DistanceMetric;
import com.vectorforge.hnsw.HnswGraph;
import com.vectorforge.hnsw.HnswNode;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.*;
import java.nio.file.Path;
import java.util.*;
import java.util.zip.CRC32;

/**
 * Serializes and deserializes complete HNSW graph snapshots.
 *
 * <h2>What problem this solves</h2>
 * Without snapshots, crash recovery must replay the ENTIRE WAL from the very first
 * insert. After millions of inserts, this takes minutes. Snapshots capture the full
 * graph state at a point in time. On recovery, we load the latest snapshot (seconds)
 * then replay only the WAL entries since that snapshot (a handful).
 *
 * <h2>Why snapshots include the graph structure (not just vectors)</h2>
 * A snapshot that stored only vectors would require re-inserting every vector into
 * a fresh HNSW graph on load — which means re-running all the distance computations
 * and neighbor selections. For 1M vectors at 768 dimensions, that's ~30 minutes.
 * By storing the full graph structure (connections at every layer), we load in seconds.
 *
 * <h2>Snapshot file format</h2>
 * <pre>
 * ┌──────────────────────────────────────────────────────────────┐
 * │ HEADER (fixed)                                               │
 * │   [4 bytes] Magic: 0x56464F52 ("VFOR")                       │
 * │   [4 bytes] Format version (int, currently 1)                │
 * │   [4 bytes] Vector dimensions (int)                          │
 * │   [4 bytes] M parameter (int)                                │
 * │   [4 bytes] efConstruction (int)                             │
 * │   [4 bytes] Node count (int)                                 │
 * │   [4 bytes] Max level of graph (int)                         │
 * │   [variable] Entry point ID (length-prefixed UTF-8)          │
 * │   [8 bytes] WAL sequence number (long)                       │
 * ├──────────────────────────────────────────────────────────────┤
 * │ NODE DATA (repeated for each node)                           │
 * │   [variable] Node ID (length-prefixed UTF-8)                 │
 * │   [4 bytes] Max layer of this node (int)                     │
 * │   [1 byte]  Deleted flag (0x00 or 0x01)                      │
 * │   [variable] Vector data (dim * 4 bytes floats)              │
 * │   [variable] Metadata (same format as WAL)                   │
 * │   For each layer 0..maxLayer:                                │
 * │     [4 bytes] Neighbor count (int)                           │
 * │     For each neighbor:                                       │
 * │       [variable] Neighbor ID (length-prefixed UTF-8)         │
 * ├──────────────────────────────────────────────────────────────┤
 * │ FOOTER                                                       │
 * │   [4 bytes] CRC32 of everything above                        │
 * └──────────────────────────────────────────────────────────────┘
 * </pre>
 *
 * <p>Satisfies Requirement 3: periodic full-graph snapshots with custom binary format.</p>
 */
public class SnapshotManager {

    private static final Logger log = LoggerFactory.getLogger(SnapshotManager.class);

    private final Path snapshotDir;

    public SnapshotManager(Path snapshotDir) {
        this.snapshotDir = snapshotDir;
        snapshotDir.toFile().mkdirs();
    }

    /**
     * Saves a complete graph snapshot to disk.
     *
     * @param graph          the HNSW graph to snapshot
     * @param config         index configuration (for dimension, M, ef params)
     * @param walSequenceNo  the WAL sequence number up to which this snapshot is current
     * @return path to the created snapshot file
     */
    public Path saveSnapshot(HnswGraph graph, int dimensions, int m, int efConstruction,
                             long walSequenceNo) throws IOException {

        String filename = String.format("snapshot_%d_%d.vfsnap",
                System.currentTimeMillis(), walSequenceNo);
        Path snapshotPath = snapshotDir.resolve(filename);

        try (FileOutputStream fos = new FileOutputStream(snapshotPath.toFile());
             BufferedOutputStream bos = new BufferedOutputStream(fos);
             DataOutputStream dos = new DataOutputStream(bos)) {

            CRC32 crc = new CRC32();
            CrcDataOutputStream crcDos = new CrcDataOutputStream(dos, crc);

            // ---- Header ----
            crcDos.writeInt(BinaryCodec.SNAPSHOT_MAGIC);
            crcDos.writeInt(BinaryCodec.SNAPSHOT_VERSION);
            crcDos.writeInt(dimensions);
            crcDos.writeInt(m);
            crcDos.writeInt(efConstruction);

            Map<String, HnswNode> nodes = graph.getNodes();
            crcDos.writeInt(nodes.size());
            crcDos.writeInt(graph.getMaxLevel());

            // Entry point ID
            HnswNode entryPoint = graph.getEntryPoint();
            if (entryPoint != null) {
                crcDos.writeString(entryPoint.getId());
            } else {
                crcDos.writeString("");
            }

            crcDos.writeLong(walSequenceNo);

            // ---- Node data ----
            for (HnswNode node : nodes.values()) {
                // Node ID
                crcDos.writeString(node.getId());

                // Max layer
                crcDos.writeInt(node.getMaxLayer());

                // Deleted flag
                crcDos.writeByte(node.isDeleted() ? 0x01 : 0x00);

                // Vector data (no dimension prefix — it's in the header)
                float[] vec = node.getVector();
                for (float v : vec) {
                    crcDos.writeFloat(v);
                }

                // Metadata
                crcDos.writeMetadata(node.getMetadata());

                // Connections per layer
                // Read under the node's read lock for consistency
                node.getLock().readLock().lock();
                try {
                    for (int layer = 0; layer <= node.getMaxLayer(); layer++) {
                        List<String> connections = node.getConnections(layer);
                        crcDos.writeInt(connections.size());
                        for (String neighborId : connections) {
                            crcDos.writeString(neighborId);
                        }
                    }
                } finally {
                    node.getLock().readLock().unlock();
                }
            }

            // ---- Footer: CRC32 ----
            dos.flush();
            dos.writeInt((int) crc.getValue());
        }

        log.info("Snapshot saved: {} ({} nodes, walSeqNo={})",
                snapshotPath.getFileName(), graph.getNodes().size(), walSequenceNo);
        return snapshotPath;
    }

    /**
     * Loads a graph from the latest snapshot file.
     *
     * @return loaded result containing the graph and WAL sequence number,
     *         or empty if no snapshot exists
     */
    public Optional<SnapshotLoadResult> loadLatestSnapshot(DistanceMetric distanceMetric)
            throws IOException {
        Path latest = findLatestSnapshot();
        if (latest == null) {
            log.info("No snapshot found in {}", snapshotDir);
            return Optional.empty();
        }

        return Optional.of(loadSnapshot(latest, distanceMetric));
    }

    /**
     * Loads a specific snapshot file.
     */
    public SnapshotLoadResult loadSnapshot(Path snapshotPath, DistanceMetric distanceMetric)
            throws IOException {

        log.info("Loading snapshot from {}", snapshotPath);

        // Read entire file to verify CRC before parsing
        byte[] fileBytes;
        try (FileInputStream fis = new FileInputStream(snapshotPath.toFile())) {
            fileBytes = fis.readAllBytes();
        }

        // Verify CRC (last 4 bytes)
        if (fileBytes.length < 4) {
            throw new IOException("Snapshot file too small: " + snapshotPath);
        }

        byte[] data = Arrays.copyOfRange(fileBytes, 0, fileBytes.length - 4);
        int storedCrc = java.nio.ByteBuffer.wrap(fileBytes, fileBytes.length - 4, 4).getInt();

        CRC32 crc = new CRC32();
        crc.update(data);
        int computedCrc = (int) crc.getValue();

        if (storedCrc != computedCrc) {
            throw new IOException("Snapshot CRC mismatch — file is corrupted: " + snapshotPath);
        }

        // Parse validated data
        try (DataInputStream dis = new DataInputStream(new ByteArrayInputStream(data))) {
            // Header
            int magic = dis.readInt();
            if (magic != BinaryCodec.SNAPSHOT_MAGIC) {
                throw new IOException("Invalid snapshot magic: 0x" + Integer.toHexString(magic));
            }

            int version = dis.readInt();
            if (version != BinaryCodec.SNAPSHOT_VERSION) {
                throw new IOException("Unsupported snapshot version: " + version);
            }

            int dimensions = dis.readInt();
            int m = dis.readInt();
            int efConstruction = dis.readInt();
            int nodeCount = dis.readInt();
            int maxLevel = dis.readInt();
            String entryPointId = BinaryCodec.readString(dis);
            long walSequenceNo = dis.readLong();

            // Reconstruct graph
            // We use a temporary mMax0 = 2*m. The exact values will be set
            // from the VectorIndexConfig by StorageManager.
            HnswGraph graph = new HnswGraph(m, m, 2 * m, efConstruction, distanceMetric);

            // Read nodes
            for (int i = 0; i < nodeCount; i++) {
                String id = BinaryCodec.readString(dis);
                int nodeMaxLayer = dis.readInt();
                boolean deleted = dis.readByte() == 0x01;

                // Vector
                float[] vector = new float[dimensions];
                for (int d = 0; d < dimensions; d++) {
                    vector[d] = dis.readFloat();
                }

                // Metadata
                Map<String, Object> metadata = BinaryCodec.readMetadata(dis);

                // Create node and add directly (skip HNSW insert logic)
                HnswNode node = new HnswNode(id, vector, metadata, nodeMaxLayer);
                if (deleted) {
                    node.markDeleted();
                }

                // Read connections per layer
                for (int layer = 0; layer <= nodeMaxLayer; layer++) {
                    int neighborCount = dis.readInt();
                    List<String> neighbors = new ArrayList<>(neighborCount);
                    for (int n = 0; n < neighborCount; n++) {
                        neighbors.add(BinaryCodec.readString(dis));
                    }
                    node.setConnections(layer, neighbors);
                }

                graph.addNodeDirect(node);
            }

            // Set entry point
            if (!entryPointId.isEmpty()) {
                HnswNode ep = graph.getNode(entryPointId);
                if (ep != null) {
                    graph.setEntryPoint(ep, maxLevel);
                }
            }

            log.info("Snapshot loaded: {} nodes, maxLevel={}, walSeqNo={}",
                    nodeCount, maxLevel, walSequenceNo);

            return new SnapshotLoadResult(graph, walSequenceNo, dimensions, m, efConstruction);
        }
    }

    /**
     * Finds the latest snapshot file in the snapshot directory.
     * Snapshots are named with timestamps, so lexicographic sort gives chronological order.
     */
    private Path findLatestSnapshot() {
        File[] files = snapshotDir.toFile().listFiles(
                (dir, name) -> name.endsWith(".vfsnap")
        );

        if (files == null || files.length == 0) {
            return null;
        }

        Arrays.sort(files, Comparator.comparing(File::getName));
        return files[files.length - 1].toPath(); // Latest by name (timestamp-sorted)
    }

    /**
     * Result of loading a snapshot.
     */
    public record SnapshotLoadResult(
            HnswGraph graph,
            long walSequenceNumber,
            int dimensions,
            int m,
            int efConstruction
    ) {}

    // ======================================================================
    //  CRC-tracking DataOutputStream wrapper
    // ======================================================================

    /**
     * Wraps a DataOutputStream to update a CRC32 as data is written.
     * This avoids writing to a byte array first just to compute the CRC —
     * we compute it on-the-fly during the single write pass.
     */
    private static class CrcDataOutputStream {
        private final DataOutputStream dos;
        private final CRC32 crc;

        CrcDataOutputStream(DataOutputStream dos, CRC32 crc) {
            this.dos = dos;
            this.crc = crc;
        }

        void writeInt(int v) throws IOException {
            byte[] buf = new byte[4];
            buf[0] = (byte) (v >>> 24);
            buf[1] = (byte) (v >>> 16);
            buf[2] = (byte) (v >>> 8);
            buf[3] = (byte) v;
            dos.write(buf);
            crc.update(buf);
        }

        void writeLong(long v) throws IOException {
            byte[] buf = new byte[8];
            buf[0] = (byte) (v >>> 56);
            buf[1] = (byte) (v >>> 48);
            buf[2] = (byte) (v >>> 40);
            buf[3] = (byte) (v >>> 32);
            buf[4] = (byte) (v >>> 24);
            buf[5] = (byte) (v >>> 16);
            buf[6] = (byte) (v >>> 8);
            buf[7] = (byte) v;
            dos.write(buf);
            crc.update(buf);
        }

        void writeFloat(float v) throws IOException {
            writeInt(Float.floatToIntBits(v));
        }

        void writeByte(int v) throws IOException {
            dos.writeByte(v);
            crc.update(v);
        }

        void writeString(String s) throws IOException {
            byte[] bytes = s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
            writeInt(bytes.length);
            dos.write(bytes);
            crc.update(bytes);
        }

        void writeMetadata(Map<String, Object> metadata) throws IOException {
            // Use a buffer to capture metadata bytes for CRC
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            DataOutputStream metaDos = new DataOutputStream(baos);
            BinaryCodec.writeMetadata(metaDos, metadata);
            metaDos.flush();
            byte[] metaBytes = baos.toByteArray();
            dos.write(metaBytes);
            crc.update(metaBytes);
        }
    }
}
