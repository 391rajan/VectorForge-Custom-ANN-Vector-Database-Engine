package com.vectorforge.storage;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.CRC32;

/**
 * Custom binary codec for WAL entries and snapshot data.
 *
 * <h2>Why NOT Java Serializable?</h2>
 * Requirement 3 explicitly forbids it, and for good reasons:
 * <ul>
 *   <li><b>Size:</b> Java serialization adds class descriptors, version UIDs, and
 *       type metadata per object. A 768-dim float vector that should be 3,072 bytes
 *       bloats to ~3,200+ bytes. Over millions of vectors, this waste is significant.</li>
 *   <li><b>Versioning:</b> Java serialization ties format to class structure. Renaming
 *       a field or moving a class breaks deserialization. Our binary format has an
 *       explicit version number — we can evolve it without breaking old data.</li>
 *   <li><b>Security:</b> Java deserialization is a well-known attack vector (gadget chains).
 *       Our codec only reads primitive types it explicitly expects.</li>
 * </ul>
 *
 * <h2>Byte order</h2>
 * All multi-byte values are BIG-ENDIAN (Java's native byte order for DataOutputStream).
 * This is consistent across platforms and matches network byte order.
 *
 * <h2>Metadata value type tags</h2>
 * <pre>
 *   0x01 = String
 *   0x02 = Long
 *   0x03 = Double
 *   0x04 = Boolean
 *   0x05 = List&lt;String&gt;
 * </pre>
 *
 * <p>Satisfies Requirement 3: custom compact binary format.</p>
 */
public class BinaryCodec {

    // Metadata value type tags
    public static final byte TYPE_STRING = 0x01;
    public static final byte TYPE_LONG = 0x02;
    public static final byte TYPE_DOUBLE = 0x03;
    public static final byte TYPE_BOOLEAN = 0x04;
    public static final byte TYPE_STRING_LIST = 0x05;

    // WAL entry type tags
    public static final byte WAL_INSERT = 0x01;
    public static final byte WAL_DELETE = 0x02;

    // Snapshot magic number: "VFOR" in ASCII
    public static final int SNAPSHOT_MAGIC = 0x56464F52;
    public static final int SNAPSHOT_VERSION = 1;

    private BinaryCodec() {} // Utility class, no instantiation

    // ======================================================================
    //  WAL Entry Serialization
    // ======================================================================

    /**
     * Serializes a WAL entry to bytes with a CRC32 checksum.
     *
     * <h3>Binary layout (InsertEntry)</h3>
     * <pre>
     * ┌──────────────┬─────────────────────────────────────────┐
     * │ Byte 0       │ Entry type: 0x01 (INSERT)               │
     * │ Bytes 1-8    │ Sequence number (long)                   │
     * │ Bytes 9-16   │ Timestamp (long, epoch millis)           │
     * │ Bytes 17-20  │ ID length in bytes (int)                 │
     * │ Bytes 21-N   │ ID (UTF-8 bytes)                        │
     * │ Next 4 bytes │ Vector dimension (int)                   │
     * │ Next D*4     │ Vector data (D floats, big-endian)       │
     * │ Next 4 bytes │ Metadata entry count (int)               │
     * │ Repeated     │ Metadata entries (see writeMetadata)     │
     * │ Last 4 bytes │ CRC32 of all preceding bytes             │
     * └──────────────┴─────────────────────────────────────────┘
     * </pre>
     *
     * <h3>Binary layout (DeleteEntry)</h3>
     * <pre>
     * ┌──────────────┬─────────────────────────────────────────┐
     * │ Byte 0       │ Entry type: 0x02 (DELETE)               │
     * │ Bytes 1-8    │ Sequence number (long)                   │
     * │ Bytes 9-16   │ Timestamp (long, epoch millis)           │
     * │ Bytes 17-20  │ ID length in bytes (int)                 │
     * │ Bytes 21-N   │ ID (UTF-8 bytes)                        │
     * │ Last 4 bytes │ CRC32 of all preceding bytes             │
     * └──────────────┴─────────────────────────────────────────┘
     * </pre>
     */
    public static byte[] serializeWalEntry(WalEntry entry) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        DataOutputStream dos = new DataOutputStream(baos);

        switch (entry) {
            case WalEntry.InsertEntry insert -> {
                dos.writeByte(WAL_INSERT);
                dos.writeLong(insert.sequenceNumber());
                dos.writeLong(insert.timestamp());
                writeString(dos, insert.id());
                writeVector(dos, insert.vector());
                writeMetadata(dos, insert.metadata());
            }
            case WalEntry.DeleteEntry delete -> {
                dos.writeByte(WAL_DELETE);
                dos.writeLong(delete.sequenceNumber());
                dos.writeLong(delete.timestamp());
                writeString(dos, delete.id());
            }
        }

        dos.flush();
        byte[] data = baos.toByteArray();

        // Append CRC32 checksum of the data
        // WHY CRC32: Detects partial writes from crashes. If power fails mid-write,
        // the CRC won't match and we know to discard this entry during replay.
        CRC32 crc = new CRC32();
        crc.update(data);
        int checksum = (int) crc.getValue();

        ByteBuffer result = ByteBuffer.allocate(data.length + 4);
        result.put(data);
        result.putInt(checksum);
        return result.array();
    }

    /**
     * Deserializes a WAL entry from a byte array (including CRC32 verification).
     *
     * @return the deserialized entry, or empty if CRC check fails (corrupted/partial write)
     */
    public static Optional<WalEntry> deserializeWalEntry(byte[] raw) throws IOException {
        if (raw.length < 5) { // minimum: 1 byte type + 4 bytes CRC
            return Optional.empty();
        }

        // Split data and checksum
        byte[] data = Arrays.copyOfRange(raw, 0, raw.length - 4);
        int storedChecksum = ByteBuffer.wrap(raw, raw.length - 4, 4).getInt();

        // Verify CRC32
        CRC32 crc = new CRC32();
        crc.update(data);
        int computedChecksum = (int) crc.getValue();

        if (storedChecksum != computedChecksum) {
            return Optional.empty(); // Corrupted or partial write
        }

        // Parse the validated data
        DataInputStream dis = new DataInputStream(new ByteArrayInputStream(data));
        byte type = dis.readByte();

        return switch (type) {
            case WAL_INSERT -> {
                long seqNo = dis.readLong();
                long timestamp = dis.readLong();
                String id = readString(dis);
                float[] vector = readVector(dis);
                Map<String, Object> metadata = readMetadata(dis);
                yield Optional.of(new WalEntry.InsertEntry(seqNo, timestamp, id, vector, metadata));
            }
            case WAL_DELETE -> {
                long seqNo = dis.readLong();
                long timestamp = dis.readLong();
                String id = readString(dis);
                yield Optional.of(new WalEntry.DeleteEntry(seqNo, timestamp, id));
            }
            default -> Optional.empty(); // Unknown type — skip
        };
    }

    // ======================================================================
    //  Primitive Write Helpers
    // ======================================================================

    /** Writes a UTF-8 string as: [4-byte length] [UTF-8 bytes] */
    public static void writeString(DataOutputStream dos, String s) throws IOException {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        dos.writeInt(bytes.length);
        dos.write(bytes);
    }

    /** Reads a UTF-8 string: [4-byte length] [UTF-8 bytes] */
    public static String readString(DataInputStream dis) throws IOException {
        int len = dis.readInt();
        byte[] bytes = new byte[len];
        dis.readFully(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    /** Writes a float vector as: [4-byte dimension] [D * 4-byte floats] */
    public static void writeVector(DataOutputStream dos, float[] vector) throws IOException {
        dos.writeInt(vector.length);
        for (float v : vector) {
            dos.writeFloat(v);
        }
    }

    /** Reads a float vector: [4-byte dimension] [D * 4-byte floats] */
    public static float[] readVector(DataInputStream dis) throws IOException {
        int dim = dis.readInt();
        float[] vector = new float[dim];
        for (int i = 0; i < dim; i++) {
            vector[i] = dis.readFloat();
        }
        return vector;
    }

    // ======================================================================
    //  Metadata Serialization
    // ======================================================================

    /**
     * Writes metadata as:
     * <pre>
     *   [4 bytes] entry count
     *   For each entry:
     *     [4 bytes] key length
     *     [N bytes] key (UTF-8)
     *     [1 byte]  value type tag
     *     [variable] value data:
     *       String:     [4-byte length] [UTF-8 bytes]
     *       Long:       [8 bytes]
     *       Double:     [8 bytes]
     *       Boolean:    [1 byte] (0x00 or 0x01)
     *       StringList: [4-byte count] [repeated: 4-byte length + UTF-8 bytes]
     * </pre>
     */
    public static void writeMetadata(DataOutputStream dos, Map<String, Object> metadata) throws IOException {
        if (metadata == null || metadata.isEmpty()) {
            dos.writeInt(0);
            return;
        }

        dos.writeInt(metadata.size());
        for (Map.Entry<String, Object> entry : metadata.entrySet()) {
            writeString(dos, entry.getKey());
            writeMetadataValue(dos, entry.getValue());
        }
    }

    /** Reads metadata from the format described in {@link #writeMetadata}. */
    public static Map<String, Object> readMetadata(DataInputStream dis) throws IOException {
        int count = dis.readInt();
        if (count == 0) {
            return Collections.emptyMap();
        }

        Map<String, Object> metadata = new LinkedHashMap<>(count);
        for (int i = 0; i < count; i++) {
            String key = readString(dis);
            Object value = readMetadataValue(dis);
            metadata.put(key, value);
        }
        return metadata;
    }

    private static void writeMetadataValue(DataOutputStream dos, Object value) throws IOException {
        switch (value) {
            case String s -> {
                dos.writeByte(TYPE_STRING);
                writeString(dos, s);
            }
            case Long l -> {
                dos.writeByte(TYPE_LONG);
                dos.writeLong(l);
            }
            case Integer i -> {
                // Promote Integer to Long for consistent deserialization
                dos.writeByte(TYPE_LONG);
                dos.writeLong(i.longValue());
            }
            case Double d -> {
                dos.writeByte(TYPE_DOUBLE);
                dos.writeDouble(d);
            }
            case Float f -> {
                // Promote Float to Double for consistent deserialization
                dos.writeByte(TYPE_DOUBLE);
                dos.writeDouble(f.doubleValue());
            }
            case Boolean b -> {
                dos.writeByte(TYPE_BOOLEAN);
                dos.writeByte(b ? 0x01 : 0x00);
            }
            case List<?> list -> {
                dos.writeByte(TYPE_STRING_LIST);
                dos.writeInt(list.size());
                for (Object item : list) {
                    writeString(dos, item.toString());
                }
            }
            default -> throw new IOException(
                    "Unsupported metadata value type: " + value.getClass().getName() +
                    ". Supported: String, Long, Double, Boolean, List<String>"
            );
        }
    }

    @SuppressWarnings("unchecked")
    private static Object readMetadataValue(DataInputStream dis) throws IOException {
        byte type = dis.readByte();
        return switch (type) {
            case TYPE_STRING -> readString(dis);
            case TYPE_LONG -> dis.readLong();
            case TYPE_DOUBLE -> dis.readDouble();
            case TYPE_BOOLEAN -> dis.readByte() == 0x01;
            case TYPE_STRING_LIST -> {
                int count = dis.readInt();
                List<String> list = new ArrayList<>(count);
                for (int i = 0; i < count; i++) {
                    list.add(readString(dis));
                }
                yield list;
            }
            default -> throw new IOException("Unknown metadata value type tag: 0x" +
                    String.format("%02X", type));
        };
    }
}
