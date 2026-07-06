package com.vectorforge.storage;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class WriteAheadLogTest {

    private Path tempDir;
    private Path walPath;

    @BeforeEach
    void setUp() throws IOException {
        tempDir = Files.createTempDirectory("vectorforge-wal-test");
        walPath = tempDir.resolve("test.wal");
    }

    @AfterEach
    void tearDown() throws IOException {
        Files.deleteIfExists(walPath);
        Files.deleteIfExists(tempDir);
    }

    @Test
    void testWriteAndReplay() throws IOException {
        // Write some entries
        try (WriteAheadLog wal = new WriteAheadLog(walPath, 0)) {
            wal.appendInsert("v1", new float[]{1.0f, 2.0f}, Map.of("key", "val"));
            wal.appendDelete("v2");
            wal.appendInsert("v3", new float[]{3.0f, 4.0f}, null);
        }

        // Replay and verify
        List<WalEntry> entries = WriteAheadLog.replay(walPath);
        assertEquals(3, entries.size());

        assertTrue(entries.get(0) instanceof WalEntry.InsertEntry);
        WalEntry.InsertEntry e0 = (WalEntry.InsertEntry) entries.get(0);
        assertEquals(0, e0.sequenceNumber());
        assertEquals("v1", e0.id());
        assertArrayEquals(new float[]{1.0f, 2.0f}, e0.vector());
        assertEquals("val", e0.metadata().get("key"));

        assertTrue(entries.get(1) instanceof WalEntry.DeleteEntry);
        WalEntry.DeleteEntry e1 = (WalEntry.DeleteEntry) entries.get(1);
        assertEquals(1, e1.sequenceNumber());
        assertEquals("v2", e1.id());

        assertTrue(entries.get(2) instanceof WalEntry.InsertEntry);
        assertEquals(2, entries.get(2).sequenceNumber());
    }

    @Test
    void testTruncatedEntryHandledGracefully() throws IOException {
        try (WriteAheadLog wal = new WriteAheadLog(walPath, 0)) {
            wal.appendInsert("v1", new float[]{1.0f}, null);
            wal.appendInsert("v2", new float[]{2.0f}, null);
        }

        // Simulate a crash mid-write by truncating the file by 5 bytes
        File file = walPath.toFile();
        long originalLength = file.length();
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            raf.setLength(originalLength - 5);
        }

        // Replay should stop cleanly after reading the first valid entry
        List<WalEntry> entries = WriteAheadLog.replay(walPath);
        
        assertEquals(1, entries.size()); // Only the fully written entry is recovered
        assertEquals("v1", ((WalEntry.InsertEntry)entries.get(0)).id());
    }

    @Test
    void testCorruptedCRCHandledGracefully() throws IOException {
        try (WriteAheadLog wal = new WriteAheadLog(walPath, 0)) {
            wal.appendInsert("v1", new float[]{1.0f}, null);
            wal.appendInsert("v2", new float[]{2.0f}, null);
        }

        // Corrupt a byte in the middle of the second entry
        File file = walPath.toFile();
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            raf.seek(file.length() - 8); // Inside the second entry
            raf.write(0xFF); // Corrupt data (CRC will now fail)
        }

        // Replay should catch the CRC failure and stop
        List<WalEntry> entries = WriteAheadLog.replay(walPath);
        
        assertEquals(1, entries.size()); // Second entry failed CRC, so only first is recovered
        assertEquals("v1", ((WalEntry.InsertEntry)entries.get(0)).id());
    }
}
