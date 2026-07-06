package com.vectorforge.hnsw;

import com.vectorforge.core.VectorIndexConfig;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HnswConcurrencyTest {

    @Test
    void testConcurrentInserts() throws InterruptedException {
        int numThreads = 10;
        int insertsPerThread = 1000;
        
        VectorIndexConfig config = VectorIndexConfig.withDefaults(4);
        HnswIndex index = new HnswIndex(config);
        
        ExecutorService executor = Executors.newFixedThreadPool(numThreads);
        CountDownLatch startLatch = new CountDownLatch(1);
        CountDownLatch doneLatch = new CountDownLatch(numThreads);
        
        AtomicInteger failures = new AtomicInteger(0);
        
        for (int i = 0; i < numThreads; i++) {
            final int threadId = i;
            executor.submit(() -> {
                try {
                    startLatch.await();
                    for (int j = 0; j < insertsPerThread; j++) {
                        String id = "vec_" + threadId + "_" + j;
                        float[] vec = {
                            ThreadLocalRandom.current().nextFloat(),
                            ThreadLocalRandom.current().nextFloat(),
                            ThreadLocalRandom.current().nextFloat(),
                            ThreadLocalRandom.current().nextFloat()
                        };
                        index.insert(id, vec, null);
                    }
                } catch (Exception e) {
                    e.printStackTrace();
                    failures.incrementAndGet();
                } finally {
                    doneLatch.countDown();
                }
            });
        }
        
        // Start all threads at once
        startLatch.countDown();
        
        // Wait for completion
        boolean completed = doneLatch.await(30, TimeUnit.SECONDS);
        assertTrue(completed, "Test timed out");
        
        executor.shutdown();
        
        // Verify state
        assertEquals(0, failures.get(), "Exceptions occurred during concurrent insert");
        assertEquals(numThreads * insertsPerThread, index.size());
        
        index.close();
    }
}
