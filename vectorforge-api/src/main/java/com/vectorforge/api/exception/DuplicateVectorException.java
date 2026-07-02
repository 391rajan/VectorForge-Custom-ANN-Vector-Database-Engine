package com.vectorforge.api.exception;

/**
 * Thrown when an INSERT request uses an ID that already exists in the index.
 *
 * <h2>Why 409 Conflict and not 400 Bad Request?</h2>
 * The request itself is well-formed — the id is valid, the embedding is valid.
 * The conflict is with the current *state* of the server (the ID already exists).
 * 409 is precisely defined as "the request could not be completed due to a conflict
 * with the current state of the target resource" (RFC 9110). That's exactly this case.
 *
 * <h2>How duplicates are detected</h2>
 * ASSUMPTION: The HNSW index throws {@code IllegalArgumentException} with a message
 * containing "already exists" when a duplicate ID is inserted. The controller inspects
 * this message and throws DuplicateVectorException instead.
 * If Agent A exposes a cleaner API (e.g., a return boolean or a typed exception),
 * this workaround should be replaced.
 */
public class DuplicateVectorException extends RuntimeException {
    private final String vectorId;

    public DuplicateVectorException(String vectorId) {
        super("Vector with id '" + vectorId + "' already exists");
        this.vectorId = vectorId;
    }

    public String getVectorId() { return vectorId; }
}
