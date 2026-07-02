package com.vectorforge.core;

/**
 * Thrown when attempting to insert a vector with an ID that already exists in the index.
 *
 * <p>This is a subclass of {@link IllegalArgumentException} so existing catch blocks
 * that catch the superclass still work. But API layers can catch this specifically
 * to map to HTTP 409 Conflict (vs. 400 Bad Request for other argument errors).</p>
 */
public class DuplicateIdException extends IllegalArgumentException {

    private final String duplicateId;

    public DuplicateIdException(String id) {
        super("Vector with ID '" + id + "' already exists");
        this.duplicateId = id;
    }

    /** Returns the ID that caused the conflict. */
    public String getDuplicateId() {
        return duplicateId;
    }
}
