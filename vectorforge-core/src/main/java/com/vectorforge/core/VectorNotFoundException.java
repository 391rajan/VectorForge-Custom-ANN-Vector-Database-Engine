package com.vectorforge.core;

/**
 * Thrown when attempting to operate on a vector ID that does not exist in the index.
 *
 * <p>This is a subclass of {@link IllegalArgumentException} so existing catch blocks
 * that catch the superclass still work. But API layers can catch this specifically
 * to map to HTTP 404 Not Found.</p>
 */
public class VectorNotFoundException extends IllegalArgumentException {

    private final String missingId;

    public VectorNotFoundException(String id) {
        super("Vector with id '" + id + "' not found");
        this.missingId = id;
    }

    /** Returns the ID that was not found. */
    public String getMissingId() {
        return missingId;
    }
}
