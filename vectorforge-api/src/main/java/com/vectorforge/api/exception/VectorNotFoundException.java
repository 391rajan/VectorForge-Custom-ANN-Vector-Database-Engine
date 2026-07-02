package com.vectorforge.api.exception;

/**
 * Thrown when a DELETE /vectors/{id} request targets a vector ID that does not exist.
 *
 * <h2>Why a custom exception instead of checking return value?</h2>
 * The {@code VectorIndex.delete()} interface throws {@code IllegalArgumentException}
 * if the ID is not found (per its Javadoc: "throws IllegalArgumentException if id is null
 * or not found"). This creates a problem: IllegalArgumentException is also thrown for
 * null/empty ids — so we can't distinguish "bad input" (400) from "not found" (404)
 * by catching IllegalArgumentException alone.
 *
 * ASSUMPTION: The VectorController wraps the delete() call and inspects the exception
 * message to determine which case occurred. Alternatively, Agent A could update the
 * VectorIndex interface to throw a more specific exception for missing IDs (e.g., a
 * NoSuchVectorException). If that happens, we'd catch that directly and remove this class.
 *
 * For now, the controller catches IllegalArgumentException from delete(), checks if
 * the message indicates "not found", and either re-throws as VectorNotFoundException
 * (→ 404) or lets it propagate as IllegalArgumentException (→ 400).
 */
public class VectorNotFoundException extends RuntimeException {
    private final String vectorId;

    public VectorNotFoundException(String vectorId) {
        super("Vector with id '" + vectorId + "' not found");
        this.vectorId = vectorId;
    }

    public String getVectorId() { return vectorId; }
}
