package com.vectorforge.api.dto;

/**
 * Response body for POST /vectors (201 Created).
 *
 * @param id      the ID of the successfully inserted vector (echoed back)
 * @param message human-readable confirmation
 */
public record InsertResponse(String id, String message) {}
