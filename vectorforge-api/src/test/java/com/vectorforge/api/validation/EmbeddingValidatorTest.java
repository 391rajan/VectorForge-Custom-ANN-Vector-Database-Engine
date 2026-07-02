package com.vectorforge.api.validation;

import com.vectorforge.api.config.VectorIndexProperties;
import com.vectorforge.api.validation.EmbeddingValidator.EmbeddingValidationException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.*;

/**
 * Unit tests for EmbeddingValidator.
 *
 * These tests verify the exact failure conditions that would cause silent index
 * corruption if the validator were missing. Each test name describes both what
 * is being tested and WHY it matters.
 */
class EmbeddingValidatorTest {

    private EmbeddingValidator validator;

    @BeforeEach
    void setUp() {
        // Configure for 4-dimensional index
        VectorIndexProperties props = new VectorIndexProperties(4, 16, 16, 32, 200, 50, 3, "");
        validator = new EmbeddingValidator(props);
    }

    @Test
    @DisplayName("Valid embedding passes without throwing")
    void validEmbeddingPasses() {
        float[] embedding = {0.1f, 0.2f, 0.3f, 0.4f};
        assertThatCode(() -> validator.validateEmbedding(embedding, "embedding"))
                .doesNotThrowAnyException();
    }

    @Test
    @DisplayName("Wrong dimension throws — prevents corrupting the graph with mismatched vectors")
    void wrongDimensionThrows() {
        float[] embedding = {0.1f, 0.2f, 0.3f};  // 3 dims, index expects 4

        assertThatThrownBy(() -> validator.validateEmbedding(embedding, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("dimension mismatch")
                .hasMessageContaining("expected 4")
                .hasMessageContaining("got 3");
    }

    @Test
    @DisplayName("NaN at first position throws — NaN propagates to all distance calculations")
    void nanAtFirstPositionThrows() {
        float[] embedding = {Float.NaN, 0.2f, 0.3f, 0.4f};

        assertThatThrownBy(() -> validator.validateEmbedding(embedding, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("[0]")   // reports the index where NaN was found
                .hasMessageContaining("Non-finite");
    }

    @Test
    @DisplayName("NaN at last position throws — scanner must check all elements, not just first")
    void nanAtLastPositionThrows() {
        float[] embedding = {0.1f, 0.2f, 0.3f, Float.NaN};

        assertThatThrownBy(() -> validator.validateEmbedding(embedding, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("[3]");
    }

    @Test
    @DisplayName("Positive Infinity throws — overflows dot products, cascades to NaN distances")
    void positiveInfinityThrows() {
        float[] embedding = {0.1f, Float.POSITIVE_INFINITY, 0.3f, 0.4f};

        assertThatThrownBy(() -> validator.validateEmbedding(embedding, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("[1]");
    }

    @Test
    @DisplayName("Negative Infinity throws")
    void negativeInfinityThrows() {
        float[] embedding = {0.1f, 0.2f, Float.NEGATIVE_INFINITY, 0.4f};

        assertThatThrownBy(() -> validator.validateEmbedding(embedding, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("[2]");
    }

    @Test
    @DisplayName("Null embedding throws with null-check message")
    void nullEmbeddingThrows() {
        assertThatThrownBy(() -> validator.validateEmbedding(null, "embedding"))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("must not be null");
    }

    @Test
    @DisplayName("Negative overSampleFactor throws")
    void negativeOverSampleFactorThrows() {
        assertThatThrownBy(() -> validator.validateOverSampleFactor(-1))
                .isInstanceOf(EmbeddingValidationException.class)
                .hasMessageContaining("at least 1");
    }

    @Test
    @DisplayName("Zero overSampleFactor throws — would retrieve 0 candidates before filtering")
    void zeroOverSampleFactorThrows() {
        assertThatThrownBy(() -> validator.validateOverSampleFactor(0))
                .isInstanceOf(EmbeddingValidationException.class);
    }

    @Test
    @DisplayName("Null overSampleFactor passes — null means use index default")
    void nullOverSampleFactorPasses() {
        assertThatCode(() -> validator.validateOverSampleFactor(null))
                .doesNotThrowAnyException();
    }

    @Test
    @DisplayName("All-zeros vector is valid — zero vectors are edge cases but not illegal")
    void allZerosIsValid() {
        float[] embedding = {0.0f, 0.0f, 0.0f, 0.0f};
        assertThatCode(() -> validator.validateEmbedding(embedding, "embedding"))
                .doesNotThrowAnyException();
    }
}
