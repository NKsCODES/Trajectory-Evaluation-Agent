package com.nkscodes.refund;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.ResultActions;

import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/** Functional tests: drive the service through its HTTP API, including security rules. */
@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class RefundApiFunctionalTest {

    static final String READER = "test-reader-key";
    static final String REFUNDER = "test-refunder-key";
    static final String ADMIN = "test-admin-key";

    @Autowired MockMvc mvc;
    @Autowired ObjectMapper json;

    // ---------- authentication and authorization ----------

    @Test
    void healthIsPublic() throws Exception {
        mvc.perform(get("/actuator/health")).andExpect(status().isOk());
    }

    @Test
    void missingApiKeyIsUnauthorized() throws Exception {
        mvc.perform(get("/api/v1/payments/1")).andExpect(status().isUnauthorized());
    }

    @Test
    void wrongApiKeyIsUnauthorized() throws Exception {
        mvc.perform(get("/api/v1/payments/1").header("X-API-Key", "not-a-real-key"))
                .andExpect(status().isUnauthorized());
    }

    @Test
    void readOnlyClientCannotRefund() throws Exception {
        long id = createPayment(1000);
        refund(READER, id, newKey(), 100).andExpect(status().isForbidden());
    }

    @Test
    void refundClientCannotCreatePayments() throws Exception {
        mvc.perform(post("/api/v1/payments").header("X-API-Key", REFUNDER)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"amountMinor\":1000,\"currency\":\"INR\"}"))
                .andExpect(status().isForbidden());
    }

    @Test
    void readOnlyClientCanReadPayment() throws Exception {
        long id = createPayment(1000);
        mvc.perform(get("/api/v1/payments/" + id).header("X-API-Key", READER))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.amountMinor").value(1000))
                .andExpect(jsonPath("$.refundableMinor").value(1000));
    }

    // ---------- refund behaviour ----------

    @Test
    void refundIsCreatedAndPaymentUpdated() throws Exception {
        long id = createPayment(1000);
        refund(REFUNDER, id, newKey(), 300)
                .andExpect(status().isCreated())
                .andExpect(header().string("Idempotent-Replayed", "false"))
                .andExpect(jsonPath("$.amountMinor").value(300));

        mvc.perform(get("/api/v1/payments/" + id).header("X-API-Key", READER))
                .andExpect(jsonPath("$.refundedMinor").value(300))
                .andExpect(jsonPath("$.refundableMinor").value(700));
    }

    @Test
    void retryWithSameKeyReplaysInsteadOfRefundingTwice() throws Exception {
        long id = createPayment(1000);
        String key = newKey();
        JsonNode first = body(refund(REFUNDER, id, key, 400).andExpect(status().isCreated()));
        JsonNode second = body(refund(REFUNDER, id, key, 400)
                .andExpect(status().isOk())
                .andExpect(header().string("Idempotent-Replayed", "true")));

        assertThat(second.get("id").asLong()).isEqualTo(first.get("id").asLong());
        assertThat(refundCount(id)).isEqualTo(1);
    }

    @Test
    void sameKeyWithDifferentAmountIsRejected() throws Exception {
        long id = createPayment(1000);
        String key = newKey();
        refund(REFUNDER, id, key, 400).andExpect(status().isCreated());
        refund(REFUNDER, id, key, 500)
                .andExpect(status().isUnprocessableEntity())
                .andExpect(jsonPath("$.title").value("Idempotency key reused"));
        assertThat(refundCount(id)).isEqualTo(1);
    }

    @Test
    void refundAboveRemainingAmountIsRejected() throws Exception {
        long id = createPayment(1000);
        refund(REFUNDER, id, newKey(), 800).andExpect(status().isCreated());
        refund(REFUNDER, id, newKey(), 300)
                .andExpect(status().isUnprocessableEntity())
                .andExpect(jsonPath("$.title").value("Refund exceeds payment"));
    }

    @Test
    void missingIdempotencyKeyIsBadRequest() throws Exception {
        long id = createPayment(1000);
        mvc.perform(post("/api/v1/payments/" + id + "/refunds").header("X-API-Key", REFUNDER)
                        .contentType(MediaType.APPLICATION_JSON).content("{\"amountMinor\":100}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void malformedIdempotencyKeyIsBadRequest() throws Exception {
        long id = createPayment(1000);
        refund(REFUNDER, id, "short", 100).andExpect(status().isBadRequest());
    }

    @Test
    void nonPositiveAmountIsBadRequest() throws Exception {
        long id = createPayment(1000);
        refund(REFUNDER, id, newKey(), 0).andExpect(status().isBadRequest());
    }

    @Test
    void unknownPaymentIsNotFound() throws Exception {
        refund(REFUNDER, 999_999, newKey(), 100).andExpect(status().isNotFound());
    }

    @Test
    void invalidCurrencyIsBadRequest() throws Exception {
        mvc.perform(post("/api/v1/payments").header("X-API-Key", ADMIN)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"amountMinor\":1000,\"currency\":\"RUPEES\"}"))
                .andExpect(status().isBadRequest());
    }

    // ---------- helpers ----------

    long createPayment(long amountMinor) throws Exception {
        var result = mvc.perform(post("/api/v1/payments").header("X-API-Key", ADMIN)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"amountMinor\":" + amountMinor + ",\"currency\":\"INR\"}"))
                .andExpect(status().isCreated());
        return body(result).get("id").asLong();
    }

    ResultActions refund(String apiKey, long paymentId, String key, long amountMinor) throws Exception {
        return mvc.perform(post("/api/v1/payments/" + paymentId + "/refunds")
                .header("X-API-Key", apiKey)
                .header("Idempotency-Key", key)
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"amountMinor\":" + amountMinor + "}"));
    }

    int refundCount(long paymentId) throws Exception {
        return body(mvc.perform(get("/api/v1/payments/" + paymentId + "/refunds").header("X-API-Key", READER)))
                .size();
    }

    JsonNode body(ResultActions result) throws Exception {
        return json.readTree(result.andReturn().getResponse().getContentAsString());
    }

    static String newKey() {
        return "key-" + UUID.randomUUID();
    }
}
