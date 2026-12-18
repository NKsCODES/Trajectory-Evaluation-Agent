package com.nkscodes.refund;

import com.fasterxml.jackson.databind.JsonNode;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.http.*;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.TestPropertySource;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.*;

import static org.assertj.core.api.Assertions.assertThat;

/** Fires concurrent HTTP requests at a real server to prove refunds stay correct under races. */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@ActiveProfiles("test")
@TestPropertySource(properties =
        "spring.datasource.url=jdbc:h2:mem:refunds_concurrency;MODE=PostgreSQL;DB_CLOSE_DELAY=-1;LOCK_TIMEOUT=10000")
class RefundConcurrencyTest {

    static final int THREADS = 12;

    @Autowired TestRestTemplate http;

    @Test
    void twelveConcurrentRetriesWithOneKeyRefundExactlyOnce() throws Exception {
        long paymentId = createPayment(1000);
        String key = "key-" + UUID.randomUUID();

        List<Integer> statuses = fire(THREADS, i -> refund(paymentId, key, 250));

        assertThat(statuses).allMatch(s -> s == 200 || s == 201);
        assertThat(statuses.stream().filter(s -> s == 201).count()).isEqualTo(1);
        assertThat(refundCount(paymentId)).isEqualTo(1);
        assertThat(payment(paymentId).get("refundedMinor").asLong()).isEqualTo(250);
    }

    @Test
    void concurrentDistinctRefundsNeverExceedThePayment() throws Exception {
        long paymentId = createPayment(1000);

        // 12 different refunds of 100 against a 1000 payment: exactly 10 may succeed.
        List<Integer> statuses = fire(THREADS, i -> refund(paymentId, "key-" + UUID.randomUUID(), 100));

        assertThat(statuses.stream().filter(s -> s == 201).count()).isEqualTo(10);
        assertThat(statuses.stream().filter(s -> s == 422).count()).isEqualTo(2);
        assertThat(payment(paymentId).get("refundedMinor").asLong()).isEqualTo(1000);
    }

    // ---------- helpers ----------

    interface Call { int run(int i) throws Exception; }

    List<Integer> fire(int n, Call call) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(n);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<Integer>> futures = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            final int idx = i;
            futures.add(pool.submit(() -> { start.await(); return call.run(idx); }));
        }
        start.countDown();
        List<Integer> statuses = new ArrayList<>();
        for (Future<Integer> f : futures) statuses.add(f.get(30, TimeUnit.SECONDS));
        pool.shutdown();
        return statuses;
    }

    long createPayment(long amountMinor) {
        var res = http.exchange("/api/v1/payments", HttpMethod.POST,
                new HttpEntity<>("{\"amountMinor\":" + amountMinor + ",\"currency\":\"INR\"}",
                        headers("test-admin-key", null)), JsonNode.class);
        assertThat(res.getStatusCode()).isEqualTo(HttpStatus.CREATED);
        return res.getBody().get("id").asLong();
    }

    int refund(long paymentId, String key, long amountMinor) {
        return http.exchange("/api/v1/payments/" + paymentId + "/refunds", HttpMethod.POST,
                new HttpEntity<>("{\"amountMinor\":" + amountMinor + "}", headers("test-refunder-key", key)),
                String.class).getStatusCode().value();
    }

    JsonNode payment(long paymentId) {
        return http.exchange("/api/v1/payments/" + paymentId, HttpMethod.GET,
                new HttpEntity<>(headers("test-reader-key", null)), JsonNode.class).getBody();
    }

    int refundCount(long paymentId) {
        return http.exchange("/api/v1/payments/" + paymentId + "/refunds", HttpMethod.GET,
                new HttpEntity<>(headers("test-reader-key", null)), JsonNode.class).getBody().size();
    }

    static HttpHeaders headers(String apiKey, String idempotencyKey) {
        HttpHeaders h = new HttpHeaders();
        h.setContentType(MediaType.APPLICATION_JSON);
        h.set("X-API-Key", apiKey);
        if (idempotencyKey != null) h.set("Idempotency-Key", idempotencyKey);
        return h;
    }
}
