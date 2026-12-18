package com.nkscodes.refund.domain;

import jakarta.persistence.*;
import java.time.Instant;

/**
 * One refund against a payment. The idempotency key is unique at the database level,
 * so a retried request can never create a second refund, even across service instances.
 */
@Entity
@Table(name = "refunds",
       uniqueConstraints = @UniqueConstraint(name = "uk_refunds_idempotency_key", columnNames = "idempotency_key"))
public class Refund {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private Long paymentId;

    @Column(nullable = false)
    private long amountMinor;

    @Column(name = "idempotency_key", nullable = false, length = 64)
    private String idempotencyKey;

    /** Fingerprint of the original request, used to reject a key reused with a different body. */
    @Column(nullable = false, length = 128)
    private String requestFingerprint;

    @Column(nullable = false)
    private Instant createdAt;

    protected Refund() { }

    public Refund(Long paymentId, long amountMinor, String idempotencyKey, String requestFingerprint) {
        this.paymentId = paymentId;
        this.amountMinor = amountMinor;
        this.idempotencyKey = idempotencyKey;
        this.requestFingerprint = requestFingerprint;
        this.createdAt = Instant.now();
    }

    public Long getId() { return id; }
    public Long getPaymentId() { return paymentId; }
    public long getAmountMinor() { return amountMinor; }
    public String getIdempotencyKey() { return idempotencyKey; }
    public String getRequestFingerprint() { return requestFingerprint; }
    public Instant getCreatedAt() { return createdAt; }
}
