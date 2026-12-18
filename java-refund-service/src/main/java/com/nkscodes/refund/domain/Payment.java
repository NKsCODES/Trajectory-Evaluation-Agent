package com.nkscodes.refund.domain;

import jakarta.persistence.*;
import java.time.Instant;

/** A captured payment. Amounts are stored in minor units (e.g. paise) to avoid floating-point errors. */
@Entity
@Table(name = "payments")
public class Payment {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private long amountMinor;

    @Column(nullable = false)
    private long refundedMinor;

    @Column(nullable = false, length = 3)
    private String currency;

    @Column(nullable = false)
    private Instant createdAt;

    protected Payment() { }

    public Payment(long amountMinor, String currency) {
        this.amountMinor = amountMinor;
        this.currency = currency;
        this.refundedMinor = 0;
        this.createdAt = Instant.now();
    }

    /** Precondition check: a refund may never take the total refunded above the captured amount. */
    public boolean canRefund(long requestedMinor) {
        return requestedMinor > 0 && refundedMinor + requestedMinor <= amountMinor;
    }

    public void applyRefund(long requestedMinor) {
        if (!canRefund(requestedMinor)) {
            throw new IllegalStateException("Refund exceeds remaining refundable amount");
        }
        this.refundedMinor += requestedMinor;
    }

    public long refundableMinor() { return amountMinor - refundedMinor; }
    public Long getId() { return id; }
    public long getAmountMinor() { return amountMinor; }
    public long getRefundedMinor() { return refundedMinor; }
    public String getCurrency() { return currency; }
    public Instant getCreatedAt() { return createdAt; }
}
