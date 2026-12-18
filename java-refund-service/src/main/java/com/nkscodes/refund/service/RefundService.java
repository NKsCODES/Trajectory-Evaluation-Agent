package com.nkscodes.refund.service;

import com.nkscodes.refund.domain.Payment;
import com.nkscodes.refund.domain.Refund;
import com.nkscodes.refund.repo.PaymentRepository;
import com.nkscodes.refund.repo.RefundRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.Optional;

@Service
public class RefundService {

    /** Result of a refund call: the refund, and whether it was replayed from an earlier request. */
    public record RefundResult(Refund refund, boolean replayed) { }

    private final PaymentRepository payments;
    private final RefundRepository refunds;

    public RefundService(PaymentRepository payments, RefundRepository refunds) {
        this.payments = payments;
        this.refunds = refunds;
    }

    @Transactional
    public Payment createPayment(long amountMinor, String currency) {
        return payments.save(new Payment(amountMinor, currency.toUpperCase()));
    }

    @Transactional(readOnly = true)
    public Payment getPayment(long paymentId) {
        return payments.findById(paymentId)
                .orElseThrow(() -> new Errors.NotFound("Payment " + paymentId + " not found"));
    }

    @Transactional(readOnly = true)
    public List<Refund> listRefunds(long paymentId) {
        getPayment(paymentId);
        return refunds.findByPaymentIdOrderByIdAsc(paymentId);
    }

    /**
     * Idempotent refund.
     * <ol>
     *   <li>If the key was already used, replay the original refund (or reject a changed body).</li>
     *   <li>Otherwise lock the payment row, re-check the key, check preconditions, then write.</li>
     * </ol>
     * The row lock serialises concurrent refunds on one payment; the unique constraint on the key
     * is the last line of defence if two requests race across different payments.
     */
    @Transactional
    public RefundResult refund(long paymentId, String idempotencyKey, long amountMinor) {
        String fingerprint = fingerprint(paymentId, amountMinor);

        Optional<RefundResult> replay = replayIfSeen(idempotencyKey, fingerprint);
        if (replay.isPresent()) {
            return replay.get();
        }

        Payment payment = payments.findByIdForUpdate(paymentId)
                .orElseThrow(() -> new Errors.NotFound("Payment " + paymentId + " not found"));

        // Another request with the same key may have committed while we waited for the lock.
        replay = replayIfSeen(idempotencyKey, fingerprint);
        if (replay.isPresent()) {
            return replay.get();
        }

        if (!payment.canRefund(amountMinor)) {
            throw new Errors.RefundExceedsPayment("Refund of " + amountMinor + " exceeds refundable amount "
                    + payment.refundableMinor());
        }

        payment.applyRefund(amountMinor);
        Refund saved = refunds.saveAndFlush(new Refund(paymentId, amountMinor, idempotencyKey, fingerprint));
        return new RefundResult(saved, false);
    }

    private Optional<RefundResult> replayIfSeen(String idempotencyKey, String fingerprint) {
        return refunds.findByIdempotencyKey(idempotencyKey).map(existing -> {
            if (!existing.getRequestFingerprint().equals(fingerprint)) {
                throw new Errors.IdempotencyKeyReused(
                        "Idempotency-Key was already used with a different request");
            }
            return new RefundResult(existing, true);
        });
    }

    static String fingerprint(long paymentId, long amountMinor) {
        return paymentId + ":" + amountMinor;
    }
}
