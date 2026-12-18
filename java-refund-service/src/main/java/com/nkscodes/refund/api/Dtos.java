package com.nkscodes.refund.api;

import com.nkscodes.refund.domain.Payment;
import com.nkscodes.refund.domain.Refund;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Positive;

import java.time.Instant;

public final class Dtos {
    private Dtos() { }

    public record CreatePaymentRequest(
            @Positive long amountMinor,
            @NotBlank @Pattern(regexp = "[A-Za-z]{3}", message = "must be a 3-letter ISO currency code") String currency) { }

    public record RefundRequest(@Positive long amountMinor) { }

    public record PaymentResponse(Long id, long amountMinor, long refundedMinor, long refundableMinor,
                                  String currency, Instant createdAt) {
        public static PaymentResponse from(Payment p) {
            return new PaymentResponse(p.getId(), p.getAmountMinor(), p.getRefundedMinor(), p.refundableMinor(),
                    p.getCurrency(), p.getCreatedAt());
        }
    }

    public record RefundResponse(Long id, Long paymentId, long amountMinor, String idempotencyKey, Instant createdAt) {
        public static RefundResponse from(Refund r) {
            return new RefundResponse(r.getId(), r.getPaymentId(), r.getAmountMinor(), r.getIdempotencyKey(),
                    r.getCreatedAt());
        }
    }
}
