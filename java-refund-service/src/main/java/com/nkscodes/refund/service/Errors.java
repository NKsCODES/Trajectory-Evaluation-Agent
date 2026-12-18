package com.nkscodes.refund.service;

/** Domain errors, mapped to HTTP problem responses in {@code ApiExceptionHandler}. */
public final class Errors {
    private Errors() { }

    public static class NotFound extends RuntimeException {
        public NotFound(String message) { super(message); }
    }

    /** The refund would take the total refunded above the captured amount. */
    public static class RefundExceedsPayment extends RuntimeException {
        public RefundExceedsPayment(String message) { super(message); }
    }

    /** The same Idempotency-Key was sent again with a different request body. */
    public static class IdempotencyKeyReused extends RuntimeException {
        public IdempotencyKeyReused(String message) { super(message); }
    }
}
