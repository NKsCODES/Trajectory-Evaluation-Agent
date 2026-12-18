package com.nkscodes.refund;

import com.nkscodes.refund.domain.Payment;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class PaymentDomainTest {

    @Test
    void refundPreconditions() {
        Payment p = new Payment(1000, "INR");
        assertThat(p.canRefund(0)).isFalse();
        assertThat(p.canRefund(-5)).isFalse();
        assertThat(p.canRefund(1000)).isTrue();
        assertThat(p.canRefund(1001)).isFalse();
    }

    @Test
    void applyRefundTracksRemainingAmount() {
        Payment p = new Payment(1000, "INR");
        p.applyRefund(600);
        assertThat(p.getRefundedMinor()).isEqualTo(600);
        assertThat(p.refundableMinor()).isEqualTo(400);
        assertThatThrownBy(() -> p.applyRefund(500)).isInstanceOf(IllegalStateException.class);
    }
}
