package com.nkscodes.refund.repo;

import com.nkscodes.refund.domain.Refund;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

public interface RefundRepository extends JpaRepository<Refund, Long> {
    Optional<Refund> findByIdempotencyKey(String idempotencyKey);
    List<Refund> findByPaymentIdOrderByIdAsc(Long paymentId);
    long countByPaymentId(Long paymentId);
}
