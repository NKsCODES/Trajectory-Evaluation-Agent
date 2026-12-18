# java-refund-service

A Java 21 / Spring Boot 3 port of the refund service from the
[Trajectory Evaluation Agent](https://github.com/NKsCODES/Trajectory-Evaluation-Agent) project.

The Python service showed that an AI agent could refund the same payment twice when a request
timed out and was retried. This service is the back-end fix, written in Java:
**idempotent refunds**, **API-key authentication**, and **role-based authorization**.

## What it does

| Method | Path | Role needed | Notes |
|---|---|---|---|
| `POST` | `/api/v1/payments` | `PAYMENTS_WRITE` | Create a captured payment (amount in minor units, e.g. paise) |
| `GET` | `/api/v1/payments/{id}` | `PAYMENTS_READ` | Amount, refunded, refundable |
| `POST` | `/api/v1/payments/{id}/refunds` | `REFUNDS_WRITE` | Requires an `Idempotency-Key` header |
| `GET` | `/api/v1/payments/{id}/refunds` | `PAYMENTS_READ` | List refunds |
| `GET` | `/actuator/health` | public | Health check |

Responses:

* `201 Created` for a new refund, `200 OK` with `Idempotent-Replayed: true` for a safe retry.
* `401` with no or unknown API key, `403` when the key lacks the role.
* `422` when a refund would exceed the payment, or an `Idempotency-Key` is reused with a different body.
* `400` for a missing or malformed key or an invalid amount. Errors use RFC 7807 problem JSON.

## Design decisions

**Idempotency (correctness under retries).**
Each refund carries a client-chosen `Idempotency-Key`, stored with a **unique constraint**.
A retry with the same key and body returns the original refund instead of creating a new one.
The same key with a different body is rejected, so a key can never be "reused" by accident.

**Concurrency (correctness under races).**
The service locks the payment row (`SELECT ... FOR UPDATE`) before checking the refundable amount,
then re-checks the idempotency key after the lock is acquired. Concurrent refunds on one payment
are serialised, so the total refunded can never exceed the captured amount. The unique constraint
is a second line of defence across payments and service instances.

**Authentication: "who are you?"**
Callers send `X-API-Key`. Only the **SHA-256 hash** of each key is configured (never the plaintext),
and the comparison is **constant-time** (`MessageDigest.isEqual`) to avoid timing leaks.

**Authorization: "what can you do?"**
Each client gets only the roles it needs (least privilege): a dashboard can read, a refund worker
can read and refund, and only checkout can create payments. Anything not explicitly allowed is denied.

**Money as integers.** Amounts are `long` minor units, never floating point.

## Tests

`mvn verify` runs functional tests through the HTTP layer and concurrency tests against a real
server (H2 in PostgreSQL mode):

* Authentication and authorization: public health, missing key, wrong key, read-only client blocked
  from refunds, refund client blocked from creating payments.
* Refund behaviour: create, replay, key reused with a different amount, over-refund, missing and
  malformed keys, invalid amounts, unknown payment, invalid currency.
* Concurrency: **12 simultaneous retries with one key create exactly one refund**, and 12 distinct
  refunds of 100 against a 1,000 payment let exactly 10 succeed, never more.

GitHub Actions runs the suite on every push and uploads a JaCoCo coverage report.

## Run locally

```bash
# 1. Tests (needs JDK 21 and Maven)
mvn verify

# 2. Full stack with PostgreSQL
export READER_KEY_SHA256=$(printf 'demo-reader-key' | sha256sum | cut -d' ' -f1)
export REFUNDER_KEY_SHA256=$(printf 'demo-refunder-key' | sha256sum | cut -d' ' -f1)
export ADMIN_KEY_SHA256=$(printf 'demo-admin-key' | sha256sum | cut -d' ' -f1)
docker compose up --build

# 3. Try it
curl -s -X POST localhost:8080/api/v1/payments -H 'X-API-Key: demo-admin-key' \
     -H 'Content-Type: application/json' -d '{"amountMinor":1000,"currency":"INR"}'
curl -s -X POST localhost:8080/api/v1/payments/1/refunds -H 'X-API-Key: demo-refunder-key' \
     -H 'Idempotency-Key: order-42-refund-1' -H 'Content-Type: application/json' -d '{"amountMinor":250}'
```

## What I would do differently in production

* Replace `ddl-auto: update` with Flyway migrations.
* Run the tests against real PostgreSQL with Testcontainers, since H2 only approximates its locking.
* Move API keys to a secrets manager and add key rotation, or use OAuth 2.0 client credentials.
* Expire stored idempotency keys after a retention window, as payment APIs usually do.
