# Trajectory Evaluation Agent

A refund agent can say "Refund done" while the trace shows the refund tool ran twice. The
answer is true, the customer was paid twice, and an output-only evaluation passes it.

This project evaluates the **trajectory**: which tools ran, in what order, how many times, and
what actually happened in the system of record. It also ships the fix: **idempotency keys** on
every side effect, the way Stripe handles payment retries.

**Result on a 50-case benchmark (offline, deterministic):**

| Variant | Final answer looks right | Runs with money damage | Hidden failures | Extra refunds |
|---|---|---|---|---|
| Naive agent | 48/50 | 24/50 (48%) | 22/50 (44%) | 24 (INR 13,176) |
| Idempotency keys | 48/50 | 2/50 (4%) | 0 | 2 |
| Keys + preconditions | 50/50 | 0/50 | 0 | 0 |

Output-only grading caught 2 of the 24 damaging runs. Trajectory evaluation reconciled with the
payment ledger caught all 24.

![Output vs trajectory](reports/output_vs_trajectory.png)

## What is inside

```
agent (LangGraph) --tools--> payment client --Idempotency-Key--> payment provider (FastAPI)
      |                          | retries only with a key            | ledger: charges, refunds,
      |                          |                                    | idempotency keys (PostgreSQL)
      +--> execution log (every tool call, written as it runs, survives crashes)
                       |
                       v
      trajectory evaluator: invariants + reference checks + ledger reconciliation
```

- **Refund agent** (LangGraph): lookup_order, check_refund_eligibility, issue_refund,
  get_refund_status, notify_customer, escalate_to_human. Offline scripted model, or OpenAI and
  Anthropic through LangChain.
- **Payment provider** (separate FastAPI service): Stripe-style `Idempotency-Key` header, replay
  with `Idempotent-Replayed: true`, 422 on key reuse with different parameters, refund cap,
  integer paise, key and refund written in one transaction.
- **Idempotency key design**: `sha256(refund | case | order | line item)`. The key is the
  business intent, not the HTTP request. Amount is excluded on purpose, so a retry with a
  different amount is rejected instead of paid. Different items get different keys, so
  multi-item refunds still work.
- **Trajectory evaluator**: reference-free invariants for production (no double side effect,
  eligibility before refund, amount within limit, trace agrees with ledger, no false success
  claim) and reference checks for CI (tool-call accuracy, order, counts, precision and recall,
  an `agentevals` strict match, expected refunds, final answer).
- **Benchmark**: 50 cases with injected faults: gateway timeout after commit, duplicate tool
  call in one turn, "pending" status, crash after the payment and resume, plus agent policy
  errors.

## Which evaluation layer catches the damage (naive agent, 24 damaging runs)

| Evaluation | Caught |
|---|---|
| Final answer only | 2 (8%) |
| Trajectory from the agent's message history | 12 (50%) |
| Trajectory from the tool execution log | 16 (67%) |
| Execution log reconciled with the payment ledger | 24 (100%) |

A timeout after commit looks like one failed call and one success in every trace; only the
ledger shows two refunds. A crash and resume drops the first call from the agent's own history;
the execution log keeps it.

## Quick start

```bash
make install
make test                    # unit, agent, API, benchmark tests; PostgreSQL tests with a DB URL
make eval                    # benchmark -> reports/, fails if damage gets through
trajeval serve               # agent API, Swagger UI at http://localhost:8000/docs
docker compose up --build    # agent + payment provider + PostgreSQL + Prometheus + Grafana
```

Try the double refund through the API (fault injection is allowed outside prod):

```bash
curl -s -X POST localhost:8000/v1/runs -H 'content-type: application/json' -d '{
  "message": "Hi, I'"'"'m Meera Nair. The Running socks from order OD1023 arrived damaged. Please refund it.",
  "safety": {"idempotency_keys": false, "preconditions": false},
  "faults": {"timeouts_after_commit": 1}}'
# final_answer says the refund is done; ledger_refunds has 2 rows; evaluation.no_damage is false
```

Evaluate any agent's trace (OpenAI-format messages or a list of steps):

```bash
curl -s -X POST localhost:8000/v1/evaluate -H 'content-type: application/json' \
  -d '{"messages": [...], "ledger": [...], "spec": {...}}'
trajeval score trace.json --spec spec.json --ledger ledger.json   # exits 1 on failure, for CI
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/runs` | run the agent; returns final answer, trajectory, ledger refunds, evaluation |
| POST | `/v1/runs/{id}/resume` | resume a run that crashed mid-step (any replica) |
| GET | `/v1/runs`, `/v1/runs/{id}` | list and inspect runs |
| POST | `/v1/evaluate` | stateless trajectory evaluation for any agent |
| GET | `/v1/examples` | benchmark prompts with specs |
| GET | `/healthz`, `/readyz`, `/metrics` | probes and Prometheus |

## Production notes

- PostgreSQL for the ledger, run table, execution log and LangGraph checkpoints. Verified with two
  agent replicas: a run that crashed on one finished on the other with one refund.
- Twelve concurrent requests with the same key across three ledger instances moved money once.
- Schema setup uses polled `pg_try_advisory_lock`. A blocking advisory lock deadlocked against
  the checkpointer's `CREATE INDEX CONCURRENTLY` when replicas booted together; a regression test
  covers it.
- Alerts page on any critical finding (money damage) and on trace and ledger disagreement.
- CI fails the build if the shipped configuration lets any damage through, or if the evaluator
  stops catching every damaging run in the naive variant.

## Limitations

- The benchmark uses a scripted agent with injected faults, so the numbers show the mechanism,
  not a live model's error rate. Run `trajeval eval --provider openai --model <name>` to
  measure a real model on the same cases.
- Cases refund the lowest-priced item so a duplicate stays under the provider's refund cap; a
  duplicate of a large item would be blocked by the cap instead.
- Only refunds use idempotency keys; customer notifications can still be sent twice.
