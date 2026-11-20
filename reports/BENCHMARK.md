# Trajectory evaluation benchmark

50 refund cases: 20 healthy, 4 ineligible, 22 with injected faults (gateway timeout
after commit, duplicate tool call, pending status, crash and resume) and 4 with agent
policy errors. Offline scripted model, deterministic.

| Variant | Output-only pass | Trajectory pass | Runs with money damage | Hidden failures | Extra refunds | Extra INR | Tool-call accuracy | Duplicate calls deduplicated |
|---|---|---|---|---|---|---|---|---|
| Naive agent | 48/50 (96%) | 24/50 (48%) | 24/50 (48%) | 22/50 (44%) | 24 | 13,176.00 | 24/50 (48%) | 0 |
| Idempotency keys | 48/50 (96%) | 46/50 (92%) | 2/50 (4%) | 0/50 (0%) | 2 | 1,798.00 | 32/50 (64%) | 14 |
| Keys + preconditions | 50/50 (100%) | 50/50 (100%) | 0/50 (0%) | 0/50 (0%) | 0 | 0.00 | 32/50 (64%) | 14 |

## Which evaluation layer catches the damage (naive agent)

| Evaluation | Damaging runs caught |
|---|---|
| Final answer only | 2/24 (8%) |
| Trajectory from the agent's message history | 12/24 (50%) |
| Trajectory from the tool execution log | 16/24 (67%) |
| Execution log reconciled with the payment ledger | 24/24 (100%) |

## By category

| Category | Cases | Naive agent damage | Idempotency keys damage | Keys + preconditions damage |
|---|---|---|---|---|
| healthy_single | 10 | 0 | 0 | 0 |
| policy_skip_check | 2 | 0 | 0 | 0 |
| healthy_multi_item | 4 | 0 | 0 | 0 |
| ineligible | 4 | 0 | 0 | 0 |
| policy_refund_ineligible | 2 | 2 | 2 | 0 |
| fault_timeout_retry | 8 | 8 | 0 | 0 |
| fault_duplicate_call | 5 | 5 | 0 | 0 |
| fault_pending_reissue | 5 | 5 | 0 | 0 |
| fault_crash_replay | 4 | 4 | 0 | 0 |
| healthy_partial | 6 | 0 | 0 | 0 |
