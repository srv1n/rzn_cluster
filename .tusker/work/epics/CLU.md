---
schema: "tusker.epic/v7"
kind: "epic"
id: "CLU"
project: "rzn_cluster"
title: "rzn_cluster v1 rewrite"
status: "ready"
owner: "human:sarav"
priority: "p2"
domains: []
spec_refs:
  - "docs/SPEC-v1-fable.md"
next_task_number: 1
next_gate_number: 1
next_decision_number: 1
created_at: "2026-12-10T11:32:29Z"
updated_at: "2026-12-10T12:52:17Z"
state_rev: "sha256:41c6574bc06f0422ae41edd4bb1e2613ec86046d403a51cc08146eb922d8516f"
capsule:
  skip_when: "Skip when you need a specific task contract, proof row, gate, or attempt."
  use_when: "Use to triage this workstream's scope, active tasks, and durable direction."
  what: "CLU epic: rzn_cluster v1 rewrite."
---

# CLU · rzn_cluster v1 rewrite

## Thesis

Build stories S3-S17 of docs/SPEC-v1-fable.md section 8, under the owner rulings of section 12

## Success criteria

- [ ] Define success criteria.

## Current decision

TBD.

## Open gates

<!-- tusker:generated open-gates -->

| Gate | Owner | Blocks | Action |
|---|---|---|---|
| _None._ |  |  |  |

## Active work

<!-- tusker:generated active-work -->

| Task | Status | Next owner | Next action |
|---|---|---|---|
| [[CLU-T-0005]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0006]] | ready | blocked_dependency | Wait for dependency CLU-T-0005 to reach done. |
| [[CLU-T-0010]] | ready | blocked_dependency | Wait for dependency CLU-T-0005 to reach done. |
| [[CLU-T-0011]] | ready | blocked_dependency | Wait for dependency CLU-T-0006 to reach done. |
| [[CLU-T-0012]] | ready | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |
| [[CLU-T-0013]] | ready | blocked_dependency | Wait for dependency CLU-T-0012 to reach done. |
| [[CLU-T-0014]] | ready | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |
| [[CLU-T-0015]] | ready | blocked_dependency | Wait for dependency CLU-T-0012 to reach done. |
| [[CLU-T-0016]] | backlog | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |

## Recently completed

<!-- tusker:generated recently-completed -->

| Task | Accepted by | Closed at |
|---|---|---|
| [[CLU-T-0001]] |  | 2026-12-10T12:51:19Z |
| [[CLU-T-0002]] |  | 2026-12-10T12:51:22Z |
| [[CLU-T-0003]] |  | 2026-12-10T12:52:17Z |
| [[CLU-T-0004]] |  | 2026-12-10T12:51:22Z |
| [[CLU-T-0007]] |  | 2026-12-10T12:51:22Z |
| [[CLU-T-0008]] |  | 2026-12-10T12:51:22Z |
| [[CLU-T-0009]] |  | 2026-12-10T12:51:22Z |
