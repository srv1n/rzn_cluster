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
updated_at: "2026-12-10T11:33:45Z"
state_rev: "sha256:b9cc89208373738baf272b1cbb3f642e16fb198a32cc5ca368584e25fbabe5ee"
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
| [[CLU-T-0001]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0002]] | ready | blocked_dependency | Wait for dependency CLU-T-0001 to reach done. |
| [[CLU-T-0003]] | ready | blocked_dependency | Wait for dependency CLU-T-0001 to reach done. |
| [[CLU-T-0004]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0005]] | ready | blocked_dependency | Wait for dependency CLU-T-0003 to reach done. |
| [[CLU-T-0006]] | ready | blocked_dependency | Wait for dependency CLU-T-0005 to reach done. |
| [[CLU-T-0007]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0008]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0009]] | ready | agent | Implement the contract, commit, then run tusker done. |
| [[CLU-T-0010]] | ready | blocked_dependency | Wait for dependency CLU-T-0003 to reach done. |
| [[CLU-T-0011]] | ready | blocked_dependency | Wait for dependency CLU-T-0002 to reach done. |
| [[CLU-T-0012]] | ready | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |
| [[CLU-T-0013]] | ready | blocked_dependency | Wait for dependency CLU-T-0012 to reach done. |
| [[CLU-T-0014]] | ready | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |
| [[CLU-T-0015]] | ready | blocked_dependency | Wait for dependency CLU-T-0012 to reach done. |
| [[CLU-T-0016]] | backlog | blocked_dependency | Wait for dependency CLU-T-0011 to reach done. |

## Recently completed

<!-- tusker:generated recently-completed -->

| Task | Accepted by | Closed at |
|---|---|---|
| _None._ |  | |
