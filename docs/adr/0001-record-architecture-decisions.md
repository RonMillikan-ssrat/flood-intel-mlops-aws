# ADR 0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-12-19

## Context

This project is built as if by the first dedicated software engineer on a small science team.
Decisions made now (tooling, data formats, orchestration) will outlive the reasons for them unless
those reasons are written down. Scientists joining later need to see *why* the system looks as it does.

## Decision

Significant decisions are recorded as short Architecture Decision Records in `docs/adr/`,
numbered in order, using the sections Context, Decision, and Consequences. A superseded ADR is
kept and marked as superseded, not deleted.

## Consequences

- Each phase that makes a structural choice adds an ADR.
- Reviewers can disagree with a recorded decision by proposing a new ADR, not by silently changing code.
