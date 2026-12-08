# R1.8 scoped release sign-off

User direction, 30 October 2026: finish the work instead of repeated small issue/approval cycles.
Codex owns release metadata and the local annotated tag. No push, deployment or case rerun is included.

Reviewed candidate: b9fa2920dd21896c0e88568a47f9432081adc180.
Qualified hydraulic engine: cfd5f3481f6ae7fe753fa1da268c06840f44d8ff (54 tracked source files).
Release changes: version 1.8.0rc1 -> 1.8.0, release notes and this sign-off record only.
No hydraulic code or kernel change follows the independent review.

## Claude

Claude lab_research_v2, session 52435bdd-b058-4a33-8953-28cf8f8ae8fa:
"CLAUDE FINAL SIGN-OFF: R1.8 (scoped). SIGNED, no blocker."

The verbatim reply is retained at
`$HOME/.local/share/codex-claude-bridge/replies/r18_release_final_signoff.txt`.
Its approval covers the existing constant-bed default, experimental smooth-bed linear option,
compensated long-run ledgers, stated unresolved raster limits and deferred intermodel work.
The release notes state the actual guard formula semantics: Fr>=1 alone is insufficient to
disable HLLC at equal star depths. This corrects a shorthand in the peer reply, not the engine.

## Codex

Codex task 01a15ee7-576e-7692-90f7-248993cf03c0 signs off the same declared scope on the
independent analytical, parity, conservation and source-integrity evidence. The optional
linear raster-bank failure is retained and excluded from production recommendations.
The new option is not made the default to turn a failing configuration into a passing claim.

The release tag additionally requires the complete Mac pre-push and DGX CUDA suites to
pass on the final version/metadata commit. Their commit-qualified XML, execution logs,
collection inventories and source-integrity receipts are saved in the audit folder:
`$HOME/Documents/FloodAstraPlus-codex-conveyance/diagnostics/release_r18/`.
Historical candidate checks remain separate from final full-suite gates. No test is
silently excluded or assertion relaxed for release.

## Scope

- Default terrain representation: constant. Its coarse smooth-bowl phase limit remains.
- Linear representation: optional and experimental for smooth-bed research; general raster use is unqualified.
- Long GPU runs: compensated depth accounting required for the strict volume ledger.
- No field-case accuracy claim follows from synthetic controls. New case outputs need tagged reruns.
- Tag: local and annotated, never moved; no main push, production deployment or automatic case migration.
