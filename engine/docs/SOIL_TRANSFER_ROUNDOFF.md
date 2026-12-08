# Paired soil-transfer and flux-ledger candidate

Research candidate based on e4f64ca (R1.8.2 plus the mapped-soil extension). This changes soil arithmetic; it does not alter the R1.8.2 tag or any frozen/running source. No new release tag is issued here. Claude approved the mathematical approach on 1 November 2026; final implementation sign-off is separately recorded with test receipts.

## Problem and correction

Two completed Gurugram diagnostics exposed independent errors: repeated plain float32 scalar flux additions drifted over 0.69–2.32 million steps, and soil could credit a tiny infiltration amount whose subtraction rounded away from the surface depth. A 200-step flooded-state probe recorded 558.631 m3 of infiltration but only 539.085 m3 of actual surface removal.

The new default soil operator first forms an eligible demand from Horton capacity plus a signed pending request, capped by current surface water and soil room. It computes the representable new surface depth and credits only the actual depth difference to soil and its water ledger. If rounding would exceed soil room, one adjacent depth toward the original depth reduces that debit. Pending is eligible demand minus actual transfer; it is **not water**. Negative pending remains on a wet cell to repay an earlier rounded-up transfer. Pending clears on drying, inactive/zero-capacity soil and saturation. Reclip to current availability after any other operator changes depth.

Parameters and pending already use storage-area depth units. The prepared p/porosity conversion occurs exactly once upstream; this code introduces no second area conversion. All physical per-cell state stays float32. The additional per-cell state is one float32 pending request and is included in state_arrays/checkpoints. The original arithmetic remains available through conservative_transfer=False; its 200-step NumPy and Metal outputs and state were checked bitwise against the original e4f64ca module.

The coupled strict compensated-surface/LTS path already performs an explicit carried depth debit. It retains the former soil path to avoid applying two separate compensations. Production plain-field paths use the paired operator. Pending is reported as unrealised demand, never added to a mass-balance closure.

FluxLedger independently corrects scalar counters: float64 on CPU/CUDA and Kahan float32 on Metal, without modifying physical arrays. Lazy backends evaluate totals and carries alongside state. The coupled driver uses it, and an isolated Gurugram case copy uses it for source, boundary, infiltration and drain totals. Older case drivers must adopt this helper at campaign integration; merely importing the new engine does not rewrite their local counters. Per-node overflow/exchange diagnostic arrays retain their existing precision and are not substituted for the corrected scalar ledger.

## Evidence and limits

Evidence root on the coordinator:
`$PROJECT/bridge/night_20261101/gurugram_mass_diagnostic/`

- CPU fixtures cover 100,000 sub-ULP increments, signed pending, overshoot cap, external drainage, drying/rewetting and paired conservation.
- Metal and CUDA fused/reference fixtures cover actual transfers, storage limits and physical float32 state; existing soil/drain parity suites are also run.
- The corrected real Gurugram 200-step probe has soil residual -1.68e-6 m3, compared with +19.546 m3 before. It seeds saved final depths/node storage with unknown momenta/flows zero; it is not an exact event restart.
- Matched complete wet Gurugram steps, four A/B/B/A runs of 500 steps excluding first100: legacy3.0217 ms/step, paired3.0259 ms/step (ratio1.00138). Both arms use corrected scalar ledgers. Instrumented probe timings are not used for the performance claim.
- Full Mac and CUDA suite results and final Claude review are recorded separately after the source is frozen.

This correction does not retrospectively validate the completed Gurugram runs, prove observation skill, or explain every component of their whole-event residual. Existing surface atomic/float32 state variation remains. No event is silently relabelled or patched in place. New case configurations require normal source, soil, forcing and observation gates.
