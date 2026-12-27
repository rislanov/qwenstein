# Numerical checks

[English](numerics.md) · [Русский](numerics_RU.md) · [Srpski](numerics_SR.md)

Compare token IDs, unpacked integers, lossless copies and deterministic restoration on the same schedule exactly. Reject nonfinite outputs. For floating-point comparisons keep the reference, precision, input and reduction order with the result. These limits apply only to the linked fixtures.

- [GDN](../src/engine/tests/c3_tests.rs) · `cosine >= 0.9999`, `rel_chunk <= 1.5 * rel_scalar + 1e-6`, `state_rel <= 1e-3`, `next_cosine >= 0.9999`, `next_rel <= 1e-3`, `ring_exact == cursor_exact == 1`.
- [QSA](../src/engine/tests/c4_tests.rs) allows a different selection only near the cutoff. The gap between ranks 512 and 513 and every changed group's distance from score 512 must each be below `1e-4 * abs(sorted[511])`.
- [MoE](../src/engine/tests/c5_tests.rs) requires unique experts. Compare weights by ID when sets match. A set difference requires `0 <= boundary_gap < 1e-4`. The [single miss](../src/engine/tests/c6_tests.rs) test requires `relL2 <= 1e-4`.

For final quality, report full-vocabulary KL(reference‖candidate), its tail, top-1 agreement by reference margin and tool failures. Preserve [regression digests](../tests/regression/reference.json) on divergence. Trace the first differing position before considering a reference change.
