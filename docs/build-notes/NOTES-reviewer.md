# NOTES-reviewer

Ready to merge (lead):
- `tests/derivations/device.py`: independent mpmath/SymPy derivations (thermal voltage, contact potential and
  densities, Bernoulli series and identity, V_bi, exact junction peak field 45319.534 V/cm, depletion estimate, MOS
  closed forms codata + parity, Q_f and mobile-ion shifts, parallel dielectric). No package import.
- `tests/test_derivations_vs_code.py`: code vs derivation (D0 rows now; more as modules land), plus derivations vs
  quoted SPEC digits (all pass, so the SPEC numbers for D2 peak field, D5 closed forms and charge shifts are confirmed
  independently).
- `specs/D0..D9_*.md` + `specs/README.md`: one spec per milestone = overriding corrections (verify list) + SPEC rows +
  build guide.

Review findings: /mnt/project-files/device-build/REVIEW.md (newest first) and coverage table.
Tip for everyone: DEVSIM imports only with `DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3`; without it conftest
silently skips every `devsim`-marked test.
