# NOTES-lead

## Done on main
- Skeleton, constants modes (codata2022, devsim_parity), materials registry, n_i bundle check, Markowich scaling.
- D1 kernels: Bernoulli (5 branches), Taylor Jacobian checker, Ruiz, armijo + positivity cap, Bank-Rose, generic Newton.
- Tests: test_constants, test_scaling, test_bernoulli, test_jacobian, test_equilibrate, test_damping.

## SPEC targets that needed a correction (evidence)
- D0 test_contact_minority_stable: SPEC quotes n = 100, 1e4, 1e5 (= n_i^2/|N|). The exact root of n - p = C,
  n p = n_i^2 is 9999.99999999 at -1e16 and 99999.99999 at -1e15 (mpmath 50 digits), 1e-12 and 1e-10 away from the
  quoted values, so a 1e-14 gate on the quoted values cannot pass for a correct code. Test gates 1e-14 against the
  exact root and 1e-9 against the quoted values.
- D1 test_ruiz_solution_unchanged: SPEC bound "1e3 eps cond_scaled" is below its own measured 4.1e-7 (cond_scaled
  ~1e6 gives 2.2e-7). Following the D1 guide sec. 4, the gate is the relative residual < 1e-12 of both solves.
- D1 Bank-Rose: SPEC (K starts 0) and the D1 guide (K0 = 1e6 placeholder, C-17) differ; code follows SPEC (K = 0).

## Still to do (lead)
- test_jacobian_taylor, test_ruiz_norms, test_newton_bias_jump on the assembled DD system once dd/ is merged.
