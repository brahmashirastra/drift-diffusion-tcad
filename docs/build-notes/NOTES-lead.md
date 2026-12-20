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

- D1 test_ruiz_norms: SPEC "1e-8 after 30 sweeps" was not reached by the guide's own run either (d13_numerics.py
  stops at its 30-sweep cap). On the 401-node diode at 0.5 V: 2.7e-8 after 30 sweeps, 6.9e-9 after 60; cond
  3.3e16 -> 7.1e5. Test gates 1e-7 at 30 and 1e-8 at 60.
- D1 test_newton_bias_jump: our driver takes 0 -> 0.8 V in 8 (armijo) and 9 (bank_rose) iterations (guide 9 and 13).
  Bank-Rose needs a scaled residual norm: with the plain cm^-2 norm (|g| ~ 4e22) its first reduced step is
  t = 1/(1 + |g|) ~ 2e-23 and the search stalls. Damping norm default: 2-norm of the row-scaled residual.

## Still to do (lead)
- (done) DD-level D1 rows in tests/test_dd_kernels.py.
