# Package vs DEVSIM golden tables (regenerate: `python3 scripts/devsim_parity_report.py`)

Same nodes, same equations and constants: gate T9a = relative 1e-9 on the terminal current at every
bias (|J| <= 1e-20 at 0 V). Finest level vs DEVSIM's Richardson-extrapolated current: T10 = 1e-4.
Golden: research/1219/golden (DEVSIM 2.13.0, extended precision).

| group | mode | mobility | tau (s) | Auger | mesh levels (nodes) | worst rel vs DEVSIM, same nodes | zero-bias abs | finest vs extrapolated | verdict |
|---|---|---|---|---|---|---|---|---|---|
| b1_const | parity | const | 1e-8 | 0 | 1 (465), 2 (929), 4 (1857), 8 (3713), 16 (7425) | 4.0e-13 | 3.0e-22 | 1.4e-06 | pass |
| b4_diode_masetti | parity | masetti | 1e-8 | 0 | 1 (465), 2 (929), 4 (1857), 8 (3713) | 4.4e-13 | 1.6e-22 | 4.3e-06 | pass |
| b4_diode_masetti_canali_eq2 | parity | masetti_canali_eq2 | 1e-8 | 0 | 1 (465), 2 (929), 4 (1857), 8 (3713) | 5.0e-13 | 1.5e-22 | 1.5e-05 | pass |
| b4_diode_masetti_canali_tableI | parity | masetti_canali_tableI | 1e-8 | 0 | 1 (465), 2 (929), 4 (1857), 8 (3713) | 4.1e-13 | 1.5e-22 | 5.4e-06 | pass |
| b1_auger | parity | const | 1e-8 | 1 | 1 (465), 2 (929), 4 (1857), 8 (3713) | 4.2e-13 | 1.9e-22 | 4.2e-06 | pass |
| b4_resn_masetti | parity | masetti | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 1.6e-13 | 4.8e-11 (bar: floor, no gate) | 1.6e-13 | pass |
| b4_resn_masetti_canali_eq2 | parity | masetti_canali_eq2 | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 3.9e-13 | 4.8e-11 (bar: floor, no gate) | 3.7e-13 | pass |
| b4_resn_masetti_canali_tableI | parity | masetti_canali_tableI | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 2.8e-13 | 4.8e-11 (bar: floor, no gate) | 2.8e-13 | pass |
| b4_resp_masetti | parity | masetti | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 2.7e-13 | 2.1e-11 (bar: floor, no gate) | 2.7e-13 | pass |
| b4_resp_masetti_canali_eq2 | parity | masetti_canali_eq2 | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 3.8e-13 | 2.1e-11 (bar: floor, no gate) | 3.8e-13 | pass |
| b4_resp_masetti_canali_tableI | parity | masetti_canali_tableI | 1e-8 | 0 | 100 (101), 200 (201), 400 (401), 800 (801) | 3.2e-13 | 2.1e-11 (bar: floor, no gate) | 3.2e-13 | pass |
| d3_parity_srhoff | parity | const | 1e30 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.8e-13 | 1.7e-24 | 4.6e-07 | pass |
| d3_parity_tau1e-8 | parity | const | 1e-8 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.8e-13 | 8.1e-22 | 4.8e-07 | pass |
| d3_parity_tau1e-5 | parity | const | 1e-5 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.7e-13 | 1.9e-24 | 4.7e-07 | pass |
| d3_codata_srhoff | codata | const | 1e30 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.5e-13 | 8.5e-25 | 4.8e-07 | pass |
| d3_codata_tau1e-8 | codata | const | 1e-8 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.5e-13 | 3.2e-22 | 4.8e-07 | pass |
| d3_codata_tau1e-5 | codata | const | 1e-5 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.4e-13 | 7.8e-25 | 4.8e-07 | pass |
| d3_parity_tau1e-8_ct | parity | ct | 1e-8 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.7e-13 | 8.1e-22 | 4.8e-07 | pass |
| d3_parity_tau1e-8_masetti | parity | masetti | 1e-8 | 0 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.6e-13 | 8.1e-22 | 4.8e-07 | pass |
| d3_parity_tau1e-8_auger | parity | const | 1e-8 | 1 | 135 (136), 405 (406), 1215 (1216), 3645 (3646) | 4.8e-13 | 8.1e-22 | 4.8e-07 | pass |

B5 AC (ssac_diode.py, DEVSIM's nodes, 1 Hz): worst rel C vs DEVSIM 1.1e-12 (plan gate 1e-4, T9a 1e-9): pass

Overall: all pass.
