# Disputes

Choices where sources or references disagree. The first column is the item, the second the default, the third the other
value. Open conflicts keep their id in the planning repository (not public).

| Item | Default | Other value | Effect |
| --- | --- | --- | --- |
| $`\varepsilon_{Si}`$ in `codata2022` (C-49) | 11.7 | 11.9 | permittivity 1.7 % higher; depletion widths 0.8 % smaller, capacitances 1.7 % higher |
| $`n_i`$ at 300 K (C-19) | `1.0e10` cm$`^{-3}`$ (locked) | `9.65e9` (Altermatt bundle, not implemented) | runs with $`9.65\times10^9`$ outside its full bundle are 8-12 % low; refused with `klaassen` narrowing |
| Canali set (C-40d) | `eq2` | `tableI` | sets differ by 10 % (electrons) and 1 % (holes) at $`N`$ = 1e17 cm$`^{-3}`$, $`F`$ = 1e4 V/cm |
| Arora reprint | `selberherr` | `comsol` | up to 7 % in mobility |
| Masetti boron $`\alpha`$, $`p_c`$ (C-07) | 0.719, 9.23e16 (second-hand) | none; a clean scan of Masetti's Table I would settle it | hole mobility near $`N_{ref}`$; 0.719 and 9.23e16 reproduce the printed 160.3 |
| Klaassen donor row | `species` (phosphorus or arsenic by dopant) | `devsim` (arsenic for every donor) | 17-23 % lower electron mobility on phosphorus at 1e20 cm$`^{-3}`$ |
| Mobility driving force | `efield` | `qf` | refused in Newton; with the field model on, `efield` lowers the diode current 7-13 % |
| DEVSIM low-frequency AC (C-37) | reported | | informative only, not a gate |
| 20 $`\mu`$m diode low-frequency conductance (C-16) | closed as rounding of contact-edge current extraction (DD-22) | | none on the result |
