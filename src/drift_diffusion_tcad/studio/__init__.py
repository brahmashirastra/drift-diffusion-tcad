"""Studio (D9; tcad-plan vol1 ch04 sec. dd-studio): six Streamlit pages that read result and structure files and
never call a solver. Run: `python -m drift_diffusion_tcad studio RESULT [--structure STEM]` (needs the optional
`streamlit`). Pages: structure browser, equilibrium, bias sweep, C-V, mobility explorer (evaluates the mobility
functions directly, the one page that calls package code), convergence. Every page's first caption names the
constants mode and the n_i source (T3)."""
