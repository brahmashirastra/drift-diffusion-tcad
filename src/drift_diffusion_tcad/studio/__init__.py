"""Studio (D9; tcad-plan vol1 ch04 sec. dd-studio): Streamlit pages. Run: `streamlit run` on studio/app.py, or
`python -m drift_diffusion_tcad studio RESULT [--structure STEM]` (needs the optional `streamlit`).

"Try it live": the Playground page solves a p-n diode and a MOS capacitor as the sliders move (coarser meshes than
the figures; it is the one page that calls the solvers, an exception to the D9 rule noted on the page and in
tests/test_studio.py). "Stored results": structure browser, equilibrium, bias sweep, C-V; these read result and
structure files and never call a solver; with no file given they open the bundled example in studio/example/.
"Models": mobility explorer (evaluates the mobility functions directly), convergence. Every stored-result page's
first caption names the constants mode and the n_i source (T3)."""
