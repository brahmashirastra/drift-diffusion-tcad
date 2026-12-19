"""Command line (D9 tooling): `python -m drift_diffusion_tcad <command>`.

  run RECIPE [-o STEM] [--figures] [--no-states]   process structure file in, device result pair out (recipe.py)
  inspect STRUCTURE [--thermal-history FILE]        read a process structure file with every contract check and
                                                    print what the device would use (doses, x_j, oxide, Q_f rule)
  figures RESULT [-o DIR] [--usetex]                paper-style figures of a result pair (figures.py)
  studio [RESULT] [--structure STEM]               open the Streamlit studio on a result (needs streamlit)

Exit status 0 on success, 2 on a refusal (bad input, contract break), 1 on any other error.
"""
from __future__ import annotations

import argparse
import json
import sys

from .errors import RefusalError


def _inspect(args) -> dict:
    from .io.structure_reader import read_structure
    s = read_structure(args.structure, thermal_history=args.thermal_history)
    q = s.oxide_charge()
    return {"dimension": s.dimension, "schema": s.schema_version, "producer": s.provenance.get("producer"),
            "species": {k: {"type": s.dopant_types[k], "dose_cm2": s.doses[k]} for k in s.species},
            "background": s.background, "oxide_thickness_nm": s.t_ox * 1e7, "oxide_known": s.oxide_known,
            "junction_depths_nm": [v * 1e7 for v in s.junction_depths()],
            "dose_lost_to_oxide_cm2": s.dose_lost_to_oxide, "Qf_cm2": q["Qf"], "Qf_high_cm2": q["Qf_high"],
            "Qf_rule": q["rule"], "warnings": s.warnings + q["warnings"],
            "file_warnings": s.provenance.get("file_warnings")}


def _studio(args) -> int:
    import os
    import subprocess
    from pathlib import Path

    app = Path(__file__).parent / "studio" / "app.py"
    env = dict(os.environ)
    if args.result:
        env["DDTCAD_RESULT"] = str(Path(args.result).resolve())
    if args.structure:
        env["DDTCAD_STRUCTURE"] = str(Path(args.structure).resolve())
    cmd = [sys.executable, "-m", "streamlit", "run", str(app)]
    if args.print_command:
        print(" ".join(cmd))
        return 0
    return subprocess.call(cmd, env=env)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m drift_diffusion_tcad", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a device recipe")
    r.add_argument("recipe")
    r.add_argument("-o", "--output", help="result stem (default from the recipe)")
    r.add_argument("--figures", action="store_true", help="also draw the paper-style figures")
    r.add_argument("--no-states", action="store_true", help="do not store the state at every bias")
    i = sub.add_parser("inspect", help="check and summarise a process structure file")
    i.add_argument("structure")
    i.add_argument("--thermal-history")
    f = sub.add_parser("figures", help="draw figures from a result pair")
    f.add_argument("result")
    f.add_argument("-o", "--outdir")
    f.add_argument("--usetex", action="store_true", help="typeset with LaTeX (needs LaTeX + cm-super)")
    s = sub.add_parser("studio", help="open the studio (Streamlit) on a result pair")
    s.add_argument("result", nargs="?")
    s.add_argument("--structure")
    s.add_argument("--print-command", action="store_true", help="print the streamlit command instead of running it")
    args = p.parse_args(argv)
    if args.cmd == "studio":
        return _studio(args)
    try:
        if args.cmd == "run":
            from .recipe import run_recipe
            out = run_recipe(args.recipe, output=args.output, keep_states=not args.no_states)
            print(json.dumps({"result": str(out["result"]), "summary": out["summary"]}, indent=2, default=str))
            if args.figures:
                from .figures import figures_from_result
                figs = figures_from_result(out["result"])
                print(json.dumps({k: v["paths"] for k, v in figs.items()}, indent=2))
        elif args.cmd == "inspect":
            print(json.dumps(_inspect(args), indent=2, default=str))
        else:
            from .figures import figures_from_result
            figs = figures_from_result(args.result, args.outdir, usetex=bool(args.usetex))
            print(json.dumps({k: v["paths"] for k, v in figs.items()}, indent=2))
    except RefusalError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":       # pragma: no cover
    sys.exit(main())
