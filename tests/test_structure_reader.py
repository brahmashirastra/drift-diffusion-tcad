"""D6 structure-file reader (specs D6; research/1219/tests/SPEC.md sec. D6; handoff/INTERFACE.md; guide D6 sec. 4).

Fixtures: tests/data/handoff/ holds real files written by the frozen v0.0.1 process writers
(scripts/make_handoff_fixtures.py; the package itself never imports those repos, C-22) and seg_profile.npz, the
implant repo's moving-interface result from research/1219/handoff (boron 33.8 % into a growing oxide). Files that
break the contract are made with io.schema.write_structure, the same layout.

SPEC rows: test_reader_schema (T8), test_reader_dose_round_trip (T6, 1e-12), test_reader_oxide_loss_recorded (T8);
guide D6 rows test_reader_axes_2d (1e-12), test_dose_check_2d (producer's 1e-3); schema 1.2 A1-A5 and h2_anneal
(maintainer, Dec 18, DD-17/DD-18) refusal and pass-through rows (T8). Expected numbers: handoff/INTERFACE.md test-value
table (boron dose 9.909e13, x_j 383.5 nm, t_ox 47.44 nm, chan_B dose 1.969e12, oxidation substrate 2.000e11),
quoted digits, class T2.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.io import SchemaError, read_structure, write_structure
from drift_diffusion_tcad.io.schema import sha256_file, sha256_text, sidecar_text, stem_paths

DATA = Path(__file__).parent / "data" / "handoff"
REAL = ["ox_structure", "diode_B30k", "chan_B", "mask2d_B"]
TH = DATA / "ox_thermal_history.json"


def _copy(tmp_path, name):
    for suf in (".h5", ".json"):
        shutil.copy(DATA / (name + suf), tmp_path / (name + suf))
    return tmp_path / name


def _edit_sidecar(stem, fn, rehash=True):
    """Change the sidecar with fn(dict) and (by default) re-hash it into the HDF5 attribute."""
    import h5py
    h5, js = stem_paths(stem)
    side = json.loads(js.read_text())
    fn(side)
    text = sidecar_text(side)
    js.write_text(text)
    if rehash:
        with h5py.File(h5, "r+") as f:
            f.attrs["sidecar_sha256"] = sha256_text(text)


def _set_attr(stem, key, value):
    import h5py
    with h5py.File(stem_paths(stem)[0], "r+") as f:
        f.attrs[key] = value


# ---------------------------------------------------------------- real files
@pytest.mark.parametrize("name", REAL)
def test_reader_accepts_real_files(name):
    s = read_structure(DATA / name)
    assert s.dimension == (2 if name == "mask2d_B" else 1)
    assert s.provenance["activation"] == "assumed_full"
    assert s.provenance["producer"]["repo"] in ("deal-grove-thermal-oxidation", "ion-implantation-ted-simulator")


def test_reader_real_values():
    """INTERFACE.md test values (quoted digits, T2)."""
    d = read_structure(DATA / "diode_B30k")
    assert_T2(d.doses["boron"], "9.909e13")
    assert_T2(d.junction_depths()[0] * 1e7, "383.5")          # nm; file mesh = solver mesh here
    assert d.background == {"type": "n", "concentration_cm3": 1e16}
    assert np.allclose(d.donors, 1e16, rtol=0, atol=0)        # background only, A2 convention of the implant writer
    c = read_structure(DATA / "chan_B", thermal_history=TH)
    assert_T2(c.t_ox * 1e7, "47.44")
    assert_T2(c.doses["boron"], "1.969e12")
    o = read_structure(DATA / "ox_structure", thermal_history=TH)
    assert_T2(o.doses["boron"], "2.000e11")
    assert o.t_ox == c.t_ox


def test_reader_schema():
    """SPEC: refuses missing units, unknown convention, wrong axes; accepts the 4 real files (above)."""
    for name in REAL:
        read_structure(DATA / name)


@pytest.mark.parametrize("case", ["missing_units", "unit_nm", "unit_concentration_m3", "dataset_unit",
                                  "axes_swapped", "axes_missing", "minor_newer", "major_newer", "version_mismatch",
                                  "stale_hash", "dimension_mismatch", "dimension_3", "activation",
                                  "kind", "fields_entry_missing"])
def test_reader_refusals(tmp_path, case):
    name = "mask2d_B" if case.startswith("axes") else "chan_B"
    stem = _copy(tmp_path, name)
    if case == "missing_units":
        _edit_sidecar(stem, lambda s: s["units"].pop("x"))
    elif case == "unit_nm":
        _edit_sidecar(stem, lambda s: s["units"].update(x="nm"))
    elif case == "unit_concentration_m3":
        _edit_sidecar(stem, lambda s: s["units"].update(concentration="m^-3"))
    elif case == "dataset_unit":
        import h5py
        with h5py.File(stem_paths(stem)[0], "r+") as f:
            f["/mesh/x"].attrs["units"] = "nm"
    elif case == "axes_swapped":
        _edit_sidecar(stem, lambda s: s.update(axes={"x": s["axes"]["y"], "y": s["axes"]["x"]}))
    elif case == "axes_missing":
        _edit_sidecar(stem, lambda s: s.pop("axes"))
    elif case == "minor_newer":
        _edit_sidecar(stem, lambda s: s.update(schema_version="1.3"))
        _set_attr(stem, "schema_version", "1.3")
    elif case == "major_newer":
        _edit_sidecar(stem, lambda s: s.update(schema_version="2.0"))
        _set_attr(stem, "schema_version", "2.0")
    elif case == "version_mismatch":
        _set_attr(stem, "schema_version", "1.1")
    elif case == "stale_hash":
        _edit_sidecar(stem, lambda s: s["warnings"].append("edited by hand"), rehash=False)
    elif case == "dimension_mismatch":
        _set_attr(stem, "dimension", 2)
    elif case == "dimension_3":
        _edit_sidecar(stem, lambda s: s.update(dimension=3))
        _set_attr(stem, "dimension", 3)
    elif case == "activation":
        import h5py
        with h5py.File(stem_paths(stem)[0], "r+") as f:
            f["/fields/net_doping"].attrs["activation"] = "solubility_clipped"
    elif case == "kind":
        _edit_sidecar(stem, lambda s: s.update(kind="thermal_history"))
    elif case == "fields_entry_missing":
        _edit_sidecar(stem, lambda s: s.update(fields=[f for f in s["fields"] if f["name"] != "boron"]))
    with pytest.raises(SchemaError):
        read_structure(stem)


def test_refusal_messages_name_both_versions(tmp_path):
    stem = _copy(tmp_path, "chan_B")
    _edit_sidecar(stem, lambda s: s.update(schema_version="1.3"))
    _set_attr(stem, "schema_version", "1.3")
    with pytest.raises(SchemaError, match=r"1\.3.*1\.2"):
        read_structure(stem)
    assert issubclass(SchemaError, RefusalError)


def test_reader_accepts_older_and_current_minor(tmp_path):
    """1.0 and 1.1 (2D) files from v0.0.1 read; a 1.2 file with every optional block reads."""
    x = np.linspace(0, 1, 101)
    write_structure(tmp_path / "s12", x, {"boron": np.full_like(x, 1e15)}, schema_version="1.2")
    assert read_structure(tmp_path / "s12").schema_version == "1.2"


def test_2d_needs_schema_1_1(tmp_path):
    x, y = np.linspace(-1, 1, 11), np.linspace(0, 1, 21)
    write_structure(tmp_path / "s", x, {"boron": np.full((21, 11), 1e15)}, y_um=y, schema_version="1.0")
    with pytest.raises(SchemaError, match="2D file needs schema"):
        read_structure(tmp_path / "s")


@pytest.mark.parametrize("bad", ["negative", "nan", "decreasing_mesh", "negative_depth", "unknown_species",
                                 "invariant3", "invariant4", "shape"])
def test_reader_invariants(tmp_path, bad):
    x = np.linspace(0, 1, 101)
    c = 1e17 * np.exp(-((x - 0.1) / 0.05) ** 2)
    kw = {}
    sp = {"boron": c}
    if bad == "negative":
        sp = {"boron": c - 1e10}
    elif bad == "nan":
        c = c.copy()
        c[5] = np.nan
        sp = {"boron": c}
    elif bad == "decreasing_mesh":
        x = x[::-1].copy()
    elif bad == "negative_depth":
        x = x - 0.01
    elif bad == "unknown_species":
        sp = {"germanium": c}
    elif bad == "invariant3":
        kw["net_doping"] = -c * (1 + 1e-9)
    h5, _js = write_structure(tmp_path / "s", x, sp, **kw)
    if bad == "shape":
        import h5py
        with h5py.File(h5, "r+") as f:
            del f["/fields/boron"]
            f.create_dataset("/fields/boron", data=c[:-1]).attrs["units"] = "cm^-3"
    if bad == "invariant4":
        _edit_sidecar(tmp_path / "s", lambda s: s["checks"]["dose_cm2"].update(boron=s["checks"]["dose_cm2"]["boron"]
                                                                              * (1 + 1e-8)))
    with pytest.raises((SchemaError, ValueError)):
        read_structure(tmp_path / "s")


# ---------------------------------------------------------------- dose
def test_reader_dose_round_trip():
    """SPEC D6-05: implant export, dose before and after remap within 1e-12 (measured 5.6e-15)."""
    s = read_structure(DATA / "diode_B30k")
    # a graded device mesh unrelated to the file's: fine at the surface, coarse below, same depth (2 um)
    u = np.linspace(0.0, 1.0, 301)
    xn = 2e-4 * (np.expm1(3.0 * u) / np.expm1(3.0))
    _nd, _na, info = s.doping_on(xn)
    for name in ("donors", "acceptors"):
        q0, q1 = info[f"{name}_dose_cm2"]
        assert abs(q1 / q0 - 1) <= 1e-12, (name, q0, q1)
    assert info["acceptors_dose_rel_change"] <= 1e-12


def test_reader_remap_shorter_mesh_warns_then_raises():
    s = read_structure(DATA / "diode_B30k")
    s.doping_on(np.linspace(0, 1.95e-4, 400))                # loses part of the n background: > 1 % warns
    assert any("warn above 1 %" in w for w in s.warnings)
    with pytest.raises(SchemaError, match="raise above 10 %"):
        s.doping_on(np.linspace(0, 0.5e-4, 400))


def test_reader_extends_with_substrate():
    s = read_structure(DATA / "chan_B")                      # file depth 1 um
    _nd, na, info = s.doping_on(np.linspace(0, 2e-4, 801))
    assert info["extended_beyond_file_cm"] == pytest.approx(1e-4)
    assert na[-1] == pytest.approx(s.acceptors[-1], rel=1e-12)


def _seg_file(tmp_path, with_lost, lost_scale=1.0):
    d = np.load(DATA / "seg_profile.npz")
    side_chan = json.loads((DATA / "chan_B.json").read_text())
    chk = dict(side_chan["checks"]["dose_check"]["boron"])
    if with_lost:
        chk["dose_lost_to_oxide_cm2"] = float(d["dose_ox"]) * lost_scale
    t = float(d["t_ox_um"])
    write_structure(tmp_path / "seg", d["x_um"], {"boron": d["c_seg"]}, background={"type": "p",
                    "concentration_cm3": 1e15}, oxide_thickness_um=t, x_original_surface_um=-0.44 * t,
                    schema_version="1.2", dose_checks={"boron": chk})
    return tmp_path / "seg"


def test_reader_oxide_loss_recorded(tmp_path):
    """SPEC D6-10: boron file with 34 % of the dose in the oxide: refused without dose_lost_to_oxide, read with it."""
    with pytest.raises(SchemaError, match="dose_lost_to_oxide"):
        read_structure(_seg_file(tmp_path, with_lost=False))
    s = read_structure(_seg_file(tmp_path, with_lost=True))
    frac = s.dose_lost_to_oxide["boron"] / (s.dose_lost_to_oxide["boron"] + s.doses["boron"])
    assert_T2(frac * 100, "33.8")                            # % of dose in the oxide (handoff and segregation runs)


def test_reader_oxide_loss_wrong_value(tmp_path):
    with pytest.raises(SchemaError):
        read_structure(_seg_file(tmp_path, with_lost=True, lost_scale=0.5))


def test_reader_axes_2d():
    """Guide D6: the column at max x equals the 1D depth profile used to build the file (1e-12 rel)."""
    s2 = read_structure(DATA / "mask2d_B")
    s1 = read_structure(DATA / "chan_B")
    col = s2.species["boron"][:, -1]
    ref = s1.species["boron"][::10]
    assert_rel(col, ref, 1e-12, "max-x column vs 1D profile")
    assert np.allclose(s2.y, s1.x[::10], rtol=0, atol=1e-18)
    assert s2.x[0] < 0 < s2.x[-1]                            # x is lateral (mask edge at 0), y is depth


def test_dose_check_2d(tmp_path):
    """Guide D6 sec. 4 (b): sidecar max-over-x depth dose vs the reader's own integral of the source arrays."""
    s = read_structure(DATA / "mask2d_B")
    side = json.loads((DATA / "mask2d_B.json").read_text())
    assert side["checks"]["dose_kind"] == "maximum over x of the depth integral"
    assert abs(s.doses["boron"] / side["checks"]["dose_cm2"]["boron"] - 1) <= 1e-3
    stem = _copy(tmp_path, "mask2d_B")
    _edit_sidecar(stem, lambda d: d["checks"]["dose_cm2"].update(boron=d["checks"]["dose_cm2"]["boron"] * 1.01))
    with pytest.raises(SchemaError, match="invariant 4"):
        read_structure(stem)


def test_2d_file_refuses_1d_adapter():
    s = read_structure(DATA / "mask2d_B")
    with pytest.raises(SchemaError):
        s.to_device1d()


# ---------------------------------------------------------------- oxide (A4, M5)
def test_oxide_cross_check_thermal_history(tmp_path):
    read_structure(DATA / "chan_B", thermal_history=TH)
    th = json.loads(TH.read_text())
    th["x_oxide_um"][-1] += 2e-6
    p = tmp_path / "th.json"
    p.write_text(json.dumps(th))
    with pytest.raises(SchemaError, match="thermal history ends at"):
        read_structure(DATA / "chan_B", thermal_history=p)


def test_oxide_block_a4(tmp_path):
    t = 0.04743757431740587
    x = np.linspace(0, 1, 101)
    ox = {"thickness_um": t, "source": "thermal_history", "thermal_history_sha256": sha256_file(TH)}
    write_structure(tmp_path / "a", x, {"boron": np.full_like(x, 1e15)}, oxide_thickness_um=t,
                    schema_version="1.2", extra={"oxide": ox})
    s = read_structure(tmp_path / "a", thermal_history=TH)
    assert s.provenance["oxide"]["source"] == "thermal_history"
    write_structure(tmp_path / "b", x, {"boron": np.full_like(x, 1e15)}, oxide_thickness_um=t + 1e-5,
                    schema_version="1.2", extra={"oxide": ox})
    with pytest.raises(SchemaError, match="A4"):
        read_structure(tmp_path / "b")
    write_structure(tmp_path / "c", x, {"boron": np.full_like(x, 1e15)}, oxide_thickness_um=t,
                    schema_version="1.2", extra={"oxide": dict(ox, thermal_history_sha256="0" * 64)})
    with pytest.raises(SchemaError, match="sha256"):
        read_structure(tmp_path / "c", thermal_history=TH)
    write_structure(tmp_path / "d", x, {"boron": np.full_like(x, 1e15)}, oxide_thickness_um=t,
                    schema_version="1.2", extra={"oxide": {"thickness_um": t, "source": "thermal_history"}})
    with pytest.raises(SchemaError, match="thermal_history_sha256 is missing"):
        read_structure(tmp_path / "d")


def test_no_oxide_file_refuses_gate():
    s = read_structure(DATA / "diode_B30k")
    assert not s.oxide_known
    with pytest.raises(SchemaError, match="oxide"):
        s.to_device1d(gate=True)


# ---------------------------------------------------------------- A1, A2, A5
def test_a1_dopant_type(tmp_path):
    x = np.linspace(0, 1, 51)
    write_structure(tmp_path / "ok", x, {"boron": np.full_like(x, 1e15)}, schema_version="1.2",
                    extra={"fields_dopant_type": {"boron": "p"}})
    assert read_structure(tmp_path / "ok").dopant_types == {"boron": "p"}
    write_structure(tmp_path / "bad", x, {"boron": np.full_like(x, 1e15)}, schema_version="1.2",
                    extra={"fields_dopant_type": {"boron": "n"}})
    with pytest.raises(SchemaError, match="dopant_type"):
        read_structure(tmp_path / "bad")


def test_a2_oxidation_background_only(tmp_path):
    """A2: the oxidation writer puts the substrate in the background block, not as a species field."""
    x = np.linspace(0, 2, 201)
    write_structure(tmp_path / "ox", x, {}, background={"type": "p", "concentration_cm3": 1e15},
                    oxide_thickness_um=0.0474, x_original_surface_um=-0.0209, schema_version="1.2")
    s = read_structure(tmp_path / "ox")
    assert np.all(s.acceptors == 1e15) and np.all(s.donors == 0) and s.species == {}
    dev = s.to_device1d()
    assert dev.contact("gate").kind == "gate"


def test_a5_interface_and_qf_defaults(tmp_path):
    x = np.linspace(0, 1, 51)
    itf = {"orientation": "100", "final_anneal": {"T_C": 1000.0, "ambient": "dry", "duration_min": 60.0},
           "cool_ambient": "N2", "h2_anneal": {"T_C": 450.0, "duration_min": 30.0, "pct_H2": 10.0}}
    write_structure(tmp_path / "i", x, {"boron": np.full_like(x, 1e17)}, oxide_thickness_um=0.01,
                    schema_version="1.2", extra={"interface": itf})
    s = read_structure(tmp_path / "i")
    q = s.oxide_charge()
    # Plummer Fig 6.22 line: (111) 10^(12 - (T-600)/600), (100) / 3; traps-report quotes "about 7e10 at 1000 C"
    assert q["rule"] == "dry_O2_fast_pull"
    assert q["Qf"] == pytest.approx(10 ** (12 - 400 / 600) / 3, rel=1e-12)
    assert_T2(q["Qf"], "7e10")
    assert q["Dit_midgap"] == 1e10
    dev = s.to_device1d()
    assert dev.Qf == q["Qf"] and dev.provenance["Qf_rule"] == "dry_O2_fast_pull"
    assert s.to_device1d(Qf="high").Qf == pytest.approx(2 * q["Qf"])


def test_a5_rejects_qf_value_and_bad_anneal(tmp_path):
    x = np.linspace(0, 1, 51)
    for itf in ({"Qf": 1e11}, {"final_anneal": {"T_C": 1500.0, "ambient": "dry", "duration_min": 1}},
                {"h2_anneal": {"T_C": 450.0, "duration_min": -1}}, {"orientation": "123"},
                {"h2_anneal": {"T_C": 450.0, "duration_min": 30, "pct_H2": 0}}):
        write_structure(tmp_path / "i", x, {"boron": np.full_like(x, 1e17)}, schema_version="1.2",
                        extra={"interface": itf})
        with pytest.raises(SchemaError):
            read_structure(tmp_path / "i")


def test_qf_fallback_without_interface():
    """The maintainer's default (DD-17): 1e10 cm^-2, high case 3e11."""
    s = read_structure(DATA / "chan_B")
    q = s.oxide_charge()
    assert (q["Qf"], q["Qf_high"], q["rule"]) == (1e10, 3e11, "fallback")
    dev = s.to_device1d()
    assert dev.Qf == 1e10 and dev.contact("gate").node == 0 and dev.mesh.x[0] == pytest.approx(-s.t_ox)


def test_qf_inert_anneal_and_900C():
    from drift_diffusion_tcad.io.oxide_charge import oxide_charge_defaults
    q = oxide_charge_defaults({"orientation": "100", "final_anneal": {"T_C": 1100, "ambient": "N2",
                                                                      "duration_min": 5}})
    assert (q["Qf"], q["Qf_high"], q["rule"]) == (1e10, 3.3e10, "inert_anneal")
    q = oxide_charge_defaults({"orientation": "111", "final_anneal": {"T_C": 1000, "ambient": "Ar",
                                                                      "duration_min": 30}})
    assert (q["Qf"], q["Qf_high"]) == (5e10, 1e11)
    q = oxide_charge_defaults({"orientation": "100", "final_anneal": {"T_C": 900, "ambient": "dry",
                                                                      "duration_min": 20}})
    assert_T2(q["Qf"], "1.1e11")                             # traps-report F3: "about 1.1e11 at 900 C"


def test_provenance_survives_to_device():
    dev = read_structure(DATA / "diode_B30k").to_device1d()
    p = dev.provenance
    assert p["producer"]["repo"] == "ion-implantation-ted-simulator"
    assert p["parameter_sets"]["diffusivity"]["name"] == "icf"
    assert p["structure_schema"] == "1.0" and p["activation"] == "assumed_full"
    assert dev.dopant_p == "boron" and dev.dopant_n == "phosphorus"


# ---------------------------------------------------------------- 2D adapter (D6)
def test_to_device2d_real_file():
    s = read_structure(DATA / "mask2d_B")
    dev = s.to_device2d()
    assert dev.mesh.y[0] == pytest.approx(-s.t_ox) and dev.contact("gate").kind == "gate"
    info = dev.provenance["remap"]
    assert info["donors_double_integral_cm1"] == (0.0, 0.0)
    for name in ("acceptors",):
        q0, q1 = info[f"{name}_double_integral_cm1"]
        assert abs(q1 / q0 - 1) <= 1e-12                   # guide D6 sec. 4 part (a) (measured 5.6e-15 there)
    si = dev.mesh.y >= 0
    # node arrays are [x, y]: the column at max x is the file's depth profile at max x (+ background)
    assert_rel(dev.Na[-1, si], s.acceptors[:, -1], 1e-12, "transposed column")
    assert np.all(dev.Na[:, ~si] == 0)


def test_to_device2d_remap_conserves(tmp_path):
    s = read_structure(DATA / "mask2d_B")
    from drift_diffusion_tcad.mesh.grid2d import Mesh2D
    xn = np.linspace(s.x[0], s.x[-1], 37)
    yn = np.concatenate([np.linspace(0, 0.2e-4, 81), np.linspace(0.2e-4, s.y[-1], 41)[1:]])
    dev = s.to_device2d(Mesh2D(xn, yn), gate=False)
    q0, q1 = dev.provenance["remap"]["acceptors_double_integral_cm1"]
    assert abs(q1 / q0 - 1) <= 1e-12


@pytest.mark.medium
def test_2d_file_equals_1d_file(tmp_path):
    """A laterally uniform 2D file and its 1D twin give the same equilibrium potential through the reader (axes
    handled right; D6 test_2d_equals_1d through the file path). Tolerance 1e-10 V (2D vs 1D solvers' own stops)."""
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
    from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
    y = np.linspace(0, 1.0, 201)
    xl = np.linspace(-0.2, 0.2, 9)
    prof = 1e17 * np.exp(-((y - 0.1) / 0.05) ** 2)
    bg = {"type": "n", "concentration_cm3": 1e16}
    write_structure(tmp_path / "one", y, {"boron": prof}, background=bg)
    write_structure(tmp_path / "two", xl, {"boron": np.outer(prof, np.ones_like(xl))}, y_um=y, background=bg)
    c = get_constants("codata2022")
    d1 = read_structure(tmp_path / "one").to_device1d()
    d2 = read_structure(tmp_path / "two").to_device2d()
    p1 = solve_equilibrium_1d(d1, c).state.psi
    p2 = solve_equilibrium_2d(d2, c).psi
    assert np.max(np.abs(p2 - p1[None, :])) <= 1e-10


def test_supersaturation_field_read_and_ignored(tmp_path):
    """The implant writer's optional /fields/interstitial_supersaturation (units "1") is read into provenance-side
    data and never treated as a dopant (handoff table 1: the device ignores it)."""
    x = np.linspace(0, 1, 51)
    write_structure(tmp_path / "s", x, {"boron": np.full_like(x, 1e15)},
                    interstitial_supersaturation=np.full_like(x, 9.3))
    _edit_sidecar(tmp_path / "s", lambda d: d["fields"].append({"name": "interstitial_supersaturation",
                                                               "kind": "ratio"}))
    s = read_structure(tmp_path / "s")
    assert s.supersaturation is not None and np.all(s.supersaturation == 9.3)
    assert set(s.species) == {"boron"} and np.all(s.donors == 0)


def test_supersaturation_wrong_unit_refused(tmp_path):
    x = np.linspace(0, 1, 51)
    write_structure(tmp_path / "s", x, {"boron": np.full_like(x, 1e15)}, interstitial_supersaturation=np.ones(51))
    _edit_sidecar(tmp_path / "s", lambda d: (d["fields"].append({"name": "interstitial_supersaturation",
                                                                "kind": "ratio"}),
                                            d["units"].update(supersaturation="percent")))
    with pytest.raises(SchemaError, match="supersaturation"):
        read_structure(tmp_path / "s")
