"""The reference harness in tests/golden.py (D4 support; tests/SPEC.md sec. 0 tolerance classes, T8 mode refusal).

Rows: every golden table loads with a units line, a unit for every numeric column and a constants mode (T1); unit
conversion and dimension refusal (T8); mode mismatch refused (T8, conflict 12); tolerance classes behave as SPEC
sec. 0 defines them (T8); key alignment refuses a missing key (T8); the golden B1 table and the float128 fixture
agree to the table's 13 printed digits (T2), and the golden key values match MANIFEST.md (T2).
"""
import numpy as np
import pytest
from golden import Comparison, compare, convert, list_golden, load_fixture, load_golden

from drift_diffusion_tcad.errors import ModeMismatchError, RefusalError


def test_every_table_loads_with_units_and_mode():
    names = list_golden()
    assert len(names) == 45  # every CSV in research/1219/golden/out (2026-12-19)
    for name in names:
        t = load_golden(name)
        assert t.units_text and t.rows, name
        assert t.constants_mode in ("devsim_parity", "codata2022", "per_row"), name
        for col in t.columns:
            vals = [r[col] for r in t.rows]
            if all(isinstance(v, float) for v in vals):
                for r in t.rows:
                    if col in ("mode", "quantity", "unit", "contact"):
                        continue
                    t.unit(col, r if ("unit" in r or "quantity" in r) else None)


def test_mode_inference():
    assert load_golden("g3_b1_const").constants_mode == "devsim_parity"      # from g3_meta groups
    assert load_golden("g3_d3_codata_tau1e-8_slope").constants_mode == "codata2022"
    assert load_golden("g6_lateral_conv").constants_mode == "codata2022"     # g6_2d.py: codata mode
    assert load_golden("g8_ssac_C").constants_mode == "devsim_parity"


def test_units_and_conversion():
    t = load_golden("g3_b1_const")
    assert t.unit("V") == "V" and t.unit("I_top_mesh1") == "A/cm^2" and t.unit("observed_order") == "1"
    assert load_golden("g8_ssac_C").unit("C_top_m1") == "F/cm^2"
    assert load_golden("g5_mos_lf_parity").unit("C_LF_over_Cox_m1") == "1"
    np.testing.assert_allclose(convert([1.0], "mA/cm^2", "A/cm^2"), [1e-3])
    J = t.column("I_top_mesh1")[1:]
    compare(t, "I_top_mesh1", J * 1e3, unit="mA/cm^2", tol="T9a_current", key="V", at=t.column("V")[1:]).check()
    with pytest.raises(RefusalError):
        compare(t, "I_top_mesh1", J, unit="V", key="V", at=t.column("V")[1:])


def test_mode_mismatch_refused():
    with pytest.raises(ModeMismatchError):
        compare("g3_d3_codata_tau1e-8", "I_top_mesh135", [1.0], unit="A/cm^2", mode="devsim_parity", key="V", at=[0.4])
    with pytest.raises(ModeMismatchError):
        load_fixture("b3_cap1d", "codata2022")
    g2 = load_golden("g2_conv")  # mode per row: selecting parity rows for a codata run is refused
    assert g2.constants_mode == "per_row"
    with pytest.raises(ModeMismatchError):
        compare(g2, "M135", [0.77], unit="V", mode="codata2022", where={"mode": "parity", "quantity": "Vbi_num"})
    compare(g2, "M135", [0.7738435813203], unit="V", mode="codata2022", tol="T2",
            where={"mode": "codata", "quantity": "Vbi_num"}).check()


def test_tolerance_classes():
    t = load_golden("g3_b1_const")
    V = [0.5]
    ref = t.row(V=0.5)["I_top_mesh1"]
    compare(t, "I_top_mesh1", [ref * (1 + 0.9e-9)], unit="A/cm^2", tol="T9a_current", key="V", at=V).check()
    r = compare(t, "I_top_mesh1", [ref * (1 + 1.1e-9)], unit="A/cm^2", tol="T9a_current", key="V", at=V)
    assert isinstance(r, Comparison) and not r.ok.all()
    with pytest.raises(AssertionError, match="T9a_current"):
        r.check()
    # T10 against the extrapolated column: the shipped grid is 3.8e-5 to 7.0e-5 off (golden finding 2)
    ext = t.column("I_extrapolated")[1:]
    m1 = t.column("I_top_mesh1")[1:]
    compare(t, "I_extrapolated", m1, unit="A/cm^2", tol="T10", key="V", at=t.column("V")[1:]).check()
    assert not compare(t, "I_extrapolated", m1, unit="A/cm^2", tol="T9a_current", key="V",
                       at=t.column("V")[1:]).ok.any()
    assert np.max(np.abs(m1 / ext - 1)) > 3e-5
    with pytest.raises(RefusalError):
        compare(t, "I_top_mesh1", [ref], unit="A/cm^2", tol="T9b", key="V", at=V)
    with pytest.raises(RefusalError):
        compare(t, "I_top_mesh1", [ref], unit="A/cm^2", tol="T42", key="V", at=V)


def test_key_alignment():
    with pytest.raises(KeyError):
        compare("g3_b1_const", "I_top_mesh1", [1.0], unit="A/cm^2", key="V", at=[0.55])
    with pytest.raises(RefusalError):
        compare("g3_b1_const", "I_top_mesh1", [1.0, 2.0], unit="A/cm^2")


def test_golden_b1_equals_fixture():
    fx = load_fixture("b1_diode_f128", "devsim_parity")
    top = np.array([c["top"] for c in fx["current"]])
    compare("g3_b1_const", "I_top_mesh1", top[1:], unit="A/cm^2", mode="devsim_parity", tol="T2", key="V",
            at=fx["bias"][1:]).check()
    f64 = load_fixture("b1_diode_f64", "devsim_parity")
    compare("g3_b1_const_float64", "I_top_mesh1", [c["top"] for c in f64["current"]], unit="A/cm^2",
            mode="devsim_parity", tol="T2", key="V", at=f64["bias"]).check()


def test_manifest_key_values():
    """Spot checks of MANIFEST.md numbers through the harness (T2 on the quoted digits)."""
    g2 = load_golden("g2_conv")
    assert abs(g2.row(mode="codata", quantity="Emax")["extrapolated"] - 45319.534) <= 0.0005
    assert abs(g2.row(mode="codata", quantity="Vbi_num")["M135"] - 0.7738435813) <= 0.5e-10
    g8 = load_golden("g8_ssac_C")
    assert abs(g8.row(V=0.5)["C_top_m1"] - 3.1267969e-7) <= 0.5e-14
    g5 = load_golden("g5_mos_lf_codata")
    assert g5.constants_mode == "codata2022" and len(g5.rows) == 101
