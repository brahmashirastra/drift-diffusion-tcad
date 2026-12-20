"""D7 / parity B4 DEVSIM reference (version-pinned: devsim 2.13.0). Masetti (low field) + Canali (high field) written
as DEVSIM model strings, same flux strings as DEVSIM simple_dd.py. Adapted from research/1219/guides/scripts/
d7_devsim_mobility.py; this copy also records the node set, both contact currents and runs in extended precision.

usage: DEVSIM_MATH_LIBS=/usr/local/lib/libmkl_rt.so.3 python3 validation/devsim/b4_mobility.py <case> <mob> [set] [ext]
case: resn | resp | diode (0.1 um, 1e18/1e18 abrupt, acceptors on the top side, tau 1e-8)
mob: const | masetti | canaliE ; set: eq2 | tableI ; ext: 1 = extended precision (default 1)
Writes tests/data/devsim/b4_<case>_<mob>_<set>.json. DEVSIM is a comparison tool only (never a runtime dependency).
"""
import json
import os
import sys
from pathlib import Path

import devsim as ds
from devsim.python_packages import simple_physics as sp
from devsim.python_packages.model_create import (
    CreateEdgeModel,
    CreateEdgeModelDerivatives,
    CreateNodeModel,
    CreateNodeModelDerivative,
    CreateSolution,
    EnsureEdgeFromNodeModelExists,
)
from devsim.python_packages.simple_dd import CreateBernoulli


class mr:  # transcribed constants (tcad-plan constants.csv dev.masetti.*, dev.canali.*)
    MASETTI = {'P': dict(mu0=68.5, mumax=1414.0, mu1=56.1, Cr=9.20e16, Cs=3.41e20, alpha=0.711, beta=1.98),
               'B': dict(mu0=44.9, mumax=470.5, mu1=29.0, Cr=2.23e17, Cs=6.10e20, alpha=0.719, beta=2.00, pc=9.23e16)}

    @staticmethod
    def canali_set(c, s, T=300.0):
        if s == 'eq2':
            if c == 'n':
                return 2.57e-2 * T ** 0.66, 1.42e9 * T ** -2.42 * 1.01 * T ** 1.55
            return 0.46 * T ** 0.17, 1.31e8 * T ** -2.2 * 1.24 * T ** 1.68
        return {'n': (1.30, 1.05e7), 'p': (1.21, 8.10e6)}[c]


case = sys.argv[1]; mob = sys.argv[2]; setname = sys.argv[3] if len(sys.argv) > 3 else 'eq2'
ext = (sys.argv[4] if len(sys.argv) > 4 else '1') == '1'
if ext:
    for nm in ('extended_solver', 'extended_model', 'extended_equation'):
        ds.set_parameter(name=nm, value=True)
dev, reg = 'D', 'R'
L = 1e-4 if case.startswith('res') else 1e-5
ds.create_1d_mesh(mesh='m')
if case == 'diode':
    ds.add_1d_mesh_line(mesh='m', pos=0, ps=1e-7, tag='top')
    ds.add_1d_mesh_line(mesh='m', pos=0.5e-5, ps=1e-9, tag='mid')
    ds.add_1d_mesh_line(mesh='m', pos=1e-5, ps=1e-7, tag='bot')
else:
    ds.add_1d_mesh_line(mesh='m', pos=0, ps=1e-7, tag='top')
    ds.add_1d_mesh_line(mesh='m', pos=L, ps=1e-7, tag='bot')
for c in ('top', 'bot'):
    ds.add_1d_contact(mesh='m', name=c, tag=c, material='metal')
ds.add_1d_region(mesh='m', material='Si', region=reg, tag1='top', tag2='bot')
ds.finalize_mesh(mesh='m'); ds.create_device(mesh='m', device=dev)
TK = float(os.environ.get('TK', '300'))
sp.SetSiliconParameters(dev, reg, TK)
for t in ('taun', 'taup'):
    ds.set_parameter(device=dev, region=reg, name=t, value=1e-8)
if case == 'diode':
    floor = '+1' if mob.startswith('klaassen') else ''   # Klaassen.py divides by Donors and Acceptors: 1 cm^-3 floor
    NA_TOP = float(os.environ.get('NA_TOP', '1e18'))   # asymmetric doping for the narrowing test
    ND_BOT = float(os.environ.get('ND_BOT', '1e18'))
    CreateNodeModel(dev, reg, 'Acceptors', f'{NA_TOP:.6e}*step(0.5e-5-x)' + floor)
    CreateNodeModel(dev, reg, 'Donors', f'{ND_BOT:.6e}*step(x-0.5e-5)' + floor)
elif case == 'resn':
    CreateNodeModel(dev, reg, 'Acceptors', '0'); CreateNodeModel(dev, reg, 'Donors', '1e17')
else:
    CreateNodeModel(dev, reg, 'Acceptors', '1e17'); CreateNodeModel(dev, reg, 'Donors', '0')
CreateNodeModel(dev, reg, 'NetDoping', 'Donors-Acceptors')
BGN = os.environ.get('BGN', 'none')
if BGN == 'klaassen':
    # Klaassen apparent narrowing on the majority dopant (Taur-Ning eq. 9.18), symmetric split: node model n_i (= n_ie)
    # overrides the n_i parameter in the intrinsic densities, SRH (n1 = p1 = n_ie) and contact models.
    CreateNodeModel(dev, reg, 'Nmaj', 'max(Donors, Acceptors)')
    CreateNodeModel(dev, reg, 'Fbgn', 'log(Nmaj/1.3e17)')
    CreateNodeModel(dev, reg, 'dEg', '6.92e-3*(Fbgn + pow(Fbgn^2 + 0.5, 0.5))')
    CreateNodeModel(dev, reg, 'theta', 'dEg/(2*V_t)')
    CreateNodeModel(dev, reg, 'n_i', '1.0e10*exp(theta)')
    CreateNodeModel(dev, reg, 'n1', 'n_i')
    CreateNodeModel(dev, reg, 'p1', 'n_i')
# total doping (not |net|): Masetti is fitted vs dopant concentration of uncompensated samples
CreateNodeModel(dev, reg, 'Ntot', 'Donors+Acceptors+1')   # +1 cm^-3 floor: no 0^x, no x/0 in intrinsic nodes
EnsureEdgeFromNodeModelExists(dev, reg, 'Ntot')
CreateEdgeModel(dev, reg, 'Ne', '0.5*(Ntot@n0+Ntot@n1)')   # edge-averaged doping (plan ch04 sec dd-dd1d)

def masetti_str(sym, s):
    c = mr.MASETTI[s]
    if s == 'B':
        return (f"({c['mu0']}*exp(-{c['pc']}/{sym}) + {c['mumax']}/(1+pow({sym}/{c['Cr']},{c['alpha']}))"
                f" - {c['mu1']}/(1+pow({c['Cs']}/{sym},{c['beta']})))")
    return (f"({c['mu0']} + ({c['mumax']}-{c['mu0']})/(1+pow({sym}/{c['Cr']},{c['alpha']}))"
            f" - {c['mu1']}/(1+pow({c['Cs']}/{sym},{c['beta']})))")

if mob in ('klaassen', 'klaassen_canaliE'):
    pass   # built after the carrier solutions exist (below)
elif mob == 'const':
    CreateEdgeModel(dev, reg, 'muLn', 'mu_n'); CreateEdgeModel(dev, reg, 'muLp', 'mu_p')
else:
    CreateEdgeModel(dev, reg, 'muLn', masetti_str('Ne', 'P'))
    CreateEdgeModel(dev, reg, 'muLp', masetti_str('Ne', 'B'))
bn, vsn = mr.canali_set('n', setname); bp, vsp = mr.canali_set('p', setname)
E0 = float(__import__("os").environ.get("E0", "1.0"))  # V/cm regulariser: |F| -> sqrt(F^2+E0^2); keeps d/dF finite at F=0 (needed when beta<1, T<257 K)
if mob in ('const', 'masetti', 'klaassen'):
    fn = fp = None
elif mob in ('canaliE', 'klaassen_canaliE'):
    fn = fp = f"pow(pow((Potential@n0-Potential@n1)*EdgeInverseLength,2)+{E0}^2,0.5)"
elif mob == 'canaliF':
    phin = "(Potential@{0} - V_t*log(Electrons@{0}/n_i))"
    phip = "(Potential@{0} + V_t*log(Holes@{0}/n_i))"
    fn = f"pow(pow(({phin.format('n1')}-{phin.format('n0')})*EdgeInverseLength,2)+{E0}^2,0.5)"
    fp = f"pow(pow(({phip.format('n1')}-{phip.format('n0')})*EdgeInverseLength,2)+{E0}^2,0.5)"
def full(muL, F, b, vs):
    return muL if F is None else f"({muL}/pow(1+pow({muL}*{F}/{vs},{b}),1/{b}))"
mun, mup = full('muLn', fn, bn, vsn), full('muLp', fp, bp, vsp)

# potential-only solve
CreateSolution(dev, reg, 'Potential')
sp.CreateSiliconPotentialOnly(dev, reg)
for c in ('top', 'bot'):
    ds.set_parameter(device=dev, name=sp.GetContactBiasName(c), value=0.0)
    sp.CreateSiliconPotentialOnlyContact(dev, reg, c)
ds.solve(type='dc', absolute_error=1.0, relative_error=1e-12, maximum_iterations=40)
CreateSolution(dev, reg, 'Electrons'); CreateSolution(dev, reg, 'Holes')
ds.set_node_values(device=dev, region=reg, name='Electrons', init_from='IntrinsicElectrons')
ds.set_node_values(device=dev, region=reg, name='Holes', init_from='IntrinsicHoles')
# DD equations with edge mobility inside the SG flux (same flux strings as simple_dd.py lines 48, 69)
sp.CreatePE(dev, reg); CreateBernoulli(dev, reg); sp.CreateSRH(dev, reg)
VDN, VDP, BN, BP = 'vdiff', 'vdiff', 'Bern01', 'Bern01'
if BGN == 'klaassen':   # electrons see psi + theta V_t, holes psi - theta V_t
    EnsureEdgeFromNodeModelExists(dev, reg, 'theta')
    for nm, sg in (('n', '+'), ('p', '-')):
        CreateEdgeModel(dev, reg, f'vdiff{nm}', f'(Potential@n0 - Potential@n1)/V_t {sg} (theta@n0 - theta@n1)')
        CreateEdgeModel(dev, reg, f'vdiff{nm}:Potential@n0', 'V_t^(-1)')
        CreateEdgeModel(dev, reg, f'vdiff{nm}:Potential@n1', f'-vdiff{nm}:Potential@n0')
        CreateEdgeModel(dev, reg, f'Bern{nm}', f'B(vdiff{nm})')
        CreateEdgeModel(dev, reg, f'Bern{nm}:Potential@n0', f'dBdx(vdiff{nm}) * vdiff{nm}:Potential@n0')
        CreateEdgeModel(dev, reg, f'Bern{nm}:Potential@n1', f'-Bern{nm}:Potential@n0')
    VDN, VDP, BN, BP = 'vdiffn', 'vdiffp', 'Bernn', 'Bernp'
def layered(name, muL, F, b, vs, vars_):
    """Layered edge models: F_<name> with derivatives, then the mobility with derivatives
    (DEVSIM applies the chain rule through Model:Variable derivative models). Inline strings made
    symdiff swell: the quasi-Fermi version never finished building in 3 minutes."""
    if F is None:
        CreateEdgeModel(dev, reg, name, muL); return name
    CreateEdgeModel(dev, reg, 'F_' + name, F)
    for v in vars_:
        CreateEdgeModelDerivatives(dev, reg, 'F_' + name, F, v)
    expr = f"{muL}/pow(1+pow({muL}*F_{name}/{vs},{b}),1/{b})"
    CreateEdgeModel(dev, reg, name, expr)
    for v in vars_:
        CreateEdgeModelDerivatives(dev, reg, name, expr, v)
    return name
if mob == 'klaassen':
    from devsim.python_packages.Klaassen import Klaassen_Mobility, Set_Mobility_Parameters
    Set_Mobility_Parameters(dev, reg)
    Klaassen_Mobility(dev, reg)   # node models, geometric-mean edge models mu_bulk_e, mu_bulk_h (+ derivatives)
    mun, mup = 'mu_bulk_e', 'mu_bulk_h'
elif mob == 'klaassen_canaliE':   # Canali (plain edge field) on top of DEVSIM's Klaassen edge mobility
    from devsim.python_packages.Klaassen import Klaassen_Mobility, Set_Mobility_Parameters
    Set_Mobility_Parameters(dev, reg)
    Klaassen_Mobility(dev, reg)
    mun = layered('mun_e', 'mu_bulk_e', fn, bn, vsn, ('Potential', 'Electrons', 'Holes'))
    mup = layered('mup_e', 'mu_bulk_h', fp, bp, vsp, ('Potential', 'Electrons', 'Holes'))
else:
    mun = layered('mun_e', 'muLn', fn, bn, vsn, ('Potential', 'Electrons'))
    mup = layered('mup_e', 'muLp', fp, bp, vsp, ('Potential', 'Holes'))
Jn = f"ElectronCharge*{mun}*EdgeInverseLength*V_t*kahan3(Electrons@n1*{BN}, Electrons@n1*{VDN}, -Electrons@n0*{BN})"
Jp = f"-ElectronCharge*{mup}*EdgeInverseLength*V_t*kahan3(Holes@n1*{BP}, -Holes@n0*{BP}, -Holes@n0*{VDP})"
CreateEdgeModel(dev, reg, 'ElectronCurrent', Jn); CreateEdgeModel(dev, reg, 'HoleCurrent', Jp)
for v in ('Electrons', 'Potential', 'Holes'):
    CreateEdgeModelDerivatives(dev, reg, 'ElectronCurrent', Jn, v)
    CreateEdgeModelDerivatives(dev, reg, 'HoleCurrent', Jp, v)
CreateNodeModel(dev, reg, 'NCharge', '-ElectronCharge * Electrons')
CreateNodeModelDerivative(dev, reg, 'NCharge', '-ElectronCharge * Electrons', 'Electrons')
CreateNodeModel(dev, reg, 'PCharge', 'ElectronCharge * Holes')
CreateNodeModelDerivative(dev, reg, 'PCharge', 'ElectronCharge * Holes', 'Holes')
ds.equation(device=dev, region=reg, name='ElectronContinuityEquation', variable_name='Electrons',
            time_node_model='NCharge', edge_model='ElectronCurrent', variable_update='positive',
            node_model='ElectronGeneration')
ds.equation(device=dev, region=reg, name='HoleContinuityEquation', variable_name='Holes',
            time_node_model='PCharge', edge_model='HoleCurrent', variable_update='positive',
            node_model='HoleGeneration')
for c in ('top', 'bot'):
    sp.CreateSiliconDriftDiffusionAtContact(dev, reg, c)
ds.solve(type='dc', absolute_error=1e10, relative_error=1e-12, maximum_iterations=50)

def current(c):
    e = ds.get_contact_current(device=dev, contact=c, equation='ElectronContinuityEquation')
    h = ds.get_contact_current(device=dev, contact=c, equation='HoleContinuityEquation')
    return e + h
biases = [0.0, 0.1, 0.5, 1, 2, 3, 5, 7] if case.startswith('res') else [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
out = {'constants_mode': 'devsim_parity', 'T': TK, 'bgn': BGN,
       'NA_top': NA_TOP if case == 'diode' else None, 'ND_bot': ND_BOT if case == 'diode' else None, 'extended': ext, 'case': case, 'mob': mob, 'set': setname, 'devsim': ds.get_parameter(name='info')['version'], 'rows': []}
v_prev = 0.0
for V in biases:
    # simple continuation in 0.05 V steps
    n = max(1, int(round(abs(V - v_prev) / float(__import__("os").environ.get("DV", "0.05")))))
    for k in range(1, n + 1):
        ds.set_parameter(device=dev, name=sp.GetContactBiasName('top'), value=v_prev + (V - v_prev) * k / n)
        ds.solve(type='dc', absolute_error=1e10, relative_error=1e-12, maximum_iterations=60)
    v_prev = V
    out['rows'].append([V, current('top'), current('bot')])
    print(f"V={V:6.2f}  J_top={current('top'): .6e} A/cm^2")
# mobilities DEVSIM uses on three named edges (first edge, middle, last) at the last bias
EnsureEdgeFromNodeModelExists(dev, reg, 'x'); CreateEdgeModel(dev, reg, 'xmid', '0.5*(x@n0+x@n1)')
CreateEdgeModel(dev, reg, 'Eedge', '(Potential@n0-Potential@n1)*EdgeInverseLength')
xm = ds.get_edge_model_values(device=dev, region=reg, name='xmid')
Ee = ds.get_edge_model_values(device=dev, region=reg, name='Eedge')
mn = ds.get_edge_model_values(device=dev, region=reg, name=mun)
mp = ds.get_edge_model_values(device=dev, region=reg, name=mup)
Ne = ds.get_edge_model_values(device=dev, region=reg, name='Ne')
targets = [0.05e-4 * L / 1e-5 * 1e-1, L / 2 + 1e-9, 0.6 * L, L - 1e-7]
idx = [min(range(len(xm)), key=lambda k: abs(xm[k] - t)) for t in targets]
out['edges'] = [[i, xm[i], Ne[i], Ee[i], mn[i], mp[i]] for i in idx]
for r in out['edges']:
    print('edge %d x=%.4e Ne=%.4e E=%.4e mu_n=%.6g mu_p=%.6g' % tuple(r))
out['x'] = list(ds.get_node_model_values(device=dev, region=reg, name='x'))
fn_out = Path(__file__).resolve().parents[2] / 'tests' / 'data' / 'devsim' / (f'b4_{case}_{mob}_{setname}' + ('' if BGN == 'none' else f'_bgn{BGN}')
          + ('' if case != 'diode' or (NA_TOP, ND_BOT) == (1e18, 1e18) else f'_A{NA_TOP:.0e}_D{ND_BOT:.0e}') + ('' if TK == 300 else f'_T{TK:g}') + ('' if ext else '_f64') + '.json')
fn_out.write_text(json.dumps(out))
print('wrote', fn_out)
