"""Reference values of the NumPy port of MISOcean (/Users/knoth/EigeneProgramme/MISOcean/python, verified) for the
Julia module MultiRate.MISOcean (test/misocean_python.jl). Writes OUT/<name>.bin (float64, C order) and OUT/index.txt
(name and shape per line).

    python3 test/misocean_python_ref.py <MISOcean/python> <OUT>
"""
import sys, os, math, io, contextlib
import numpy as np
pydir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
index = open(os.path.join(out, 'index.txt'), 'w')
def save(name, a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    a.tofile(os.path.join(out, name + '.bin'))
    index.write(name + ' ' + ' '.join(str(d) for d in a.shape) + '\n')

# ---------------------------------------------------------------- two-layer Fourier stability
sys.path.insert(0, pydir)
with contextlib.redirect_stdout(io.StringIO()):          # the module prints its tables on import
    import two_layer_stability as tl
dx, U = 1e4, 0.5
dts = (600, 1200, 2400, 3600, 4800, 6000)
th = np.linspace(np.pi/100, np.pi, 100)
for sp, spn in (('e', 'eigen'), ('d', 'depthavg'), ('z', 'zstar')):
    for fa in ('e', 'f'):
        if sp == 'e' and fa == 'f': continue
        for name in ('WS', 'MIS2'):
            row = []
            for dt in dts:
                ns = math.ceil(198*dt/(0.5*dx))
                row.append(max(abs(np.linalg.eigvals(tl.amp(tl.tabs[name], *tl.split(t, dx, U, sp), dt, fa, ns))).max() for t in th))
            save(f'two_{spn}_{fa}_{name}', row)

# ---------------------------------------------------------------- N-layer linear model
import nlayer as nl
u0, z0 = nl.initial()
save('nl_speeds', nl.speeds())
save('nl_energy0', [nl.energy(u0, z0)])
ue, ze = nl.exact(u0, z0, 86400.)
save('nl_exact_u', ue); save('nl_exact_z', ze)
dt = 900.; ns = math.ceil(nl.speeds()[0]*dt/(0.5*nl.dx))
for split in ('depthavg', 'zstar', 'zstar_adv'):
    for fast in ('exact', 'fb'):
        for name in nl.T:
            u, z = u0.copy(), z0.copy()
            for _ in range(4): u, z = nl.mis_step(u, z, dt, nl.T[name], split, ns, fast)
            save(f'nl_{split}_{fast}_{name}_u', u); save(f'nl_{split}_{fast}_{name}_z', z)
u, z = u0.copy(), z0.copy()
for _ in range(4): u, z = nl.mis_step(u, z, dt, nl.T['RK3-WS'], 'zstar_adv', ns, 'fb', beta=0.1)
save('nl_dd_u', u); save('nl_dd_z', z)

# ---------------------------------------------------------------- nonlinear isopycnal model
sys.path.insert(0, os.path.join(pydir, 'nonlinear'))
import nlmodel as nm, chain
m = nm.Model(); h0, v0 = m.initial()
save('nm_speeds', m.speeds()); save('nm_energy0', [m.energy(h0, v0)])
h, v = h0.copy(), v0.copy()
for _ in range(40): h, v = nm.rk4_step(m, h, v, 15.)
save('nm_rk4_h', h); save('nm_rk4_u', v)
dt = 600.; ns = math.ceil(m.speeds()[0]*dt/(0.5*m.dx))
runs = [('RK3-WS', nm.TABS['RK3-WS'], {}), ('MIS2', nm.TABS['MIS2'], {}), ('MIS4a', nm.TABS['MIS4a'], {}),
        ('RK3-WS-F', nm.TABS['RK3-WS'], dict(w=0.5)), ('MIS4a-F', nm.TABS['MIS4a'], dict(w=0.5, filt_last=False)),
        ('RK3-WS-DD10', nm.TABS['RK3-WS'], dict(beta=0.1)), ('MIS2-chain', chain.chain_tab(nm.TABS['MIS2']), {})]
for name, tab, kw in runs:
    h, v = h0.copy(), v0.copy()
    for _ in range(3): h, v = nm.mis_step(m, h, v, dt, tab, 'zstar', ns, **kw)
    save(f'nm_{name}_h', h); save(f'nm_{name}_u', v)
h, v = h0.copy(), v0.copy()
for _ in range(3): h, v = nm.mis_step(m, h, v, dt, nm.TABS['RK3-WS'], 'zstar_adv', ns)
save('nm_zstar_adv_h', h); save('nm_zstar_adv_u', v)
index.close()
print('reference values:', out)
