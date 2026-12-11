# encoding=utf-8
"""Infinite cylinders at oblique incidence (`angle_incidence`, F4a)."""
import warnings

import numpy as np
import pytest
import scipy.special as sp
import torch

import pymiediff as pmd
from pymiediff import cylinder as cyl

F64 = dict(dtype=torch.float64)
C128 = dict(dtype=torch.complex128)

# (radii nm, refractive indices, n_env, wavelength nm, angle to the axis)
CASES = [
    ([80.0], [3.5 + 0.05j], 1.0, 600.0, 0.7),
    ([60.0, 100.0], [3.5 + 0.1j, 1.45], 1.33, 600.0, 1.1),
    ([50.0, 70.0], [1.5, 0.3 + 3.0j], 1.0, 550.0, 2.2),  # metal shell, k_y < 0
    ([40.0, 90.0, 150.0], [0.2 + 3.5j, 1.5, 4.0 + 0.1j], 1.0, 700.0, 0.35),
    ([60.0, 100.0], [1.0, 2.0], 1.5, 650.0, 0.5),  # air core: evanescent (mu imaginary)
    ([100.0, 101.0, 160.0], [3.5, 0.2 + 3.5j, 1.45], 1.0, 600.0, 1.3),  # 1 nm metal film
]


def _t(radii, n_layers, n_env):
    return (torch.tensor(radii, **F64), torch.tensor(np.array(n_layers) ** 2, **C128), n_env**2)


def _ref_oblique(pos, k0, radii, n_layers, n_env, zeta, pol, n_max):
    """Total E and Z0 H (Cartesian) and the outer coefficients from the full
    boundary-value problem in the exp(i n phi) basis (orders -n_max..n_max), scipy.

    Axial fields E_y, H_y = Z0 H_y in every region, transverse fields from
    E_t = i/kap^2 [h grad E_y - k0 y x grad H_y], H_t = i/kap^2 [h grad H_y + k0 eps y x grad E_y],
    unknowns per order: core (J), shells (J, Y), outside (H) for E_y and H_y.
    """
    L = len(radii)
    eps = np.array([complex(nl) ** 2 for nl in n_layers] + [n_env**2], complex)
    k, h = k0 * n_env, k0 * n_env * np.cos(zeta)
    kap = np.sqrt(k0**2 * eps - h**2 + 0j)
    kap = np.where(kap.imag < 0, -kap, kap)
    kap[-1] = k * np.sin(zeta)
    E0s = np.sin(zeta)
    rho, phi, yy = np.hypot(pos[:, 0], pos[:, 2]), np.arctan2(pos[:, 0], pos[:, 2]), pos[:, 1]
    reg = np.searchsorted(np.array(radii), rho, side="left")

    def basis(j):  # (kind, f, f') per unknown of region j
        if j == 0:
            return [("E", sp.jv, sp.jvp), ("H", sp.jv, sp.jvp)]
        if j == L:
            return [("E", sp.hankel1, sp.h1vp), ("H", sp.hankel1, sp.h1vp)]
        return [("E", sp.jv, sp.jvp), ("E", sp.yv, sp.yvp), ("H", sp.jv, sp.jvp), ("H", sp.yv, sp.yvp)]

    cols = np.cumsum([0] + [len(basis(j)) for j in range(L + 1)])

    def comps(kind, n, j, f, fp, r):  # E_y, H_y, E_phi, H_phi, E_rho, H_rho
        z = kap[j] * r
        F, dF = f(n, z), kap[j] * fp(n, z)
        a = 1j / kap[j] ** 2
        if kind == "E":
            return F, 0 * F, a * h * 1j * n / r * F, a * k0 * eps[j] * dF, a * h * dF, -a * k0 * eps[j] * 1j * n / r * F
        return 0 * F, F, -a * k0 * dF, a * h * 1j * n / r * F, a * k0 * 1j * n / r * F, a * h * dF

    E = np.zeros((len(rho), 3), complex)  # (rho, y, phi)
    H = np.zeros((len(rho), 3), complex)
    coef = {}
    for n in range(-n_max, n_max + 1):
        inc_amp = E0s * 1j**n * (1.0 if pol == "par" else n_env)
        inc_kind = "E" if pol == "par" else "H"
        M = np.zeros((4 * L, 4 * L), complex)
        rhs = np.zeros(4 * L, complex)
        for i in range(L):
            for j, sign in ((i, 1.0), (i + 1, -1.0)):
                for c, (kind, f, fp) in enumerate(basis(j)):
                    M[4 * i : 4 * i + 4, cols[j] + c] += sign * np.array(comps(kind, n, j, f, fp, radii[i])[:4])
            if i == L - 1:
                rhs[4 * i : 4 * i + 4] = inc_amp * np.array(comps(inc_kind, n, L, sp.jv, sp.jvp, radii[i])[:4])
        sol = np.linalg.solve(M, rhs)
        coef[n] = sol[-2:]
        ang = np.exp(1j * n * phi)
        for q in range(len(rho)):
            j = reg[q]
            terms = [(sol[cols[j] + c], kind, f, fp) for c, (kind, f, fp) in enumerate(basis(j))]
            if j == L:
                terms.append((inc_amp, inc_kind, sp.jv, sp.jvp))
            for amp, kind, f, fp in terms:
                ey, hy, ep, hp, er, hr = comps(kind, n, j, f, fp, rho[q])
                E[q] += amp * ang[q] * np.array([er, ey, ep])
                H[q] += amp * ang[q] * np.array([hr, hy, hp])
    ph_y = np.exp(1j * h * yy)[:, None]
    sn, cs = np.sin(phi), np.cos(phi)
    cart = lambda v: np.stack([v[:, 0] * sn + v[:, 2] * cs, v[:, 1], v[:, 0] * cs - v[:, 2] * sn], -1)
    return cart(E) * ph_y, cart(H) * ph_y, coef


@pytest.mark.parametrize("radii, n_layers, n_env, wl, zeta", CASES)
def test_oblique_vs_boundary_value_problem(radii, n_layers, n_env, wl, zeta):
    """Coefficients and near fields (inside, outside, at the interfaces, with y) vs scipy."""
    k0 = 2 * np.pi / wl
    rng = np.random.default_rng(7)
    R = radii[-1]
    rr = np.concatenate([rng.uniform(1e-3, 1.6 * R, 30), np.array(radii) * (1 - 1e-9),
                         np.array(radii) * (1 + 1e-9)])
    ph = rng.uniform(-np.pi, np.pi, len(rr))
    pos = np.stack([rr * np.sin(ph), rng.uniform(-300, 300, len(rr)), rr * np.cos(ph)], -1)
    f = cyl.nearfields(torch.tensor([k0], **F64), torch.tensor(pos, **F64), *_t(radii, n_layers, n_env),
                       angle_incidence=zeta)
    mc = cyl.mie_coefficients(torch.tensor([k0], **F64), *_t(radii, n_layers, n_env), angle_incidence=zeta)
    n_max = int(mc["n_max"]) + 15
    E0s = np.sin(zeta)
    for pol in ("par", "perp"):
        E, H, coef = _ref_oblique(pos, k0, radii, n_layers, n_env, zeta, pol, n_max)
        np.testing.assert_allclose(f["E_t_" + pol][0, 0].numpy(), E, rtol=0, atol=1e-11 * np.abs(E).max())
        np.testing.assert_allclose(f["H_t_" + pol][0, 0].numpy(), H, rtol=0, atol=1e-11 * np.abs(H).max())
        # outer coefficients: cos series of the co-polarized, sin series of the cross-polarized part
        nn = np.arange(int(mc["n_max"]) + 1)
        cE = np.array([coef[n][0] for n in nn])
        cH = np.array([coef[n][1] for n in nn]) / n_env
        if pol == "par":
            co, cross = -cE / (E0s * 1j**nn), -cH / (E0s * 1j ** (nn - 1.0))
            got_co, got_cross = mc["b_n"][:, 0, 0].numpy(), mc["a_n_cross"][:, 0, 0].numpy()
        else:
            co, cross = -cH / (E0s * 1j**nn), -cE / (E0s * 1j ** (nn - 1.0))
            got_co, got_cross = mc["a_n"][:, 0, 0].numpy(), mc["b_n_cross"][:, 0, 0].numpy()
        np.testing.assert_allclose(got_co, co, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got_cross[1:], cross[1:], rtol=0, atol=1e-12)
        assert got_cross[0] == 0


@pytest.mark.parametrize("radii, n_layers, n_env, wl, zeta", [CASES[1], CASES[2], CASES[4],
                         ([300.0, 1500.0], [1.5, 0.05 + 4.0j], 1.0, 400.0, 0.9)])
def test_oblique_maxwell_interfaces_and_flux(radii, n_layers, n_env, wl, zeta):
    """Independent of the expansion: curl equations (with d/dy), interface conditions,
    Poynting flux = cross sections, for both polarizations."""
    k0 = 2 * np.pi / wl
    R = radii[-1]
    args = _t(radii, n_layers, n_env)
    nf = lambda p: cyl.nearfields(torch.tensor([k0], **F64), torch.tensor(p, **F64), *args,
                                  angle_incidence=zeta)
    rng = np.random.default_rng(8)
    rr = rng.uniform(0.05 * R, 1.8 * R, 30)
    rr = rr[np.min(np.abs(rr[:, None] - np.array(radii)[None]), 1) > 0.02 * R]
    ph = rng.uniform(-np.pi, np.pi, len(rr))
    p0 = np.stack([rr * np.sin(ph), rng.uniform(-100, 100, len(rr)), rr * np.cos(ph)], -1)
    eps = np.array(list(np.array(n_layers) ** 2) + [n_env**2])[np.searchsorted(np.array(radii), rr)]
    d = 1e-3
    sh = {}
    for ax in range(3):
        for sg in (1, -1):
            dp = np.zeros(3)
            dp[ax] = sg * d
            sh[(ax, sg)] = nf(p0 + dp)
    f0 = nf(p0)
    for pol in ("par", "perp"):
        for a, b, fac in (("E_t_", "H_t_", 1j * k0), ("H_t_", "E_t_", -1j * k0 * eps[:, None])):
            D = [(sh[(ax, 1)][a + pol][0, 0].numpy() - sh[(ax, -1)][a + pol][0, 0].numpy()) / (2 * d)
                 for ax in range(3)]
            curl = np.stack([D[1][:, 2] - D[2][:, 1], D[2][:, 0] - D[0][:, 2], D[0][:, 1] - D[1][:, 0]], -1)
            rhs = fac * f0[b + pol][0, 0].numpy()
            assert np.abs(curl - rhs).max() < 1e-7 * np.abs(rhs).max()
    # interfaces: tangential E, all of H (mu = 1) and eps E_normal continuous
    phs = np.linspace(-np.pi, np.pi, 9)
    rhat = np.stack([np.sin(phs), 0 * phs, np.cos(phs)], -1)
    y = np.linspace(-50, 50, 9)[:, None] * np.array([0, 1.0, 0])
    for i, ri in enumerate(radii):
        fi, fo = nf(ri * (1 - 1e-12) * rhat + y), nf(ri * (1 + 1e-12) * rhat + y)
        e_in, e_out = n_layers[i] ** 2, (n_layers[i + 1] ** 2 if i + 1 < len(radii) else n_env**2)
        for pol in ("par", "perp"):
            Ei, Eo = fi["E_t_" + pol][0, 0].numpy(), fo["E_t_" + pol][0, 0].numpy()
            Hi, Ho = fi["H_t_" + pol][0, 0].numpy(), fo["H_t_" + pol][0, 0].numpy()
            sc = max(np.abs(Ei).max(), np.abs(Eo).max())
            tan = lambda V: V - (V * rhat).sum(-1, keepdims=True) * rhat
            assert np.abs(tan(Ei) - tan(Eo)).max() < 1e-8 * sc
            assert np.abs(Hi - Ho).max() < 1e-8 * np.abs(Ho).max()
            assert np.abs(e_in * (Ei * rhat).sum(-1) - e_out * (Eo * rhat).sum(-1)).max() < 1e-8 * abs(e_out) * sc
    # Poynting flux through a circle (|fields| do not depend on y)
    phs = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rhat = np.stack([np.sin(phs), 0 * phs, np.cos(phs)], -1)
    rho0 = 1.5 * R
    fc = nf(rho0 * rhat + np.array([0, 37.0, 0]))
    cs = cyl.cross_sections(torch.tensor([k0], **F64), *args, angle_incidence=zeta)

    def flux(E, H):
        return (np.real(np.cross(E, np.conj(H))) * rhat).sum(-1).mean() * 2 * np.pi * rho0 / n_env

    for pol in ("par", "perp"):
        g = lambda key: fc[key + "_" + pol][0, 0].numpy()
        c_ext = float(cs["cs_ext_" + pol])
        assert abs(flux(g("E_s"), g("H_s")) - float(cs["cs_sca_" + pol])) < 1e-11 * c_ext
        assert abs(-flux(g("E_t"), g("H_t")) - float(cs["cs_abs_" + pol])) < 1e-11 * c_ext


@pytest.mark.parametrize(
    "radii, eps, eps_env, wl, zeta",
    [
        ([80.0], [12.0 + 0.3j], 1.0, 600.0, 1.0),
        ([150.0], [-10.0 + 1.2j], 1.77, 500.0, 0.3),
        ([400.0], [16.0 + 0.05j], 1.0, 900.0, 1.4),
        ([50.0, 80.0], [12 + 0.1j, 2.1], 1.0, 600.0, 0.8),
        ([30.0, 60.0, 90.0], [-10 + 1j, 2.25, 16 + 0.4j], 1.77, 700.0, 1.4),
        ([60.0, 100.0], [1.0, 4.0], 2.25, 650.0, 0.5),
    ],
)
def test_oblique_cross_sections_vs_treams(radii, eps, eps_env, wl, zeta):
    treams = pytest.importorskip("treams")
    k0 = 2 * np.pi / wl
    cs = cyl.cross_sections(torch.tensor([k0], **F64), radii, eps, eps_env, angle_incidence=zeta)
    k = k0 * eps_env**0.5
    # treams: axis z, wave vector k (sin zeta, 0, cos zeta)
    tm = treams.TMatrixC.cylinder(
        [k * np.cos(zeta)], int(cs["n_max"]) + 5, k0, radii,
        [treams.Material(e) for e in eps] + [treams.Material(eps_env)],
    )
    for pol, e_dir in (("par", [-np.cos(zeta), 0, np.sin(zeta)]), ("perp", [0, 1, 0])):
        illu = treams.plane_wave([k * np.sin(zeta), 0, k * np.cos(zeta)], e_dir, k0=k0,
                                 material=treams.Material(eps_env), poltype=tm.poltype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sca, ext = tm.xw(illu.expand(tm.basis))
        np.testing.assert_allclose(float(cs["cs_ext_" + pol]), np.real(ext), rtol=1e-7)
        np.testing.assert_allclose(float(cs["cs_sca_" + pol]), np.real(sca), rtol=1e-7)


def test_oblique_properties():
    """Normal incidence limit, symmetry zeta <-> pi - zeta, reciprocity, energy,
    angular integral and optical theorem, grazing incidence, input checks."""
    k0 = 2 * torch.pi / torch.tensor([450.0, 600.0, 900.0], **F64)
    r = torch.tensor([[60.0, 100.0], [30.0, 200.0]], **F64)
    eps = torch.tensor([[12.0 + 0.3j, 2.25], [-10 + 1j, 4.0]], **C128)
    ref = cyl.mie_coefficients(k0, r, eps, 1.77)
    at90 = cyl.mie_coefficients(k0, r, eps, 1.77, angle_incidence=torch.pi / 2)
    for key in ("a_n", "b_n", "a_n_cross", "b_n_cross"):
        torch.testing.assert_close(at90[key], ref[key], rtol=0, atol=1e-13)
    assert float(ref["a_n_cross"].abs().max()) == 0.0
    a, b = (cyl.cross_sections(k0, r, eps, 1.77, angle_incidence=z) for z in (0.6, torch.pi - 0.6))
    for key in ("cs_ext_par", "cs_sca_perp", "cs_abs"):
        torch.testing.assert_close(a[key], b[key], rtol=1e-13, atol=0)
    mc = cyl.mie_coefficients(k0, r, eps, 1.77, angle_incidence=0.6)
    torch.testing.assert_close(mc["b_n_cross"], -mc["a_n_cross"], rtol=0, atol=1e-14)
    assert float(mc["a_n_cross"].abs().max()) > 0.05
    assert bool((a["cs_abs_par"] > 0).all()) and bool((a["cs_abs_perp"] > 0).all())

    # lossless: no absorption, also at grazing incidence
    for z in (0.05, 0.6, 3.0):
        cs = cyl.cross_sections(k0, [80.0, 120.0], [12.0, 2.25], 1.0, angle_incidence=z)
        assert float(cs["q_abs_par"].abs().max()) < 1e-12 and float(cs["q_abs_perp"].abs().max()) < 1e-12

    theta = torch.linspace(0, 2 * torch.pi, 2001, **F64)[:-1]
    ang = cyl.angular_scattering(k0, theta, r, eps, 1.77, angle_incidence=0.6)
    for pol in ("par", "perp"):
        integral = ang["dcs_" + pol].mean(-1) * 2 * torch.pi
        torch.testing.assert_close(integral, a["cs_sca_" + pol], rtol=1e-10, atol=0)
        assert float(ang["T_" + pol + "_cross"][..., 0].abs().max()) < 1e-12  # forward
    k = k0 * 1.77**0.5
    torch.testing.assert_close(4 / k * ang["T_par"][..., 0].real, a["cs_ext_par"], rtol=1e-12, atol=0)
    torch.testing.assert_close(4 / k * ang["T_perp"][..., 0].real, a["cs_ext_perp"], rtol=1e-12, atol=0)

    for bad in (0.0, torch.pi, -0.3, torch.tensor([0.5, 0.6])):
        with pytest.raises(ValueError):
            cyl.cross_sections(k0, [80.0], [4.0], 1.0, angle_incidence=bad)


def test_oblique_cylinder_class_and_precision():
    c = pmd.Cylinder(r_layers=[60.0, 100.0], mat_layers=[pmd.materials.MatDatabase("Au"), 1.45], mat_env=1.33)
    k0 = 2 * torch.pi / torch.linspace(500, 900, 4, **F64)
    cs = c.get_cross_sections(k0, angle_incidence=0.8)
    assert cs["cs_ext_par"].shape == (4,)
    ang = c.get_angular_scattering(k0, torch.linspace(0, 6, 7), angle_incidence=0.8)
    assert ang["T_par_cross"].shape == (4, 7)
    f = c.get_nearfields(k0, torch.tensor([[0.0, 5.0, 150.0], [10.0, 0.0, 20.0]]), angle_incidence=0.8)
    assert f["E_t_perp"].shape == (4, 2, 3)

    r, eps = torch.tensor([60.0, 100.0], **F64), torch.tensor([9 + 0.3j, 1.45**2], **C128)
    P = torch.randn(40, 3, generator=torch.Generator().manual_seed(1), **F64) * 120
    d = cyl.nearfields(k0, P, r, eps, angle_incidence=0.8)
    s = cyl.nearfields(k0, P, r, eps, angle_incidence=0.8, precision="single")
    ch = cyl.nearfields(k0, P, r, eps, angle_incidence=0.8, chunk_size=13)
    for key in d:
        torch.testing.assert_close(s[key].to(torch.complex128), d[key], rtol=0, atol=2e-5)
        torch.testing.assert_close(ch[key], d[key], rtol=0, atol=1e-14)


def test_oblique_gradcheck():
    """Gradients with respect to the angle, radii, permittivity and positions."""
    k0 = 2 * torch.pi / torch.tensor([550.0, 700.0], **F64)
    pos = torch.tensor([[10.0, 3.0, 5.0], [40.0, -20.0, -50.0], [-70.0, 8.0, 30.0], [0.0, 0.0, 140.0]], **F64)

    def q(zeta, r_core, r_out, eps_re, pos):
        r = torch.stack([r_core, r_out])
        eps = torch.stack([eps_re + 0.3j, torch.tensor(1.45**2 + 0j)])
        cs = cyl.cross_sections(k0, r, eps, 1.2, angle_incidence=zeta)
        f = cyl.nearfields(k0, pos, r, eps, 1.2, angle_incidence=zeta)
        return torch.cat([cs["cs_sca_par"].flatten(), cs["cs_abs_perp"].flatten(),
                          f["E_t_par"].real.flatten(), f["H_t_perp"].imag.flatten()])

    args = (torch.tensor(0.9, **F64, requires_grad=True), torch.tensor(50.0, **F64, requires_grad=True),
            torch.tensor(80.0, **F64, requires_grad=True), torch.tensor(9.0, **F64, requires_grad=True),
            pos.clone().requires_grad_())
    assert torch.autograd.gradcheck(q, args, eps=1e-6, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("precision", ["double", "single"])
def test_oblique_gradients_finite_where_y_n_overflows(precision):
    """Thin and thick cylinders in one batch (|Y_n(xi)| capped): finite results and gradients."""
    r = torch.tensor([[2.0], [3000.0]], **F64, requires_grad=True)
    zeta = torch.tensor(0.4, **F64, requires_grad=True)
    cs = cyl.cross_sections(2 * torch.pi / torch.tensor([500.0]), r, [16 + 0.1j], 1.0,
                            angle_incidence=zeta, precision=precision)
    cs["q_sca"].sum().backward()
    assert bool(torch.isfinite(cs["q_sca"]).all())
    assert bool(torch.isfinite(r.grad).all()) and bool(torch.isfinite(zeta.grad))
