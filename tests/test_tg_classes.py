import importlib
import unittest
import torch
import numpy as np


# Skip the whole test case if the optional torchgdm dependency is not available.
_tg_spec = importlib.util.find_spec("torchgdm")
skip_if_no_tg = unittest.skipIf(_tg_spec is None, "torchgdm not installed")

# --------------------------------------------------------------------------- #
# Helper to build a simple pymiediff particle (core‑shell sphere)
# --------------------------------------------------------------------------- #
import pymiediff as pmd

try:
    import torchgdm as tg
except ModuleNotFoundError:
    tg = None  # type: ignore
    pass


def _make_particle():
    r_core = 100.0
    r_shell = 150.0
    n_core = 2.0
    n_shell = 1.5
    n_env = 1.0

    mat_core = pmd.materials.MatConstant(n_core**2)
    mat_shell = pmd.materials.MatConstant(n_shell**2)

    return pmd.Particle(
        mat_env=n_env,
        r_core=r_core,
        mat_core=mat_core,
        r_shell=r_shell,
        mat_shell=mat_shell,
    )


def _make_multilayer_particle():
    r_layers = torch.tensor([35.0, 55.0, 75.0, 95.0], dtype=torch.float64)
    mat_layers = [
        pmd.materials.MatConstant(2.0**2),
        pmd.materials.MatConstant(1.8**2),
        pmd.materials.MatConstant(1.6**2),
        pmd.materials.MatConstant(1.4**2),
    ]
    return pmd.Particle(
        r_layers=r_layers,
        mat_layers=mat_layers,
        mat_env=1.0,
    )


# --------------------------------------------------------------------------- #
# Test case
# --------------------------------------------------------------------------- #
@skip_if_no_tg
class TestTorchGDMStructs(unittest.TestCase):

    def setUp(self):
        self.particle = _make_particle()
        self.wavelengths = torch.tensor([600.0, 800.0], dtype=torch.float32)

        # Import classes lazily – they raise RuntimeError if torchgdm is missing.
        from pymiediff.helper.tg import (
            StructAutodiffMieEffPola3D,
            StructAutodiffMieGPM3D,
        )

        self.EffPolaCls = StructAutodiffMieEffPola3D
        self.GPMCls = StructAutodiffMieGPM3D

    # ----------------------------------------------------------------------- #
    # Point‑polarizability structure
    # ----------------------------------------------------------------------- #
    def test_struct_autodiff_mie_eff_pola_3d(self):
        struct = self.EffPolaCls(
            self.particle,
            wavelengths=self.wavelengths,
            verbose=False,
        )

        # 6×6 polarizability tensor per wavelength
        self.assertEqual(struct.alpha_data.shape, (1, len(self.wavelengths), 6, 6))

        # Position vector exists, has length 3 and lives on the same device as the particle
        self.assertTrue(hasattr(struct, "r0"))
        self.assertEqual(struct.r0.shape, (3,))

        self.assertEqual(str(struct.r0.device), str(self.particle.device))

    # ----------------------------------------------------------------------- #
    # Global‑polarizability‑matrix structure
    # ----------------------------------------------------------------------- #
    def test_struct_autodiff_mie_gpm_3d(self):
        # Use few probes / plane‑wave angles to keep CI fast.
        struct = self.GPMCls(
            self.particle,
            wavelengths=self.wavelengths,
            r_gpm=12,  # small number of GPM probe points
            n_src_pw_angles=4,  # fewer incident directions
            verbose=False,
            progress_bar=False,
        )

        # The GPM tensor is stored inside the first gpm_dict entry.
        gpm_dict = struct.gpm_dict[0]
        self.assertIn("GPM_N6xN6", gpm_dict)

        gpm = gpm_dict["GPM_N6xN6"]
        # Shape should be (N_wl, N_gpm*6, N_gpm*6)
        self.assertEqual(gpm.shape[0], len(self.wavelengths))
        self.assertEqual(gpm.shape[1], gpm_dict["n_gpm_dp"] * 6)
        self.assertEqual(gpm.shape[2], gpm_dict["n_gpm_dp"] * 6)

    def test_struct_autodiff_mie_eff_pola_3d_multilayer(self):
        particle = _make_multilayer_particle()
        wavelengths = torch.tensor([700.0], dtype=torch.float32)
        struct = self.EffPolaCls(
            particle,
            wavelengths=wavelengths,
            verbose=False,
        )
        self.assertEqual(struct.alpha_data.shape, (1, len(wavelengths), 6, 6))


# ----------------------------------------------------------------------
# Skip the whole module if torchgdm (and thus the helper) is not installed
# ----------------------------------------------------------------------
@skip_if_no_tg
class TestTorchGDMeffDpvsMie(unittest.TestCase):
    """Compare torchgdm‑based Mie against the native pymiediff Mie solver.

    --> eff. polarizability version"""

    @staticmethod
    def _make_small_particle():
        """small core‑shell sphere"""
        r_core = 30.0  # nm
        r_shell = 40.0  # nm
        n_core = 2.0
        n_shell = 1.5
        n_env = 1.0

        mat_core = pmd.materials.MatConstant(n_core**2)
        mat_shell = pmd.materials.MatConstant(n_shell**2)

        return pmd.Particle(
            mat_env=n_env,
            r_core=r_core,
            mat_core=mat_core,
            r_shell=r_shell,
            mat_shell=mat_shell,
        )

    # ------------------------------------------------------------------
    # Extinction cross‑section
    # ------------------------------------------------------------------
    def _extinction_gdm(self, particle, wl):
        """Run a minimal torchgdm simulation and return the extinction CS."""
        import torchgdm as tg

        wl_tensor = torch.tensor([wl], dtype=torch.float32)

        struct = pmd.helper.tg.StructAutodiffMieEffPola3D(
            particle, wavelengths=wl_tensor, verbose=False
        )

        env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
        sim = tg.simulation.Simulation(
            structures=[struct],
            environment=env,
            illumination_fields=[
                tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
            ],
            wavelengths=wl_tensor,
        )
        sim.run(verbose=False, progress_bar=False)
        cs = sim.get_spectra_crosssections(progress_bar=False)["ecs"][0].item()
        return cs

    def _extinction_mie(self, particle, wl):
        """Direct pymiediff Mie extinction cross‑section."""
        k0 = 2 * np.pi / wl
        cs = particle.get_cross_sections(k0=k0, backend="torch")["cs_ext"].item()
        return cs

    def test_extinction_cross_section(self):
        """Extinction cross‑section must agree within ~1 %."""
        import torchgdm as tg

        particle = self._make_small_particle()
        for wl in (550.0,):  # nm
            cs_gdm = self._extinction_gdm(particle, wl)
            cs_mie = self._extinction_mie(particle, wl)

            rel_err = abs(cs_gdm - cs_mie) / cs_mie
            self.assertLess(
                rel_err,
                0.015,
                msg=f"Extinction at {wl} nm differs by {rel_err:.2%}",
            )

    # ------------------------------------------------------------------
    # Near‑field intensity
    # ------------------------------------------------------------------
    def _nearfield_gdm(self, particle, wl, r_probe):
        """Run torchgdm and return scattered‑field intensity."""
        import torchgdm as tg

        wl_tensor = torch.tensor([wl], dtype=torch.float32)

        struct = pmd.helper.tg.StructAutodiffMieEffPola3D(
            particle, wavelengths=wl_tensor, verbose=False
        )

        env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
        sim = tg.simulation.Simulation(
            structures=[struct],
            environment=env,
            illumination_fields=[
                tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
            ],
            wavelengths=wl_tensor,
        )
        sim.run(verbose=False, progress_bar=False)
        nf = sim.get_nearfield(wl, r_probe=r_probe, progress_bar=False)
        intensity = nf["sca"].get_efield_intensity()[0].cpu().numpy()
        return intensity

    def _nearfield_mie(self, particle, wl, r_probe):
        """Direct pymiediff near‑field evaluation."""
        k0 = 2 * np.pi / wl
        nf = particle.get_nearfields(k0=k0, r_probe=r_probe.cpu().numpy(), backend="torch")
        intensity = torch.sum(torch.abs(nf["E_s"] ** 2), axis=-1).cpu().numpy()
        return intensity

    def test_nearfield_intensity(self):
        """Near‑field intensity must agree within ~1 % for several probe points."""
        import torchgdm as tg

        particle = self._make_small_particle()
        # probe points: a small square grid around the particle
        r_probe = tg.tools.geometry.coordinate_map_2d_square(
            d=250.0, n=5, r3=500.0, projection="xz"
        )["r_probe"]

        for wl in (550.0,):  # nm
            intensity_gdm = self._nearfield_gdm(particle, wl, r_probe)
            intensity_mie = self._nearfield_mie(particle, wl, r_probe)

            # point‑wise relative error, protect against division by zero
            denom = np.maximum(intensity_mie, 1e-12)
            rel_err = np.abs(intensity_gdm - intensity_mie) / denom
            max_err = np.max(rel_err)

            self.assertLess(
                max_err,
                0.015,
                msg=f"Near‑field at {wl} nm deviates up to {max_err:.2%}",
            )


@skip_if_no_tg
class TestTorchGDMeffGPMvsMie(unittest.TestCase):
    """Compare torchgdm‑based Mie against the native pymiediff Mie solver.

    --> GPM version"""

    @staticmethod
    def _make_small_particle():
        """small core‑shell sphere"""
        r_core = 30.0  # nm
        r_shell = 40.0  # nm
        n_core = 2.0
        n_shell = 1.5
        n_env = 1.0

        mat_core = pmd.materials.MatConstant(n_core**2)
        mat_shell = pmd.materials.MatConstant(n_shell**2)

        return pmd.Particle(
            mat_env=n_env,
            r_core=r_core,
            mat_core=mat_core,
            r_shell=r_shell,
            mat_shell=mat_shell,
        )

    # ------------------------------------------------------------------
    # Extinction cross‑section
    # ------------------------------------------------------------------
    def _extinction_gdm(self, particle, wl):
        """Run a minimal torchgdm simulation and return the extinction CS."""
        import torchgdm as tg

        wl_tensor = torch.tensor([wl], dtype=torch.float32)

        struct = pmd.helper.tg.StructAutodiffMieGPM3D(
            particle, wavelengths=wl_tensor, r_gpm=36, verbose=False, progress_bar=False
        )

        env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
        sim = tg.simulation.Simulation(
            structures=[struct],
            environment=env,
            illumination_fields=[
                tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
            ],
            wavelengths=wl_tensor,
        )
        sim.run(verbose=False, progress_bar=False)
        cs = sim.get_spectra_crosssections(progress_bar=False)["ecs"][0].item()
        return cs

    def _extinction_mie(self, particle, wl):
        """Direct pymiediff Mie extinction cross‑section."""
        k0 = 2 * np.pi / wl
        cs = particle.get_cross_sections(k0=k0, backend="torch")["cs_ext"].item()
        return cs

    def test_extinction_cross_section(self):
        """Extinction cross‑section must agree within ~1 %."""
        particle = self._make_small_particle()
        for wl in (550.0,):  # nm
            cs_gdm = self._extinction_gdm(particle, wl)
            cs_mie = self._extinction_mie(particle, wl)

            rel_err = abs(cs_gdm - cs_mie) / cs_mie
            self.assertLess(
                rel_err,
                0.015,
                msg=f"Extinction at {wl} nm differs by {rel_err:.2%}",
            )

    # ------------------------------------------------------------------
    # Near‑field intensity
    # ------------------------------------------------------------------
    def _nearfield_gdm(self, particle, wl, r_probe):
        """Run torchgdm and return scattered‑field intensity."""
        import torchgdm as tg

        wl_tensor = torch.tensor([wl], dtype=torch.float32)

        struct = pmd.helper.tg.StructAutodiffMieGPM3D(
            particle, wavelengths=wl_tensor, r_gpm=36, verbose=False, progress_bar=False
        )

        env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
        sim = tg.simulation.Simulation(
            structures=[struct],
            environment=env,
            illumination_fields=[
                tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
            ],
            wavelengths=wl_tensor,
        )
        sim.run(verbose=False, progress_bar=False)
        nf = sim.get_nearfield(wl, r_probe=r_probe, progress_bar=False)
        intensity = nf["sca"].get_efield_intensity()[0].cpu().numpy()
        return intensity

    def _nearfield_mie(self, particle, wl, r_probe):
        """Direct pymiediff near‑field evaluation."""
        k0 = 2 * np.pi / wl
        nf = particle.get_nearfields(k0=k0, r_probe=r_probe.cpu().numpy(), backend="torch")
        intensity = torch.sum(torch.abs(nf["E_s"] ** 2), axis=-1).cpu().numpy()
        return intensity

    def test_nearfield_intensity(self):
        """Near‑field intensity must agree within ~1 % for several probe points."""
        import torchgdm as tg

        particle = self._make_small_particle()
        # probe points: a small square grid around the particle
        r_probe = tg.tools.geometry.coordinate_map_2d_square(
            d=250.0, n=5, r3=500.0, projection="xz"
        )["r_probe"]

        for wl in (550.0,):  # nm
            intensity_gdm = self._nearfield_gdm(particle, wl, r_probe)
            intensity_mie = self._nearfield_mie(particle, wl, r_probe)

            # point‑wise relative error, protect against division by zero
            denom = np.maximum(intensity_mie, 1e-12)
            rel_err = np.abs(intensity_gdm - intensity_mie) / denom
            max_err = np.max(rel_err)

            self.assertLess(
                max_err,
                0.015,
                msg=f"Near‑field at {wl} nm deviates up to {max_err:.2%}",
            )


# ----------------------------------------------------------------------
# torchgdm API-compatibility regression tests
# ----------------------------------------------------------------------
@skip_if_no_tg
class TestTorchGDMApiCompat(unittest.TestCase):
    """Guard against the torchgdm internals pymiediff depends on moving.

    torchgdm 0.58 moved the GPM tools from ``struct.eff_model_tools`` to
    ``struct.gpm_tools``, which broke ``StructAutodiffMieGPM3D`` with a bare
    ``ModuleNotFoundError``. The autodiff monkeypatch silently stopped applying
    in the same release because ``_get_full_Gdotalpha`` left ``LinearSystemBase``.
    """

    _ACCEPTED_MODULES = (
        "torchgdm.gpm",
        "torchgdm.struct.gpm_tools",
        "torchgdm.struct.eff_model_tools",
    )

    def test_gpm_tool_resolver_resolves(self):
        """The GPM extraction helper resolves from a known torchgdm location."""
        from pymiediff.helper.tg import _import_gpm_tool

        func = _import_gpm_tool("extract_gpm_from_fields")
        self.assertTrue(callable(func))
        module = getattr(func, "__module__", "") or ""
        self.assertTrue(
            module.startswith(self._ACCEPTED_MODULES),
            msg=f"unexpected provider module for extract_gpm_from_fields: {module}",
        )

    def test_gpm_tool_resolver_error_names_all_paths(self):
        """A missing helper must name every path tried, not just the last one."""
        from pymiediff.helper.tg import _import_gpm_tool

        with self.assertRaises(ImportError) as ctx:
            _import_gpm_tool("extract_gpm_from_definitely_not_there")
        msg = str(ctx.exception)
        for path in (
            "torchgdm.struct.gpm_tools",
            "torchgdm.struct.eff_model_tools",
            "extract_gpm_from_definitely_not_there",
        ):
            self.assertIn(path, msg)

    def test_patch_torchgdm_autodiff_actually_applies(self):
        """The autodiff patch must land on the classes that define the method.

        It used to assign onto ``LinearSystemBase``, which stopped defining
        ``_get_full_Gdotalpha`` in torchgdm 0.58. Such a patch is a silent no-op,
        so assert on the class ``__dict__`` rather than mere attribute existence.
        """
        import torchgdm.linearsystem as ls
        from pymiediff.helper.tg import patch_torchgdm_autodiff

        report = patch_torchgdm_autodiff()

        self.assertIsInstance(report, dict)
        if report.get("native_autodiff"):
            # torchgdm >= 0.62: autograd-safe, nothing may be patched
            for key in ("_get_full_Gdotalpha", "_zero_fill_nonpolarizable_fields", "solve"):
                self.assertEqual(report[key], [])
            return
        self.assertEqual(
            report["_get_full_Gdotalpha"],
            sorted(report["_get_full_Gdotalpha"]),
        )
        self.assertGreater(
            len(report["_get_full_Gdotalpha"]),
            0,
            msg=f"autodiff patch was a no-op, report: {report}",
        )
        for cls_name in report["_get_full_Gdotalpha"]:
            func = getattr(ls, cls_name).__dict__["_get_full_Gdotalpha"]
            self.assertEqual(func.__name__, "_get_full_Gdotalpha_no_inplace")

    def test_patch_torchgdm_autodiff_skips_incompatible_signature(self):
        """Solver classes with a different signature must be left alone.

        torchgdm's deprecated ``_LinearSystemFullInverse`` defines a
        ``_get_full_Gdotalpha`` taking positions/polarizabilities/self_terms.
        Replacing it with the ``sim``-based implementation would corrupt it.
        """
        import inspect

        import torchgdm.linearsystem as ls
        from pymiediff.helper.tg import patch_torchgdm_autodiff

        report = patch_torchgdm_autodiff()
        patched = set(report["_get_full_Gdotalpha"])

        for cls_name in dir(ls):
            cls = getattr(ls, cls_name, None)
            if not isinstance(cls, type):
                continue
            func = cls.__dict__.get("_get_full_Gdotalpha")
            if func is None or func.__name__ == "_get_full_Gdotalpha_no_inplace":
                continue
            params = set(inspect.signature(func).parameters)
            self.assertFalse(
                {"sim", "G_func", "wavelength"} <= params,
                msg=f"{cls_name} defines a compatible signature but was not patched",
            )

    def test_gpm_keeps_autograd_graph(self):
        """The extracted GPM must stay differentiable w.r.t. particle radius.

        torchgdm 0.64 made GPM fits passive and reciprocal by default, which
        detaches the result; the bridge must request the differentiable fit.
        """
        r = torch.tensor(40.0, requires_grad=True)
        particle = pmd.Particle(
            mat_env=1.0, r_core=r, mat_core=pmd.materials.MatConstant(3.5**2)
        )
        struct = pmd.helper.tg.StructAutodiffMieGPM3D(
            particle,
            wavelengths=torch.tensor([600.0]),
            r_gpm=8,
            n_src_pw_angles=3,
            verbose=False,
            progress_bar=False,
        )
        gpm = struct.gpm_dict[0]["GPM_N6xN6"]
        self.assertTrue(gpm.requires_grad)
        (g,) = torch.autograd.grad(gpm.abs().sum(), r)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs()), 0.0)

    def test_coupled_simulation_gradient_matches_finite_difference(self):
        """Gradients through a coupled torchgdm simulation match FD."""
        import torchgdm as tg

        from pymiediff.helper.tg import patch_torchgdm_autodiff

        patch_torchgdm_autodiff()
        wl = torch.tensor([600.0])

        def ecs(r_core):
            p1 = pmd.Particle(
                mat_env=1.0, r_core=r_core, mat_core=pmd.materials.MatConstant(3.5**2)
            )
            p2 = pmd.Particle(
                mat_env=1.0,
                r_core=torch.tensor(50.0),
                mat_core=pmd.materials.MatConstant(2.0**2),
            )
            s1 = pmd.helper.tg.StructAutodiffMieEffPola3D(p1, wavelengths=wl, verbose=False)
            s2 = pmd.helper.tg.StructAutodiffMieEffPola3D(
                p2, wavelengths=wl, verbose=False
            ).translate([250.0, 0, 0])
            sim = tg.simulation.Simulation(
                structures=[s1, s2],
                environment=tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0),
                illumination_fields=[
                    tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
                ],
                wavelengths=wl,
            )
            sim.run(verbose=False, progress_bar=False)
            return sim.get_spectra_crosssections(progress_bar=False)["ecs"].sum()

        r = torch.tensor(60.0, requires_grad=True)
        (g,) = torch.autograd.grad(ecs(r), r)
        h = 0.5
        fd = (ecs(torch.tensor(60.0 + h)) - ecs(torch.tensor(60.0 - h))) / (2 * h)
        self.assertLess(abs(float(g) - float(fd)) / abs(float(fd)), 5e-3)

    def test_gpm_struct_and_simulation_match_mie(self):
        """End-to-end: a GPM structure reproduces the native Mie extinction."""
        import torchgdm as tg
        from pymiediff.helper.tg import patch_torchgdm_autodiff

        # the repaired patch is now genuinely active, so exercise it here
        patch_torchgdm_autodiff()

        particle = self._make_small_particle()
        wl_tensor = torch.tensor([550.0], dtype=torch.float32)

        struct = pmd.helper.tg.StructAutodiffMieGPM3D(
            particle, wavelengths=wl_tensor, r_gpm=18, verbose=False, progress_bar=False
        )
        env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
        sim = tg.simulation.Simulation(
            structures=[struct],
            environment=env,
            illumination_fields=[
                tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)
            ],
            wavelengths=wl_tensor,
        )
        sim.run(verbose=False, progress_bar=False)
        cs_gdm = sim.get_spectra_crosssections(progress_bar=False)["ecs"][0].item()

        cs_mie = particle.get_cross_sections(
            k0=2 * np.pi / 550.0, backend="torch"
        )["cs_ext"].item()
        rel_err = abs(cs_gdm - cs_mie) / cs_mie
        self.assertLess(rel_err, 0.015, msg=f"GPM extinction off by {rel_err:.2%}")

    @staticmethod
    def _make_small_particle():
        r_core = 30.0  # nm
        r_shell = 40.0  # nm
        return pmd.Particle(
            mat_env=1.0,
            r_core=r_core,
            mat_core=pmd.materials.MatConstant(2.0**2),
            r_shell=r_shell,
            mat_shell=pmd.materials.MatConstant(1.5**2),
        )



# --------------------------------------------------------------------------- #
# 2D: infinite cylinders
# --------------------------------------------------------------------------- #
class _DoublePrecision:
    """torchgdm in double precision inside the block (global setting)."""

    def __enter__(self):
        self.previous = tg.set_precision("double")

    def __exit__(self, *args):
        tg.set_precision(self.previous)


def _tg_2d_run(structures, inc, wl):
    env = tg.env.EnvHomogeneous2D(env_material=1.0)
    sim = tg.Simulation(
        structures=structures, illumination_fields=[inc], environment=env, wavelengths=wl
    )
    sim.run(verbose=0, progress_bar=False)
    return sim


def _pw_2d(pol, angle=0.0):
    """torchgdm 2D plane wave; its wave vector is (-sin a, 0, cos a)."""
    e0s, e0p = (1.0, 0.0) if pol == "par" else (0.0, 1.0)
    return tg.env.freespace_2d.PlaneWave(e0s=e0s, e0p=e0p, inc_angle=angle)


@skip_if_no_tg
class TestTorchGDM2DCylinders(unittest.TestCase):

    def test_mie_coefficients_in_torchgdm_layout(self):
        from torchgdm.tools.mie import mie_ab_cylinder_2d

        wl = torch.tensor([500.0, 700.0])
        cyl = pmd.Cylinder(r_layers=[80.0], eps_layers=[12.0 + 0.3j], mat_env=1.3)
        a, b = pmd.helper.tg.mie_ab_cylinder_2d_AD(cyl, wl, n_max=3)
        a_ref, b_ref = mie_ab_cylinder_2d(
            wl, radii=80.0, materials=12.0 + 0.3j, environment=1.3**2, m_max=4,
            backend="scipy",
        )
        torch.testing.assert_close(a.to(a_ref.dtype), a_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(b.to(b_ref.dtype), b_ref, rtol=1e-5, atol=1e-6)

    def test_eff_pola_2d_matches_torchgdm_mie_cylinder(self):
        wl = torch.tensor([500.0, 650.0, 800.0])
        env = tg.env.EnvHomogeneous2D(env_material=1.0)
        cyl = pmd.Cylinder(r_layers=[70.0], eps_layers=[3.6**2 + 0.01j], mat_env=1.0)
        s_ad = pmd.helper.tg.StructAutodiffMieEffPola2D(cyl, wl, verbose=False)
        s_tg = tg.struct2d.StructMieCylinderEffPola2D(
            wavelengths=wl, radii=[70.0], materials=[3.6**2 + 0.01j], environment=1.0
        )
        for w in wl:
            a_ad = s_ad.get_polarizability_6x6(w, env)
            a_tg = s_tg.get_polarizability_6x6(w, env)
            rel = (a_ad - a_tg).abs().max() / a_tg.abs().max()
            self.assertLess(float(rel), 1e-5)

    def test_classes_check_particle_type(self):
        wl = torch.tensor([600.0])
        sphere = _make_particle()
        cyl = pmd.Cylinder(r_layers=[70.0], eps_layers=[4.0], mat_env=1.0)
        with self.assertRaisesRegex(TypeError, "pymiediff.Cylinder"):
            pmd.helper.tg.StructAutodiffMieEffPola2D(sphere, wl, verbose=False)
        with self.assertRaisesRegex(TypeError, "2D tools"):
            pmd.helper.tg.StructAutodiffMieEffPola3D(cyl, wl, verbose=False)

    def test_gpm_2d_matches_mie(self):
        """Cross sections (normal incidence) and scattered near fields at
        oblique incidence of a core-shell (metal core) cylinder GPM against
        pymiediff; copies of the structure work."""
        with _DoublePrecision():
            wl = torch.tensor([500.0, 650.0], dtype=torch.float64)
            k0 = 2 * torch.pi / wl
            r_layers, eps_layers = [90.0, 130.0], [-12 + 1j, 2.25]
            cyl = pmd.Cylinder(r_layers=r_layers, eps_layers=eps_layers, mat_env=1.0)
            s = pmd.helper.tg.StructAutodiffMieGPM2D(
                cyl, wl, r_gpm=8, verbose=False, progress_bar=False
            )
            ref = pmd.cylinder.cross_sections(k0, r_layers, eps_layers, 1.0)
            for pol in ("par", "perp"):
                sim = _tg_2d_run([s], _pw_2d(pol), wl)
                for i, w in enumerate(wl):
                    scs = sim.get_crosssections(w, progress_bar=False)["scs"]
                    scs = torch.as_tensor(scs).flatten()[0].real
                    rel = abs(float(scs) - float(ref["cs_sca_" + pol][0, i]))
                    rel /= float(ref["cs_sca_" + pol][0, i])
                    self.assertLess(rel, 2e-3, msg=f"{pol} at {float(w)} nm")

            # scattered E at oblique incidence, beyond the fit probes
            phi = torch.linspace(0, 2 * torch.pi, 37, dtype=torch.float64)[:-1]
            rp = torch.stack([300 * torch.sin(phi), 0 * phi, 300 * torch.cos(phi)], -1)
            angle = 0.7
            e_ref, _, e_inc, _ = pmd.helper.tg._eval_mie_cylinder_all_configs(
                cyl, [torch.tensor(angle)], k0[:1], rp, torch.zeros(1, 3)
            )
            env = tg.env.EnvHomogeneous2D(env_material=1.0)
            for ip, pol in enumerate(("par", "perp")):
                inc = _pw_2d(pol, angle)
                e0 = inc.get_efield(torch.zeros(1, 3), wl[0], env)[0]
                c = (e0 @ e_inc[0, ip, 0].conj()) / (e_inc[0, ip, 0].abs() ** 2).sum()
                nf = _tg_2d_run([s], inc, wl[:1]).get_nearfield(wl[0], rp, progress_bar=False)
                ref_e = c * e_ref[0, ip]
                rel = (nf["sca"].efield[0] - ref_e).abs().max() / ref_e.abs().max()
                self.assertLess(float(rel), 2e-3, msg=pol)

            s2 = s.copy([[-200.0, 0, 0], [200.0, 0, 0]])
            self.assertIsInstance(s2, pmd.helper.tg.StructAutodiffMieGPM2D)
            self.assertEqual(len(s2.get_all_positions()), 16)

    def test_gradients_2d_coupled_simulation(self):
        """Two coupled cylinders (line dipole + GPM): d(ecs)/d(radius, eps)
        through the torchgdm simulation matches finite differences."""
        with _DoublePrecision():
            wl = torch.tensor([600.0], dtype=torch.float64)

            def ecs(r_out, eps_core, cls, pol):
                kw = dict(r_gpm=6, progress_bar=False) if cls is pmd.helper.tg.StructAutodiffMieGPM2D else {}
                c1 = pmd.Cylinder(
                    r_layers=torch.stack([0.7 * r_out, r_out]),
                    eps_layers=torch.stack(
                        [eps_core, torch.tensor(2.25 + 0j, dtype=torch.complex128)]
                    ),
                    mat_env=1.0,
                )
                c2 = pmd.Cylinder(r_layers=[50.0], eps_layers=[6.0], mat_env=1.0)
                s1 = cls(c1, wl, verbose=False, **kw)
                s2 = pmd.helper.tg.StructAutodiffMieEffPola2D(c2, wl, verbose=False)
                s2 = s2.translate([300.0, 0, 0])
                sim = _tg_2d_run([s1, s2], _pw_2d(pol, 0.3), wl)
                cs = sim.get_crosssections(wl[0], progress_bar=False)["ecs"]
                return torch.as_tensor(cs).flatten()[0].real

            for cls in (
                pmd.helper.tg.StructAutodiffMieEffPola2D,
                pmd.helper.tg.StructAutodiffMieGPM2D,
            ):
                for pol in ("par", "perp"):
                    r = torch.tensor(110.0, dtype=torch.float64, requires_grad=True)
                    e = torch.tensor(12.0 + 0.5j, dtype=torch.complex128, requires_grad=True)
                    g_r, g_e = torch.autograd.grad(ecs(r, e, cls, pol), [r, e])
                    r0, e0 = r.detach(), e.detach()
                    fd_r = (ecs(r0 + 0.05, e0, cls, pol) - ecs(r0 - 0.05, e0, cls, pol)) / 0.1
                    fd_e = (ecs(r0, e0 + 0.01, cls, pol) - ecs(r0, e0 - 0.01, cls, pol)) / 0.02
                    msg = f"{cls.__name__} {pol}"
                    self.assertLess(abs(float(g_r - fd_r)) / abs(float(fd_r)), 2e-3, msg=msg)
                    # dRe(eps): AD of the real part of a real function
                    self.assertLess(
                        abs(float(g_e.real - fd_e)), 2e-3 * float(abs(fd_r) * 110 / 12) + 2e-2 * abs(float(fd_e)),
                        msg=msg,
                    )

if __name__ == "__main__":
    unittest.main(argv=["first-arg-is-ignored"], exit=False)
