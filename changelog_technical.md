# changelog - technical details

The complete list of changes from v0.13 on, with measured accuracies and migration details.
For a short summary of each version see `changelog.md` (documentation page "changelog").
Versions up to v0.12 are listed in `changelog.md` only.

## [v0.15] - 2026-12-11

### Added - infinite cylinders (2D Mie theory, roadmap phases F1, F2 and F3)

 - new module `pymiediff.cylinder`: `mie_coefficients`, `cross_sections`,
   `angular_scattering` for homogeneous circular cylinders (axis along y) in a lossless
   medium at normal incidence (Bohren & Huffman Sec. 8.4), batched over cylinders and
   wavelengths with the shapes of the sphere API (`r_layers` `(N, 1)`, `eps_layers`,
   `eps_env`; dimension 0 = order). Coefficients `b_n` (incident E parallel to the axis,
   B&H case I) and `a_n` (E perpendicular, case II) for n = 0..n_max, in the form of
   B&H Eq. 8.38 divided by J_n(mx), so only the log-derivative D_n(mx) of the complex
   internal argument is needed.
 - Outputs per polarization (`_par`, `_perp`) and unpolarized (mean): `q_ext`, `q_sca`,
   `q_abs` (relative to `cs_geo` = 2r) and `cs_*` (per unit length); order-resolved
   `q_ext_orders`, `q_sca_orders` `(2, n_max + 1, ...)` with the factor 2 of +-n;
   angular `T_par`, `T_perp`, `i_*`, and `dcs_* = 2 |T|^2 / (pi k)` whose integral over
   0..2 pi is `cs_sca`.
 - new `pmd.Cylinder` (subclass of `Particle`: same materials, layers and devices).
   `get_nearfields` raises `NotImplementedError` (phase F2).
 - special functions (`pymiediff.special`), pure torch with autograd:
   - `bessel_jy_real(n_max, x)`: J_n, Y_n of real argument. J_n by Miller's downward
     recurrence on values with per-element rescaling (no division by Bessel values:
     finite gradients also at zeros of J_n), normalized with J_0 + 2 sum J_2k = 1; Y_0,
     Y_1 from the Neumann series, Y_n by upward recurrence. ~1e-15 absolute vs scipy up
     to x = 800, n = 50. (`torch.special.bessel_j0` etc. are only ~1e-7 accurate and
     have no autograd.)
   - `cyl_D1_n(n_max, z)`: D_n = J_n'/J_n of complex argument by downward recurrence
     from beyond the turning point (as the spherical D1).
 - multilayer cylinders (F3): layer recursion of the admittances (m f'/f for E
   parallel, f'/(m f) for E perpendicular), with f = J_n + Q H_n in each shell (Yang /
   Peña-Pal structure with cylindrical functions). New special functions for complex
   arguments, pure torch:
   - Miller J_n(z) scaled by exp(i s z), s = sign(Im z), normalized with the
     Jacobi-Anger sum exp(-i s z) = J_0 + 2 sum (-i s)^n J_n (no cancellation for any
     complex z; ~1e-14 vs scipy up to Im z = 80);
   - `cyl_DH_n`: D^H_n = H_n'/H_n, upward from D^H_0 of Steed's continued fraction
     (|z| >= 2, depth 60) or the Neumann series of Y_0, Y_1 (|z| < 2);
   - `cyl_jh_ratio_n`: `R_n = [J_n/H_n](z1) / [J_n/H_n](z2)` from R_0 (1/H_0 by the
     Wronskian, no overflow) and an upward recurrence in D_n, D^H_n.
   Validation: vs mpmath (200 digits) to 1e-15 for core-shell, 3- and 4-layer
   cylinders, a 1.2 um Ag-like shell (Im z ~ 94), a 1 nm metal film and a 2 nm metal
   core in an 800 nm Si cylinder (2e-13); treams to 1e-8; layers of one material
   reproduce the homogeneous cylinder to 2e-16; gradcheck. 200 core-shell cylinders x
   64 wavelengths: 0.24 s CPU, 0.06 s GPU. `mie_coefficients` returns `m` and
   `x_layers` with a layer axis `(N_part, L, N_k0)`; `x` is the outer size parameter.
 - Y_n overflows for n >> x (thin and thick cylinders in one batch, and n_max ~ |m x|
   for high-index or metallic cylinders): `bessel_jy_real` caps |Y_n| at
   finfo.max**0.45 (zero gradient) instead of returning -inf, the coefficients there
   (< 1 / big) are set to 0; values and gradients stay finite. (Before the cap, -inf in
   the graph gave NaN gradients w.r.t. the outer radius from x ~ 300 for Si-like
   cylinders, although the forward values were right.)
 - Large cylinders: stable up to x ~ 1e4 (35 000 orders for n = 3.5). Vs mpmath at
   x ~ 1000-1300, all orders to 4e-14 (metal m = 0.1 + 3.5i, Si/SiO2 core-shell, 2 um
   and 30 um Ag shells, 20 nm Au film); vs scipy to 2e-11 at x = 1e4; lossless 3-layer
   q_abs ~ 1e-12 at x = 1e4; splitting one material into layers changes nothing
   (4e-16); autograd = finite differences at x = 1000. Real-argument J_n, Y_n:
   error / |H_n| ~ 1e-13 (x = 1e3) to 2e-11 (x = 2e4), the x * eps conditioning.
 - Truncation: x + 4 x^(1/3) + 2, at least |m x|, largest of the batch.
 - near fields of cylinders (F2): `pmd.cylinder.nearfields` and `pmd.Cylinder.get_nearfields`,
   E and Z0*H (incident, scattered/internal, total) for both polarizations (keys `E_t_par`,
   `H_s_perp`, ...), shape `(N_part, N_k0, N_pos, 3)`, axis = y, wave along +z; `chunk_size`
   with activation checkpointing, `n_max` = far-field order + 15, as for spheres. Inside a
   layer the field is `A [J_n(w)/e^lam_2 + Theta e^(lam_1 - lam_2) H_n(w)/H_n(z1)]` with
   bounded ratios only; the amplitudes A are carried inwards from value and derivative at
   each interface (least squares: no loss at nodes of the field). Validation: vs a direct
   solution of the boundary conditions (scipy) to 1e-13 in all regions (homogeneous,
   core-shell, metal shell, 3 layers, 1 nm metal film); Maxwell's curl equations by finite
   differences, continuity of tangential E, H and of eps E_normal (1e-11 to 1e-10, also for a
   1.2 um Ag shell with fields ~e^-94 inside, a 2 nm metal core in 800 nm Si, x ~ 63);
   Poynting flux through a circle = C_sca and C_abs of `cross_sections` to 1e-15; gradcheck
   w.r.t. radii, permittivity and positions; chunks, batches, single precision, GPU.
 - multilayer recursion without poles: the admittance at the outer surface of a layer is
   `(Md_2 + u D^H_2) / (M_2 + u)` with J_n, J_n' as mantissa x exp(envelope) from Miller's
   algorithm (`special.cyl_j_data`), instead of `(D_n(z2) + Qt D^H_n(z2)) / (1 + Qt)`, where
   D_n and Qt both have poles at the zeros of J_n(z2). Before, a lossless shell with
   m x exactly at a zero of J_n gave O(1) errors in all orders (eps / distance nearby, e.g.
   2.5e-8 at a relative distance of 1e-9); now 1e-15. New `special.cyl_j_ratio_n` (order by
   order, a zero of J_k affects order k only) and `special.cyl_h_ratio_n` (upward product,
   H_n has no zeros for Im z >= 0); `cyl_jh_ratio_n` is built from them. At x ~ 1000 the
   coefficients change by ~3e-13 (the x * eps level of both methods).
 - no denormal numbers in the Miller recurrences (orders 1e154 below order 0 are set to 0;
   exponent differences are clamped at ~1e-290): denormals slowed CPU evaluations by up to 3x.
 - Validation (`tests/test_cylinder.py`, 21 tests): coefficients vs scipy (complex
   Bessel functions) to 1e-12 for dielectric, absorbing, metal (in a medium), large
   (x ~ 50) and thin cylinders; one case vs mpmath to 1e-15; cross widths vs
   `treams.TMatrixC` to 1e-6 (treams differs by ~3e-8 at all orders); lossless
   q_abs ~ 0 and lossy q_abs > 0; angular integral and optical theorem to 1e-12;
   quasi-static limit of thin wires (2D polarizabilities (eps - 1) pi r^2 and
   2 (eps - 1)/(eps + 1) pi r^2); 0.5 nm and 3 um cylinders in one batch (double and
   single precision); gradcheck; CUDA.
 - Speed: 200 cylinders x 64 wavelengths: 50 ms CPU, 13 ms GPU (RTX 4090).
 - offline guide: new topic `cylinders`; overview and skill mention cylinders. Gallery
   example `ex_12_cylinders` (spectra, orders, angular patterns, radius gradient).

### Added - cylinders in torchgdm 2D (roadmap phase F4b)

 - `pmd.helper.tg.StructAutodiffMieEffPola2D(cylinder, wavelengths)`: torchgdm
   `StructEffPola2D` with the diagonal line-dipole tensor of torchgdm's
   `StructMieCylinderEffPola2D` (alpha_E,y = i b_0 / (pi k0^2), alpha_E,xz = 2i a_1 /
   (pi k0^2), alpha_H,xz = 2i a_0 / (pi k0^2 n^2), alpha_H,y = i b_1 / (pi k0^2 n^2) in
   pymiediff naming), from `pmd.cylinder.mie_coefficients`: differentiable and for any
   number of layers. Warns where an order-2 coefficient exceeds 0.15. Agrees with
   torchgdm's class to 1e-7 (float32).
 - `pmd.helper.tg.StructAutodiffMieGPM2D(cylinder, wavelengths, r_gpm)` and
   `extract_GPM_cylinder_miediff`: 2D GPM fitted with torchgdm's
   `extract_gpm_from_fields` (2D environment) to pymiediff near fields of plane waves at
   `n_src_pw_angles=36` directions in the xz plane, both polarizations (72
   illuminations), at `n_probe=100` probes on a circle 30 nm outside the cylinder. All
   fields come from one `cylinder.nearfields` call (probe positions rotated instead of
   the source). Integer `r_gpm`: Halton points in the cross section as torchgdm's
   T-matrix extraction. Unconstrained, differentiable fit as for spheres. `copy()`
   (torchgdm re-creating the structure) passes the arguments to `StructGPM2D`.
 - `pmd.helper.tg.mie_ab_cylinder_2d_AD`: coefficients in torchgdm's layout (torchgdm
   `a_n` = pymiediff `b_n`, E along the axis; `b_n` = `a_n`). Equal to torchgdm's scipy
   backend to 5e-7 (its float32).
 - `combine_gpm_structures_autodiff` also combines 2D GPM structures.
 - offline guide topic `torchgdm`: section "Infinite cylinders (2D)" (conventions:
   torchgdm `e0s` = `par`, incidence along +z = `inc_angle=0`, swapped coefficient names; the GPM fit samples incidence directions with torchgdm's `inc_angle` convention); gallery example
   `ex_13_cylinders_torchgdm` (single wire vs Mie, dimer spectra and near field, gradient
   vs finite differences).
 - Validation (`tests/test_tg_classes.py`, `TestTorchGDM2DCylinders`): GPM cross sections
   (both polarizations, Au-like core / dielectric shell, r = 130 nm) within 3e-4 of
   pymiediff for r_gpm = 8 (homogeneous r = 120 nm, r_gpm = 5: 7e-3; the single line
   dipole is limited by order 2, as torchgdm's own models). Scattered fields at oblique
   in-plane incidence (0, 0.7, 2.5 rad) at 1.4 and 3 radii: 1e-4 (par) to 3e-4 (perp)
   with r_gpm = 10 (line dipole: up to 0.44 for this cylinder). Same or better accuracy than
   torchgdm's treams-based `StructMieCylinderGPM2D` at the same dipole positions, 7-45x
   faster to build (0.5-0.8 s vs 5.6-36 s for 6 wavelengths); a coupled dimer of both
   agrees to 9e-4. Gradients (radius, core permittivity) through coupled torchgdm 2D
   simulations vs finite differences: line dipole 1e-5, GPM ~1e-3 (the fit's ridge is
   chosen on detached data, so the gradient is that of a fixed ridge).

### Added - cylinders at oblique incidence (roadmap phase F4a)

 - keyword `angle_incidence` (radians, angle zeta between the wave vector and the axis,
   B&H's zeta, in (0, pi); default `None` = normal incidence, exactly the previous
   results) for `cylinder.mie_coefficients`, `cross_sections`, `angular_scattering`,
   `nearfields` and the `pmd.Cylinder` methods. Wave vector k (0, cos zeta, sin zeta).
   One scalar per call (Python number in the solver precision, or a tensor: gradients
   with respect to the angle).
 - Polarizations: `par` = E in the plane of the axis and the wave vector,
   (0, sin zeta, -cos zeta); `perp` = E along x. New coefficients `a_n_cross` (B&H a_nI,
   `par` into the other polarization) and `b_n_cross` (b_nII = -a_nI, checked to 1e-16),
   normalized to the axial incident field E_0 sin zeta. Cross sections stay per unit
   length with `cs_geo = 2r`; the cross-polarized part adds to `q_sca`
   (`(2/x) sum w_n (|b_n|^2 + |a_n_cross|^2)`), extinction is `(2/x) Re sum w_n b_n` as
   before. Angular scattering on the cone around the axis: new `T_par_cross`,
   `T_perp_cross` (`2 sum a_n_cross sin(n theta)`, ...), `i_*` and `dcs_*` include them.
   Near fields with the phase exp(i k cos(zeta) y) (the y coordinate of `r_probe` now
   matters at oblique incidence).
 - Method: axial fields s = (E_y, Z0 H_y / n_env) per order; transverse arguments
   xi = x sin zeta outside and mu_l x_l, mu_l = sqrt(m_l^2 - cos^2 zeta) (Im >= 0,
   imaginary for evanescent layers) inside. The admittances of the layer recursion
   become 2x2 matrices (coupling n cos(zeta) / (mu^2 x) at every interface); the
   recursion of F3 (Theta, u, f'/f) keeps its form as commuting matrix functions,
   explicit 2x2 algebra, no eigen-decomposition, so it stays bounded for thick lossy
   shells. Near-field amplitudes per layer by 2x2 least squares from value and
   derivative, as before. At normal incidence the matrices are diagonal and the results
   equal the previous ones (all earlier tests unchanged); timing unchanged at normal
   incidence, near fields ~1.3x slower at oblique incidence (cross-polarized sums).
 - Validation (`tests/test_cylinder_oblique.py`): coefficients (co- and cross-polarized)
   and near fields inside, outside and at the interfaces, at random y, against an
   independent scipy solution of the full boundary-value problem in the exp(i n phi)
   basis (orders -N..N, J/Y per layer): ~1e-12, six cases (homogeneous, core-shell,
   3 layers, metal shell at zeta > pi/2, evanescent air core in glass, 1 nm metal film).
   Cross sections per polarization vs treams (`TMatrixC.cylinder` with k_z, plane-wave
   illumination): 1e-7 for homogeneous and multilayer cylinders (treams returns 0 for
   some angles, e.g. 0.64 rad with r = 400 nm; those are not used). Maxwell's curl
   equations including d/dy by finite differences, interface conditions, Poynting flux
   = cs_sca and cs_abs to 1e-11 (also a 1.2 um Ag-like shell). Energy conservation of
   lossless cylinders down to zeta = 0.05; zeta and pi - zeta equal; `angle_incidence=pi/2`
   equals the default to 1e-13; optical theorem and angular integral; gradcheck with
   respect to the angle, radii, permittivity and positions; single precision, chunks,
   `pmd.Cylinder`.
 - Bug found on the way: a Python-number angle went through float32 (1e-8 errors, and
   cos(pi/2) ~ 4e-8 instead of 6e-17); it is now converted in the solver precision.
 - Docs: guide topic `cylinders` section "Oblique incidence", conventions, gallery
   example `ex_12_cylinders` (spectra versus angle, cross-polarized share and its
   derivative with respect to the angle).

### Fixed - torchgdm bridge precision

 - the bridge imported `DTYPE_FLOAT` / `DTYPE_COMPLEX` from `torchgdm.constants` by name,
   which freezes them at import (single precision): after `tg.set_precision("double")` the
   models were still single precision and a simulation refused them. Now it asks
   `torchgdm.constants.dtype_float()` / `dtype_complex()` (torchgdm >= 0.64; the constants
   before).

### Fixed - input precision

 - Python numbers and lists (e.g. `eps_env=1.77`, `r_layers=[80.3]`, `k0` as float) went
   through `torch.as_tensor` and became float32 / complex64, so double-precision results
   were limited to ~1e-8 relative accuracy (sphere solver and `Particle`). New helper
   `helper._as_tensor`: Python numbers and lists become float64 / complex128, integers
   float64; tensors and numpy arrays keep their dtype (and their autograd graph). Used for
   all inputs of the functional API and of `Particle`.

### Fixed - review cleanup (T14, T15, P6)

 - `scipy` backend: the autograd Functions of `special.sph_jn`, `sph_yn`, `sph_jn_der` and
   `sph_yn_der` were `once_differentiable`. A double backward raised no error but dropped the
   second derivative of the Bessel functions, so Hessians were wrong (e.g. d²q_sca/dr² =
   8.2e-5 instead of 3.0e-4 for a core-shell sphere). The backward passes now use torch
   operations on the autograd Functions themselves: j_n' through `sph_jn_der`, and
   j_n'' = -(2/z) j_n' - (1 - n(n+1)/z²) j_n from the spherical Bessel equation (same for
   y_n), so derivatives of any order are exact. Tests: `gradgradcheck` of the four functions,
   and the scipy Hessian of a cross section equals the `pena` Hessian.
 - torchgdm bridge: `rotation_x/y/z` built their matrices with `torch.as_tensor` from
   tensors, which cuts the autograd graph; now `torch.stack` (same values, same default
   dtype). The sphere tools checked `type(p) == pmd.Particle` with `assert`; now
   `_require_sphere` / `_require_cylinder` raise `TypeError`. Because `pmd.Cylinder`
   subclasses `pmd.Particle`, a cylinder given to a sphere tool gets a message that points
   to the 2D tools.
 - `multishell.mie_coefficients` computed `n_layers_rel = sqrt(eps_layers)` twice;
   `_squeeze_dimensions` uses `isinstance` (accepts tensor subclasses).
 - Not changed: `Particle` methods keep squeezing every axis of length 1, as documented in
   the guide (changing it would change output shapes for existing code).

### Fixed - sphere solver at m x = j π (interface ratio Q_n)

 - `special.pena_Q_n` (Peña & Pal 2009, Eq. 19) started the upward recurrence at
   Q_0 ~ sin(z1) / sin(z2), with z1 = m_l x_{l-1}, z2 = m_l x_l. If a lossless layer has
   z1 or z2 exactly a multiple of π, Q_0 is infinite or 0/0, made of rounding noise, and
   Eq. 19b multiplies it by z D1_1(z) + 1 = z sin(z) / psi_1(z) = 0: every order came out
   wrong, by O(1). Example: core 400 nm (eps 4+0.5i), shell 600 nm (eps 16), eps_env 1.33,
   800 nm: Qsca 1.5426 instead of 0.906179 (100-digit mpmath solution of the boundary
   conditions; scattnlay, which uses the same recurrence, gives 1.577). A nudge of 1e-4 nm
   removed the error, so wavelength sweeps rarely showed it, but round inputs hit it
   (shell n = 1.5, r = 300 nm, 450 nm in vacuum: z = 2π). Now Q_1 is computed in closed
   form, with the sin factors cancelled analytically and e^{-Im z} scaling (bounded for
   Im z >= 0); Q_0 is only used for order 0, which the coefficients do not need. Agrees
   with the old Q_1 to 4e-14 elsewhere. Scans of 4001 wavelengths for four core-shell
   particles: pena vs scipy <= 5e-10 (was up to 0.49). Test: Qsca / Qext vs the mpmath
   values in double and single precision.

### Changed - `scipy` near fields (T13)

 - The old core-shell near-field code for `backend="scipy"` (about 220 lines; it evaluated
   the VSH with the torch Bessel functions whatever the backend, so it was no independent
   check) is removed. All backends use the multilayer field assembly; with `"scipy"` the
   interface recursion and the radial functions at the positions come from scipy's
   spherical Bessel functions (new `special.riccati_bessel_scipy`), and the Mie coefficients
   from the scipy backend. Near the origin (z_n/rho + z_n' instead of D1 z_n) the fields
   stay finite where j_n underflows. Agrees with `pena` to ~1e-14 (homogeneous, metal core,
   large lossy core-shell, at the origin and on interfaces); gradients agree to 1e-10.
   Still homogeneous / core-shell only for `"scipy"`.

### Added - documentation for AI coding agents

Modelled on torchgdm's agent documentation, so that agents (also small local models)
find and use pymiediff correctly without reading the source.

 - new subpackage `pymiediff.guide`, the offline guide (Markdown pages in the package, so
   always the installed version):
   - `python -m pymiediff.guide`: overview (what pymiediff does and does not, the mental
     model, a complete script that writes JSON and PNG, units and conventions, eight
     traps: k0 vs. wavelength, refractive index vs. permittivity, cumulative radii,
     squeezed shapes of `Particle` results, batching, near-field memory, gradients, no
     own Mie code);
   - topics `particles`, `observables`, `autodiff`, `accuracy`, `torchgdm`
     (`python -m pymiediff.guide topics`);
   - `python -m pymiediff.guide api <name>`: module index or full docstring from the
     installed code (`pmd.` is short for `pymiediff.`, unknown names get suggestions);
   - `--skill` / `--install-skill DIR`: the agent skill `SKILL.md` (front matter with
     the trigger description, steps, traps, verification);
   - the module is callable: `pmd.guide("autodiff")`.
 - `python -m pymiediff`: version, torch and Python version, install path, CPU threads,
   CUDA devices with free memory, torchgdm availability, where to start.
 - `pymiediff._agent_hint`: at import, one line on stderr pointing to the guide, only if
   an environment variable of a coding agent is set (`CLAUDECODE`, `CODEX_SANDBOX`,
   `CURSOR_AGENT`, `GEMINI_CLI`, `PI_CODING_AGENT`, `AI_AGENT`), once per process tree
   (marker variable `PYMIEDIFF_GUIDE_HINT_SHOWN`), not for `python -m pymiediff[.guide]`,
   never with `PYMIEDIFF_QUIET=1`.
 - documentation: new pages `agents` (setup sentence, guide, hint, skill, AGENTS.md
   snippet) and `agent_guide` (the guide pages included from the package), a tip on the
   start page. The build writes `agent-setup.md` (step-by-step install for an agent:
   virtual environment, CPU torch without NVIDIA GPU, `pymiediff>=<version>` with a git
   fallback while the docs are ahead of PyPI, smoke test with expected output, skill,
   report) and `llms.txt` (guide overview with links) to the site root
   (`doc/source/_agent_setup.py`, `_agent_setup_template.md`, hooks in `conf.py`).
   README: section "Use with AI coding agents".
 - packaging: the guide pages are package data (`pyproject.toml`, `MANIFEST.in`).
 - new `tests/test_guide.py`: every topic is listed in the overview, size budgets
   (overview and topics <= 10 000 characters, skill <= 5 000), every `pmd.` name in the
   pages resolves, gallery names exist, every code block runs (in order, warnings as
   errors; torchgdm blocks skip without torchgdm, slow blocks run with
   `PYMIEDIFF_SLOW_TESTS=1`), command line, skill installation, entry points, and the
   hint logic. Checked end to end: wheel installed in a clean Python 3.10 environment
   (torch 2.14.1 CPU), setup page steps and smoke test output.
 - Tested with a small local model (Qwen4-35B-A3B, agent pi, isolated configuration
   without other skills): it followed `agent-setup.md` (new venv, install, smoke test
   matched, skill installed), then solved three tasks in fresh sessions correctly (core-shell
   spectrum with ED / MD peaks, gradient optimization of a core radius with multi-start,
   near-field map at the MD resonance; all within 1 nm / 0.3 % of reference values). The
   errors it hit on the way (e.g. `backend=` passed to `Particle`, one-wavelength
   `get_epsilon` returning a 0-dim tensor) are now addressed in the guide.
 - `MatConstant` docstring: it takes the permittivity (it said "constant material index").
 - API docs: `helper.tg` entry fixed (it pointed to a non-existent `pymiediff.tg`).

### Changed - performance (`pena` / `torch` backends)

 - The recurrences are Python loops over the orders with a few small tensor operations each,
   so on GPU their cost is the number of kernel launches, not the arithmetic (3 layers,
   64 wavelengths x 200 particles: ~3800 kernel launches and 47 host syncs for 9 ms of GPU
   work in a 139 ms call). They are now batched over layers and regions:
   - `_miecoef_pena`: D1 of all arguments `m_l x_l`, `m_l x_{l-1}` and `x_L` in one
     recurrence, D3 (zeta ratios) of all layer arguments in one, Q_n of all interfaces in
     one, instead of 2L+1, 2L-1 and L-1 separate loops. `x_L` keeps its own zeta-ratio call:
     it is real for a lossless host and then takes the upward recurrence, which needs no D1
     (batching it with lossy layers made homogeneous spheres slower on CPU).
   - `nearfields`: the interface radial functions (D1, D3, psi, zeta at `m_l x_l` and
     `m_{l+1} x_l`) of all interfaces in one call (was 2 per interface), and the field
     radial functions of all regions in one call per kind (regular part in the layers,
     outgoing part in the shells and outside; was one call per region and kind).
   - The denominator guards inside the recurrence loops, `where(|x| < 1e-30, x + 1e-30, x)`,
     are now `where(x == 0, 1e-30, x)`: 2 instead of 4 kernels, same protection against
     exact zeros (the review profile attributed ~25 % of `_miecoef_pena` CPU time to `abs`).
     Outside the loops the guards are unchanged.
   - `pena_Q_n` created a device tensor from the loop index in each iteration (a
     host-to-device copy and sync per order on GPU); it uses the Python int now.
 - Cross sections, 64 wavelengths x 200 particles (CPU / RTX 4090, ms): L = 1: 74 -> 48 /
   49 -> 39; L = 2: 152 -> 93 / 111 -> 51; L = 3: 240 -> 112 / 169 -> 43; L = 5: 384 -> 119 /
   303 -> 44. Near fields, 20 wavelengths x 4 particles x 1600 positions, forward + backward:
   L = 1: 827 -> 612 / 200 -> 126; L = 3: 1798 -> 1302 / 659 -> 178. GPM extraction
   (10 wavelengths, 36 dipoles, without the torchgdm fit), fields + backward: CPU 22 s -> 13 s,
   CUDA 4.7 s -> 3.5 s.
 - Results: coefficients and fields bit-identical to v0.14, gradients equal to ~1e-16 (the
   shared recurrence start order changes the last bits). The recurrence start order is the
   maximum over the whole batch, as before for particles and wavelengths.
 - Not adopted: `torch.compile` of the recurrences (complex dtypes are poorly supported by
   the compiler, and it recompiles for each `n_max`). The remaining host syncs come from the
   data-dependent recurrence depth and the real / absorbing branch choice.

### Infrastructure

 - new tests: a batch of very different particles (strongly absorbing, tiny, large) gives the
   same coefficients, near fields and gradients as each particle alone (`pena` and `torch`);
   4-layer particle with strongly absorbing, lossless and weakly lossy layers vs scattnlay
   (coefficients and near fields in all layers, skipped without scattnlay).
 - `test_gpm_batched_fields_match_per_illumination_eval` skips without torchgdm (it failed
   in the CI core job with a `NameError`).

## [v0.14] - 2026-12-09

### Fixed - Mie solver (`pena` / `torch` backends)

 - `pena` gave wrong Mie coefficients when an explicit `n_max` was smaller than |m x| (e.g. a
   400 nm sphere with n = 4 and `n_max=3`: a_n off by 0.69). This also affected the torchgdm
   dipole bridge, whose default is `n_max=2`. The D1 downward recurrence started at
   `n_max + 15`; it now starts beyond the turning point, at
   `max(n_max, |z| + 8 |z|^(1/3)) + 15`, which is accurate to ~1e-14 up to |z| ~ 1000.
 - `pena` near fields far from the particle (k r > n_max + 15) were wrong, by up to 85 % at
   k r = 63 (same cause). The outer region now uses the stable upward recurrence for zeta_n,
   which needs no deep D1 recurrence.
 - `pena` coefficients at x = k pi (e.g. r = lambda/2 in air) were off by up to 0.65:
   psi_1 = psi_0 (1/z - D1_0) is 0 * inf at zeros of psi_0. psi_n now uses the three-term
   upward recurrence below the turning point and the ratio form above it; D3 uses the upward
   zeta recurrence for weakly absorbing arguments (|Im z| <= 1) and Peña's recurrence
   otherwise. zeta_0 is now -i exp(iz) (sin z - i cos z cancelled to 0 for large Im z).
 - a batch of very small and large particles gave NaN (values and gradients) for the small
   ones: the batch shares one `n_max`, and for n >> x zeta_n ~ (2n-1)!!/x^(n+1) overflows,
   so a_n = (T psi_n - psi_{n-1}) / (T zeta_n - zeta_{n-1}) became inf/inf. Reproduced for
   r = [0.5, 600] nm in single precision and r = [0.001, 3000] nm in double precision
   (homogeneous and core-shell). Changes:
   - new `special.pena_zeta_ratio_n`: rho_n = zeta_{n-1}/zeta_n by the ratio form of the
     upward recurrence, 1/rho_n = (2n-1)/z - rho_{n-1}, rho_0 = i (bounded, ~z/(2n-1) for
     n >> |z|). Strongly absorbing arguments keep Peña's D3 recurrence (rho_n = D3_n + n/z).
     `pena_D3_n` is now rho_n - n/z, so D3 no longer overflows for small |z| either (inner
     layers of tiny multilayer particles).
   - the final coefficients are divided by zeta_n:
     a_n = (T^a_n R_n - R_{n-1} rho_n) / (T^a_n - rho_n) with R_n = psi_n / zeta_n
     (`special._pena_psi_zeta_ratio`), same for b_n. R_n is set to 0 where |zeta_n| exceeds
     `finfo.max**0.4` (|R_n| <~ |z| / |zeta_n|^2, far below all contributing orders), and
     zeta_n is frozen from there on, so all intermediate values and gradients stay finite.
     Unlike the textbook ratio form with D1(x_L), this form keeps the x = k pi fix.
   - accuracy: a tiny particle in a batch now equals the same particle alone (double: 1e-9
     relative or better on q_ext; batched r = 0.001 nm next to 3000 nm with n_max = 189: a_1..a_3
     match a 50-digit mpmath reference to 1.4e-15). Coefficients of normal particles change by
     round-off only (<= 1e-15 relative for a_n). `torch.autograd.gradcheck` passes for a
     batched tiny/large core-shell pair. Speed unchanged.
   - known limit (unchanged): for x << 1, b_n has a relative error ~1e-6 (double) from
     cancellation; b_n ~ x^5 a_n there, so cross sections are not affected. Single-precision
     core-shell particles with x ~ 1e-3 have ~1e-3 relative error in q_ext (also before).
 - near fields gave NaN at the particle centre, and NaN gradients. Each region now evaluates
   only the radial functions it needs (no zeta_n in the core), at positions inside it, and the
   regions are combined with `torch.where`.
 - near fields carried a ~1e-7 relative phase error: `1j**n` on an integer tensor is evaluated
   in complex64. New `helper.i_pow` gives exact powers of i. `vsh_pena` also no longer adds
   1e-8 to every radial argument, only at the origin.
 - `backend="torch"` was inaccurate for large particles (x = 20, m = 4: q_ext 15 % off) and
   gave NaN at z = pi. Its external coefficients and near fields now use the pure-torch
   log-derivative solver (as `pena`). The torch Bessel functions (still used for
   `return_internal=True`) no longer cap the recurrence depth, and normalise on the larger of
   j_0, j_1. `sph_jn_torch_via_rec(n_add=<int>)` no longer crashes, and `sph_jn_torch` no
   longer crashes for |z| < 1e-8 with batched inputs.

### Fixed - `scipy` backend near fields

 - `nearfields(..., backend="scipy")` always raised a shape mismatch (also on v0.13): the
   core / shell refractive indices and radii, and the environment index of the scattered and
   incident H-field, were not broadcast to the (order, particle, wavelength, position, vector)
   layout. The legacy branch also uses the 15 extra near-field orders now
   (`multishell.NEARFIELD_EXTRA_ORDERS`). It agrees with `pena` to ~6e-9 relative (E and H,
   inside the core, the shell and outside, with a dispersive environment).

### Fixed - devices (GPU)

 - the functional API (`mie_coefficients`, `cross_sections`, `angular_scattering`,
   `nearfields`) failed on CUDA inputs with the default `eps_env=1.0`, which became a CPU
   tensor. All inputs now follow the device of the first tensor input (`k0` first, new
   `multishell._common_device`). The `Particle` API was not affected.
 - `backend="scipy"` on CUDA tensors: the scipy autograd functions now copy to the host
   (`.detach().cpu().numpy()`) and return to the input's device.
 - `helper.detach_tensor` and `helper.funct_grad_checker` failed for CUDA tensors (missing
   `.cpu()`).
 - CUDA results equal CPU results to ~1e-15 for all three backends (cross sections,
   gradients, angular scattering, near fields).

### Fixed / changed - materials

 - tabulated and Sellmeier permittivities were stored and evaluated in single precision
   (`DTYPE_FLOAT = float32`, `DTYPE_COMPLEX = complex64`) and then fed into the double-precision
   solver (relative error ~1e-7 in eps; also a python-float wavelength was cast to float32).
   Materials now use float64 / complex128 throughout; `MatConstant` with several wavelengths
   returned complex64 by type promotion and now returns complex128.
 - `MatDatabase` memoised eps per wavelength in a dict of tensors. With a wavelength that
   requires grad, the cached tensor kept the graph of the first call, so a second backward
   raised an error or gave wrong gradients. The cache is removed.
 - `MatDatabase.get_epsilon` evaluates all wavelengths in one vectorized call (interpolation
   or Sellmeier formula) instead of a python loop: 2000 wavelengths in ~0.3 ms instead of
   ~235 ms (cold cache). `init_lookup_wavelengths` is deprecated and has no effect
   (`DeprecationWarning`).
 - a wavelength outside the tabulated range (constant extrapolation of the closest data
   point) or outside a Sellmeier model's validity range now gives one `UserWarning` per
   material instance. `wl_range` is a list of python floats for both model types.
 - `list_available_materials(verbose=True)` raised `TypeError` (`pathlib.Path` of a list); it
   now prints `name: file` for each entry.
 - `plot_epsilon` / `plot_refractive_index` imported the non-existent
   `pymiediff.helper.plotting` (`ModuleNotFoundError`). The axes helper now lives in
   `materials.mat`, and both functions draw into the current axes (new figure and
   `plt.show()` only if no figure is open).
 - `MatDatabase("")` printed the material list and returned a half-initialised object
   (`del self` has no effect in `__init__`); it now raises `ValueError` with the list.
 - refractiveindex.info formulas other than 1 (Sellmeier) were accepted and only failed at
   the first evaluation; they now raise `ValueError` in `__init__`. A formula entry without
   `range` / `wavelength_range` raised `KeyError`; its validity range is now `[0, inf)`.
 - `Particle` did not recognise numpy scalars other than `float32` / `float64`
   (`np.complex128`, `np.float16`, ...) or 0-d numpy arrays as constant materials and failed
   with `AttributeError: set_device`. Detection now uses
   `isinstance(mat, (numbers.Number, torch.Tensor, np.generic, np.ndarray))`.

### Fixed - API robustness

 - `special.bessel2ndDer` (used in the backward pass of the `scipy` backend's `sph_jn_der` /
   `sph_yn_der`) wrote `1e-10` into `z == 0` entries of the caller's input tensor (the numpy
   view shares memory). It now works on a copy. The `np.nan_to_num` that hid NaN results is
   removed.
 - `special.pi_tau` used `.view`, which fails for non-contiguous input (e.g. a transposed
   angle grid); it now uses `.reshape`.
 - `multishell.angular_scattering`: `theta` can be a python list / numpy array (converted in
   the solver precision; tensors keep their dtype), and `pol_degree` is 0 instead of NaN
   where `i_per + i_par = 0` (e.g. a particle index-matched to the environment). The NaN
   guard is gradient-safe.
 - ambiguous permittivity shapes now give a `UserWarning` instead of silently picking one
   interpretation (behaviour unchanged): 2D `eps_layers` when `N_part == L == len(k0) > 1`
   (read as `(N_part, L)`), and 1D legacy `eps_c` when `N_part == len(k0) > 1` (read as one
   constant permittivity per particle). Pass 3D / 2D arrays to avoid the warning.

### Changed - API

 - `helper.get_truncution_criteroin_wiscombe` / `_pena2009` are renamed to
   `get_truncation_criterion_wiscombe` / `get_truncation_criterion_pena2009`. The misspelled
   names remain as deprecated aliases (`DeprecationWarning`).
 - removed unused, broken work-in-progress functions from `special`: `D1n_torch`,
   `D3n_torch`, `Ql_torch` (wrong Q_0, hard-coded orders), `psi_torch_logdir`,
   `xi_torch_logdir` (no return value) and `_expand_n_z_l`. They are superseded by the
   `pena_*` functions.
 - documented: the `scipy` backend supports first derivatives only (`once_differentiable`,
   no Hessians / double backward).

### Fixed - torchgdm bridge

 - `extract_GPM_sphere_miediff` failed on CUDA with a device mismatch in torchgdm's
   `discretizer_cubic`: the dummy geometry (metadata only) was built from the CUDA radius
   tensor. It is built from plain floats now. Extraction with a CUDA particle works end to
   end, including gradients.
 - torchgdm 0.64 moved the GPM tools to `torchgdm.gpm`; the bridge looks there first.
 - torchgdm 0.64 GPM fits are passive and reciprocal by default, which detaches the GPM from
   the autograd graph. `extract_GPM_sphere_miediff` / `StructAutodiffMieGPM3D` now request the
   unconstrained, differentiable fit unless `passivity` / `reciprocal` are passed (extinction
   error vs. Mie 0.22 %, passive fit 1.53 %).
 - `StructAutodiffMieGPM3D.copy(positions)` raised `TypeError: missing ... 'r_gpm'` on torchgdm
   0.63 and 0.64 (example `ex_07_multi_scattering.py` failed): torchgdm builds batched GPM
   copies with `type(self)(positions, gpm_dicts, ...)`, the `StructGPM3D` signature. The
   constructor now passes such calls on to `StructGPM3D` (first argument not a
   `pymiediff.Particle`); `wavelengths` and `r_gpm` are keyword arguments with a `TypeError` if
   missing. Two copies give the same extinction as two separately built structures.
 - `patch_torchgdm_autodiff()` patches nothing on torchgdm >= 0.62 and reports
   `native_autodiff=True`. torchgdm 0.62 rewrote its linear systems (`_get_full_Gdotalpha`
   takes `G_name`), so the `_get_full_Gdotalpha` patch could not apply there, while the old
   `solve` / `_zero_fill_nonpolarizable_fields` replacements were still installed on
   `LinearSystemFullMemEff`, i.e. old internals on top of new ones. Their gradients are correct
   without patches: coupled two-particle simulations (dipole and GPM structures, default /
   `LinearSystemFullInverse` / `LinearSystemFullMemEff` solvers) match finite differences on
   torchgdm 0.63 and 0.64 (1.4e-4 dipoles; 1.1e-2 GPM, the same on both versions, set by the
   float32 GPM fit). torchgdm <= 0.61 is still patched. Found by testing against the PyPI
   torchgdm release as the new CI does (`test_patch_torchgdm_autodiff_actually_applies`
   failed on 0.63). Test suite passes with torchgdm 0.61, 0.63 and 0.64.

### Changed - performance

 - the `pena` truncation no longer adds the +15 recurrence margin to the series order:
   `n_max = max(N_stop, |m_l x_l|, |m_l x_{l-1}|)`, converged to machine precision (e.g.
   n_max 25 -> 10, about 1.8x faster cross sections). The returned `n_max` is smaller
   accordingly. Near fields with automatic `n_max` add 15 orders
   (`multishell.NEARFIELD_EXTRA_ORDERS`), because fields close to interfaces converge more
   slowly.
 - `backend="torch"` runs the `pena` code for external coefficients, so it is about 2x slower
   than before for small particles (and correct for large ones).
 - **near fields** (`pena` / `torch` backends): new field assembly. The angular functions are
   computed once per position, the radial functions once per region and kind (directly with
   the Peña recurrences, no `vsh_pena` calls), and the sum over orders is contracted per
   spherical component right away. The explicit `(n_max, Np, Nk, Npos, 3)` VSH tensors are no
   longer formed. Same fields (1e-15 relative) and gradients. 50 wavelengths x 1600 positions,
   3 layers: forward 2.85 s -> 0.87 s, backward 1.76 s -> 0.37 s; memory without autograd
   2.0 GB -> 0.38 GB.
 - new `nearfields(..., chunk_size=None)`: evaluates the positions in blocks (Mie
   coefficients once). With autograd each block is recomputed in the backward pass
   (activation checkpointing), so the stored graph is bounded too: same example with
   gradients, peak memory 3.9 GB -> 1.3 GB (`chunk_size=200`). The `scipy` backend splits
   the positions as well (coefficients per block).
 - **GPM extraction** (`extract_GPM_sphere_miediff`, `StructAutodiffMieGPM3D`): the probe sets
   of all 72 illuminations are stacked into one position axis (rotating the probes is
   equivalent to rotating the source), so the Mie solver runs once for all wavelengths and
   illuminations instead of 2 x 72 times per wavelength. The incident fields at `r_gpm` are
   evaluated analytically. Work arrays are on the particle's device (they were on the CPU).
   10 wavelengths, 36 GPM dipoles: field evaluation 97 s -> 4.8 s, backward 76 s -> 9 s, peak
   memory 22 GB -> 2.6 GB. New argument `chunk_size` (default: chosen from the number of
   wavelengths and the estimated `n_max`). `_eval_mie` is replaced by `_eval_mie_all_configs`.
 - GPM extraction evaluates the fields in double precision (it used float32 positions and
   wavevectors). With float32, probes that the rotation maps onto the z axis had field errors
   up to ~1e-2 relative; now < 1e-6. The GPM fit inputs are still cast to complex64.

### Infrastructure

 - **Python 3.9 dropped**: `requires-python >= 3.10` (3.9 is end-of-life since October 2025,
   recent torch releases have no 3.9 wheels, and GitHub's `ubuntu-latest` runner (26.04) has no
   3.9 build, so the CI job failed at setup). Classifiers list 3.10 - 3.15.
 - CI actions updated to `actions/checkout@v5` and `actions/setup-python@v6` (Node 24).
 - new GitHub Actions workflow `tests.yml` (push to main, pull requests, weekly, manual):
   core tests on Python 3.10 and 3.15 with CPU torch and no optional dependencies, and a job
   with the optional reference solvers (treams, scattnlay, pymiecs, mpmath) against the
   torchgdm PyPI release and the torchgdm main branch, to catch API moves early.
 - `tests/test_farfield.py` and the treams comparison in `tests/test_nearfield.py` skip when
   `treams` is not installed (they failed at collection / with a TypeError). The core suite
   passes in clean Python 3.10 (torch 2.14.1 CPU, numpy 2.2, scipy 1.15) and Python 3.15
   (torch 2.15 CPU, numpy 2.5, scipy 1.18) environments without optional dependencies:
   96 passed, 22 skipped.
 - new `tests/test_review_regressions.py`: regression tests for all fixes above (CUDA tests
   are skipped without a GPU), and for the materials / API fixes.
 - two changelogs: `changelog.md` (short) and `changelog_technical.md` (this file), both in
   the documentation.

## [v0.13]

 - fix: GPM structures (`StructAutodiffMieGPM3D`, `extract_GPM_sphere_miediff`) failed with
   `ModuleNotFoundError` against torchgdm 0.58. A GPM is the global polarizability matrix: a
   few coupled dipoles that reproduce how a particle scatters. torchgdm moved its GPM tools
   from `torchgdm.struct.eff_model_tools` to `torchgdm.struct.gpm_tools`, and the bridge still
   asked for the old path. The bridge now looks in both places, so torchgdm 0.57 and 0.58 both
   work.
 - fix: `patch_torchgdm_autodiff()` silently did nothing against torchgdm 0.58. It patched
   `LinearSystemBase._get_full_Gdotalpha`, but that method now lives on
   `LinearSystemFullInverse`, so the subclass definition won and the in-place-operation fix
   never applied. The patch now finds the classes that define the method, skips any whose
   signature it cannot replace, and warns when it applies nothing.
