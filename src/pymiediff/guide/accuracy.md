# Accuracy, backends, precision and speed

## Truncation order `n_max`

By default the Mie series is truncated automatically (Wiscombe / Peña & Pal
criterion, about x + 4 x^(1/3) + 2 for size parameter x = k r_outer, and at least
|m_l x_l| for every layer). The value used is returned as `n_max`. Results are then
converged to machine precision; there is nothing to tune.

- `n_max=1`: dipole approximation (electric and magnetic dipole only), e.g. to
  compare with a dipole model. `n_max=2` adds the quadrupoles.
- A larger explicit `n_max` than needed only costs time.
- One batch shares one `n_max`, the largest one needed. Near fields add 15 orders
  (fields near interfaces converge more slowly), unless `n_max` is given.

## Backends

| `backend=` | layers | use |
|---|---|---|
| `"pena"` (default) | any number | stable log-derivative recurrences (Peña & Pal 2009), accurate for large and strongly absorbing particles; all observables and gradients |
| `"torch"` | 1 or 2 | same external coefficients as `pena`; adds internal coefficients (`return_internal=True`) |
| `"scipy"` | 1 or 2 | reference using scipy's Bessel functions, CPU only; for cross-checks, not for gradients |

Keep the default unless you need internal coefficients. `backend=`, `precision=` and
`n_max=` are arguments of the methods and functions
(`p.get_cross_sections(k0, backend="scipy")`), not of `pmd.Particle`.

## Precision

- `precision="double"` (default): relative accuracy ~1e-12 or better for size
  parameters up to ~1000 (n_max ~ 1000), also for metals and high-index particles.
- `precision="single"`: ~1e-6 relative; on CPU about 4x faster. Inputs and
  materials are converted internally either way.

## Large particles

Cost grows with n_max ~ x: a glass sphere with r = 20 µm at 500 nm (x ≈ 250,
n_max = 377) takes ~0.1 s for one wavelength. Batches of large particles multiply
memory by n_max: split very large batches.

## Verifying a result

- Lossless particles: `q_abs` must be ~0 (|q_abs| < 1e-10 relative to `q_ext`);
  lossy: `q_abs > 0` (positive imaginary part, exp(-i omega t)).
- Integrating `i_unpol / k^2` over the sphere gives `cs_sca` (topic `observables`).
- Homogeneous / core-shell: compare `backend="pena"` with `backend="scipy"`.
- Splitting a layer into two layers of the same material must not change results.
- Do not "verify" with your own Mie implementation.

## Speed and GPU

Typical times (CPU: one desktop process, GPU: RTX 4090; double precision):

| task | CPU | GPU |
|---|---|---|
| cross sections, 1 particle x 50 wavelengths | 4 ms | 9 ms |
| cross sections, 2000 core-shell particles x 100 wavelengths | 0.65 s | 15 ms |
| cross sections, 200 particles x 64 wavelengths, 3 layers | 0.11 s | 0.04 s |
| near fields, 4 particles x 20 wavelengths x 1600 positions, 3 layers, forward + backward | 1.3 s | 0.18 s |

- Vectorize: one call with all particles and wavelengths is orders of magnitude
  faster than a Python loop of calls.
- The GPU pays off from about 10^4 particle x wavelength combinations (or large
  near-field maps); small problems are faster on the CPU. The first CUDA call takes
  about a second (initialization): time the second call.
- GPU: `pmd.Particle(..., device="cuda")`, or CUDA tensors in the functional API
  (`k0`, `r_layers`, `eps_layers`, `r_probe` on the same device). Consumer GPUs are
  slow in double precision for compute-heavy work; try `precision="single"` there.
- Near fields: `chunk_size` bounds memory (topic `observables`).
- Print progress yourself for long loops; pymiediff itself prints nothing (only
  warnings, e.g. materials outside their tabulated range).
