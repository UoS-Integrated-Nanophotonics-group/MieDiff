# Gradients and optimization

Every output is differentiable with PyTorch autograd with respect to the radii, the
permittivities (constant or from `MatDatabase`), the wavelength and the medium.

## A gradient

```python
import torch
import pymiediff as pmd

r = torch.tensor([60.0, 90.0], requires_grad=True)        # radii to differentiate
wl = torch.tensor(650.0, requires_grad=True)              # also the wavelength
p = pmd.Particle(r_layers=r, mat_layers=[pmd.materials.MatDatabase("Si"), 1.45])
q_sca = p.get_cross_sections(2 * torch.pi / wl)["q_sca"]  # scalar: one wavelength
q_sca.backward()
print(r.grad, wl.grad)                                    # dQ/dr (per nm), dQ/dwl
```

- Gradients flow through `Particle`, the materials and all observables. A
  `Particle` can be reused for several forward / backward passes.
- Do not leave torch: `float(x)`, `.item()`, `.numpy()` or Python `if` on tensor
  values cut the gradient. Convert only for printing and saving.
- Complex permittivities: PyTorch returns the conjugate Wirtinger gradient for
  complex leaves. To optimize n or eps, use real tensors for the real and imaginary
  parts and build the complex value inside the loop:
  `eps = eps_re + 1j * eps_im`.
- Several outputs: `torch.autograd.grad(loss, [r, wl])` returns the gradients
  without storing them in `.grad`.

## An optimization loop

Maximize the magnetic dipole scattering of a core-shell particle at 700 nm. The
thicknesses are positive through `softplus`, the radii are their cumulative sum, so
the layer order can never break:

```python
import torch
import pymiediff as pmd

k0 = 2 * torch.pi / torch.tensor([700.0])
eps_layers = torch.tensor([12.0 + 0.0j, 2.1 + 0.0j])          # Si-like core, silica shell
t_raw = torch.tensor([3.5, 2.5], requires_grad=True)          # softplus(t_raw) = thickness / 10 nm
opt = torch.optim.Adam([t_raw], lr=0.05)

for it in range(60):
    opt.zero_grad()
    r_layers = torch.cumsum(10.0 * torch.nn.functional.softplus(t_raw), dim=0)
    cs = pmd.multishell.cross_sections(k0, r_layers=r_layers, eps_layers=eps_layers,
                                       eps_env=1.0)
    q_md = cs["q_sca_multipoles"][1, 0].sum()                 # magnetic dipole
    loss = -q_md                                              # maximize: minus sign
    loss.backward()
    opt.step()

print("radii (nm):", r_layers.detach().tolist(), "Q_MD:", q_md.item())
```

- Scale parameters to order 1 (here thickness / 10 nm) so that one learning rate
  fits all of them. Adam with lr 0.01 - 0.1 on such parameters is a good start.
- Bounds: `lo + (hi - lo) * torch.sigmoid(x)`. Positive values: `softplus`.
- Spectral objectives: compute the whole spectrum in one call (k0 with many values)
  and reduce it (mean, max, a target curve); do not loop over wavelengths.
- Mie resonances make objectives multimodal: start from many points at once
  (below) and keep the best.

## Many starting points in one batch

Particles in a batch are independent, so the sum of their losses gives every
particle its own gradient. 256 random starts cost about as much as one:

```python
import torch
import pymiediff as pmd

torch.manual_seed(0)
k0 = 2 * torch.pi / torch.tensor([700.0])
eps_layers = torch.tensor([12.0 + 0.0j, 2.1 + 0.0j])
t_raw = torch.randn(256, 2, requires_grad=True)               # 256 starts, 2 layers
opt = torch.optim.Adam([t_raw], lr=0.05)
for it in range(60):
    opt.zero_grad()
    r_layers = torch.cumsum(10.0 * torch.nn.functional.softplus(t_raw) + 5.0, dim=1)
    q = pmd.multishell.cross_sections(k0, r_layers=r_layers, eps_layers=eps_layers,
                                      eps_env=1.0)["q_sca_multipoles"][1, 0, :, 0]
    (-q.sum()).backward()                                     # (256,) independent losses
    opt.step()
best = int(q.argmax())
print(r_layers[best].detach().tolist(), q[best].item())
```

## Checking gradients

Compare with central finite differences in double precision:

```python
import torch
import pymiediff as pmd

def q_sca(r):
    k0 = 2 * torch.pi / torch.tensor([600.0], dtype=torch.float64)
    return pmd.multishell.cross_sections(k0, r_layers=r, eps_layers=[12.0, 2.1],
                                         eps_env=1.0)["q_sca"].sum()

r = torch.tensor([50.0, 75.0], dtype=torch.float64, requires_grad=True)
(g,) = torch.autograd.grad(q_sca(r), r)
h = 1e-4
g_fd = [(q_sca(r.detach() + h * e) - q_sca(r.detach() - h * e)) / (2 * h)
        for e in torch.eye(2, dtype=torch.float64)]
print(g.tolist(), [v.item() for v in g_fd])                   # agree to ~1e-8
```

`torch.autograd.gradcheck` works too, with float64 inputs.

## Cost and memory

- The backward pass costs about 1 - 2 forward passes. Memory with gradients is
  several times the forward memory: for near-field maps use `chunk_size` (topic
  `observables`).
- Optimizations on GPU pay off only for large batches (topic `accuracy`).
- Through torchgdm GPM models, gradients are expensive (an SVD in the backward pass):
  prefer the dipole model for small particles (topic `torchgdm`).
