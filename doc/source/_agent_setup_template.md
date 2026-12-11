# Set up pymiediff @VERSION@ for an AI coding agent

You are an AI coding agent. Follow these steps literally to install pymiediff (a
differentiable PyTorch library for Mie scattering by spherical, core-shell and
multilayer particles and infinite cylinders) and its agent skill, then help your user with calculations.
Documentation: @DOCS_URL@

## What this setup changes

1. A Python virtual environment: an existing one the user names, or a new one
   (`~/.venvs/pymiediff` by default).
2. Packages in that environment only: pymiediff @VERSION@ or newer and its
   dependencies (PyTorch, numpy, scipy, matplotlib, pyyaml; a download of 0.3 - 3 GB,
   mostly PyTorch).
3. One file: the skill `<skill directory>/pymiediff/SKILL.md` of your agent.

Nothing else: no `sudo`, no system packages, no changes to shell profiles. Unless
the user already asked you to install pymiediff, tell them these three changes and
ask for confirmation before step 2.

## 1. Python environment

- `python3 --version` must be 3.10 or newer.
- If the user works in a virtual environment or conda environment already, ask
  whether to install there. Otherwise create one:

  ```bash
  python3 -m venv ~/.venvs/pymiediff
  ```

- From here on, `PY` is the Python of that environment, e.g.
  `~/.venvs/pymiediff/bin/python` (Windows: `~\.venvs\pymiediff\Scripts\python.exe`).
  Use it for every command below and for every script later. Never install into
  the system Python.

## 2. Install

- Without an NVIDIA GPU (`nvidia-smi` fails or is missing) on Linux or Windows,
  install the CPU build of PyTorch first; it is ~10 times smaller than the default
  build with CUDA:

  ```bash
  PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```

  With an NVIDIA GPU, or on macOS, skip this: the default PyTorch build is right.
- Install pymiediff:

  ```bash
  PY -m pip install @INSTALL@
  ```

  If pip finds no matching version (this documentation can be ahead of the release
  on PyPI), install the development version instead:
  `PY -m pip install @GIT_INSTALL@`.
- Optional, only when a task needs it (ask the user first): `torchgdm` for several
  particles, particles on substrates, or particles next to other nano-structures
  (`PY -m pip install torchgdm`).

## 3. Verify

```bash
PY -m pymiediff
```

prints the version, the devices (CPU, CUDA GPUs) and where to start. Then run this
calculation (save it as `pymiediff_smoke.py` in a temporary directory, run
`PY pymiediff_smoke.py`):

```python
import time
import torch
import pymiediff as pmd

t0 = time.time()
r = torch.tensor([60.0, 90.0], requires_grad=True)       # Si core, glass shell, radii in nm
p = pmd.Particle(r_layers=r, mat_layers=[pmd.materials.MatDatabase("Si"), 1.45])
cs = p.get_cross_sections(2 * torch.pi / torch.tensor([600.0]))
cs["q_sca"].backward()
print("pymiediff", pmd.__version__,
      "| Q_sca(600 nm): {:.4f}".format(cs["q_sca"].item()),
      "| dQ_sca/dr_core: {:.4f} 1/nm".format(r.grad[0].item()),
      "| {:.1f} s".format(time.time() - t0))
```

Expected output (the version can be newer, the time varies, a second at most):

```text
@SMOKE_OUTPUT@
```

If the numbers differ or it fails, report the error to the user and stop.

## 4. Install the skill

The skill file tells you, in later sessions, when to use pymiediff and how to
start. Write it to the skill directory of your agent:

| agent | command |
|---|---|
| Claude Code | `PY -m pymiediff.guide --install-skill ~/.claude/skills` |
| pi | `PY -m pymiediff.guide --install-skill ~/.pi/agent/skills` |
| Codex CLI | `PY -m pymiediff.guide --install-skill ~/.codex/skills` |
| another agent with skills | `PY -m pymiediff.guide --install-skill <its skill directory>` |

For one project only, use the project's skill directory instead (Claude Code:
`.claude/skills` in the project). Agents without skills: append this to the
`AGENTS.md` (or `CLAUDE.md`, ...) of the user's project, with `PY` replaced:

```markdown
## pymiediff
For Mie scattering by spherical (core-shell, multilayer) particles or infinite
cylinders (wires, fibers) use the Python package pymiediff (installed in PY). Before writing code, read
`PY -m pymiediff.guide` and the topic you need (`PY -m pymiediff.guide topics`);
look up signatures with `PY -m pymiediff.guide api <name>`. Functions take
k0 = 2 pi / wavelength, lengths in nm; numbers in `Particle` are refractive indices,
the functional API takes permittivities. Save figures to PNG.
```

Skills are loaded when a session starts: the current session does not see the new
skill. Read it now instead: `PY -m pymiediff.guide --skill`.

## 5. Read the guide once

```bash
PY -m pymiediff.guide
```

The overview: mental model, a complete script, units, traps.
`PY -m pymiediff.guide topics` lists the topic pages. The guide ships with the
package and matches the installed version; prefer it to web pages and to the
source code.

## 6. Report to the user

Tell the user, in a few lines:

- the pymiediff version and the Python environment (`PY`),
- the devices (CPU threads, GPUs), from `PY -m pymiediff`,
- where the skill file is (or which `AGENTS.md` you changed),
- an example of what they can ask, e.g. "Plot the scattering spectrum of a 150 nm
  silicon sphere with a 20 nm silica shell in water from 450 to 900 nm, with its
  electric and magnetic dipole contributions."

Then stop and wait for their request: do not run calculations (demos, examples)
beyond the smoke test before the user asks for one. Write scripts as files and run
them with `PY`.
