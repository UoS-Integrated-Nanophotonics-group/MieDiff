(agents)=
# Using pymiediff with AI agents

pymiediff works with AI coding agents (Claude Code, Codex, pi, notebook assistants,
...): the agent installs it, writes the scripts, runs them and checks the results.
You describe the problem in plain language.

pymiediff ships instructions written for agents: an offline guide and a skill file.
They are short and explicit (units, conventions, the usual traps, complete
scripts), so that also small models, running on your own computer, use pymiediff
correctly.

## Setup in one sentence

Paste this sentence into your agent:

```text
Read @AGENT_SETUP_URL@ and follow it to install pymiediff and its agent skill, then help me with Mie scattering calculations.
```

The linked page tells the agent what to do:

1. Create a virtual environment (or use one you name).
2. Install pymiediff there (the version of this documentation or newer).
3. Run a short test calculation and compare it with the expected output.
4. Install the pymiediff skill for your agent.
5. Tell you what it installed, then wait for your request.

The agent tells you these changes and asks before it installs anything. It uses
no `sudo` and changes no system files. The setup takes a few minutes, mostly for
downloading PyTorch.

## What the agent uses

**The offline guide.** It is part of the installed package, so it always matches
the installed version and needs no internet:

```bash
python -m pymiediff                          # version, devices
python -m pymiediff.guide                    # overview: a complete script, units, common traps
python -m pymiediff.guide topics             # list of topics
python -m pymiediff.guide observables        # one topic
python -m pymiediff.guide api pmd.multishell # the API of a module
python -m pymiediff.guide api pmd.Particle.get_nearfields   # one docstring
```

In Python: `pmd.guide()` and `pmd.guide("autodiff")`. The same pages are on the
{doc}`agent_guide` page.

When an agent imports pymiediff, one line on stderr names the version and the
guide, so an agent without the skill finds it too. It shows only when a coding
agent runs Python (Claude Code, Codex, Cursor, Gemini CLI, pi), once per run;
`PYMIEDIFF_QUIET=1` turns it off.

**The skill.** A short file (`SKILL.md`) that tells the agent when to use
pymiediff and to read the guide first. The setup page installs it; to do it by
hand:

```bash
python -m pymiediff.guide --install-skill ~/.claude/skills      # Claude Code
python -m pymiediff.guide --install-skill ~/.pi/agent/skills    # pi
python -m pymiediff.guide --install-skill ~/.codex/skills       # Codex CLI
python -m pymiediff.guide --skill                               # print it
```

For agents without skills, add these lines to the `AGENTS.md` (or similar
instruction file) of your project:

```markdown
## pymiediff
For Mie scattering by spherical (core-shell, multilayer) particles use the Python
package pymiediff. Before writing code, read `python -m pymiediff.guide` and the
topic you need (`python -m pymiediff.guide topics`); look up signatures with
`python -m pymiediff.guide api <name>`. Functions take k0 = 2 pi / wavelength,
lengths in nm; numbers in `Particle` are refractive indices, the functional API
takes permittivities. Save figures to PNG.
```

**For agents that read the web**, the documentation site has an
[llms.txt](llms.txt) with the guide overview and links to all topics.

## Several particles and substrates

Mie theory covers one sphere in a homogeneous medium. For several particles or
particles on a substrate, pymiediff converts a particle into a model for
[torchgdm](https://homepages.laas.fr/pwiecha/torchgdm_doc/), which has its own
offline guide and skill for agents (`python -m torchgdm.guide`).
