# -*- coding: utf-8 -*-
"""The agent setup page ``agent-setup.md`` at the root of the docs site.

A plain Markdown file an AI coding agent fetches and follows: it installs
pymiediff, verifies it and installs the agent skill. The docs are built from the
main branch, which can be ahead of the PyPI release: the page installs at least
the documented version, and falls back to the main branch if that version is not
on PyPI yet. ``PYMIEDIFF_AGENT_SETUP_INSTALL`` replaces the install argument
(e.g. a local wheel, to test the page end to end).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "_agent_setup_template.md")
DOCS_URL = "https://uos-integrated-nanophotonics-group.github.io/MieDiff/"
GIT_URL = "https://github.com/UoS-Integrated-Nanophotonics-group/MieDiff.git"
SETUP_URL = DOCS_URL + "agent-setup.md"

#: output of the smoke script of step 3, without its timing
SMOKE_OUTPUT = (
    "pymiediff {version} | Q_sca(600 nm): 0.9174 | dQ_sca/dr_core: 0.0690 1/nm | 0.1 s"
)


def install_argument(version):
    """What `pip install` gets: at least the documented version."""
    override = os.environ.get("PYMIEDIFF_AGENT_SETUP_INSTALL")
    if override:
        return override
    return '"pymiediff>={}"'.format(version)


def render(version):
    """The Markdown text of the setup page for a version."""
    with open(TEMPLATE, encoding="utf-8") as f:
        text = f.read()
    for key, value in (
        ("@VERSION@", version),
        ("@DOCS_URL@", DOCS_URL),
        ("@INSTALL@", install_argument(version)),
        ("@GIT_INSTALL@", '"pymiediff @ git+{}@main"'.format(GIT_URL)),
        ("@SMOKE_OUTPUT@", SMOKE_OUTPUT.format(version=version)),
    ):
        text = text.replace(key, value)
    return text
