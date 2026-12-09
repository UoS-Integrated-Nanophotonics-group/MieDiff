# -*- coding: utf-8 -*-
"""One line on stderr at import, for coding agents: the offline guide exists.

An agent that writes a script without being told about
``python -m pymiediff.guide`` never finds it. The line shows only when an
environment variable of a known coding agent is set, once per process tree
(child processes inherit the marker variable), and never when
``PYMIEDIFF_QUIET`` is set or the guide itself runs.
"""
import os
import sys

__all__ = [
    "AGENT_ENV_VARS",
    "maybe_show",
]

#: environment variables set by coding agents in the shells they run
AGENT_ENV_VARS = (
    "AI_AGENT",  # pi and others
    "CLAUDECODE",  # Claude Code
    "CODEX_SANDBOX",  # Codex CLI
    "CODEX_SANDBOX_NETWORK_DISABLED",
    "CURSOR_AGENT",  # Cursor agent
    "GEMINI_CLI",  # Gemini CLI
    "PI_CODING_AGENT",  # pi
)

_SHOWN = "PYMIEDIFF_GUIDE_HINT_SHOWN"
_QUIET = "PYMIEDIFF_QUIET"


def _truthy(value):
    return value is not None and value.strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _runs_guide(argv):
    """True for ``python -m pymiediff[.guide]``: these print the guide pointer"""
    for i, arg in enumerate(argv[:-1]):
        if arg == "-m":
            return argv[i + 1] in ("pymiediff", "pymiediff.guide")
    return False


def maybe_show(version, environ=None, stream=None, argv=None):
    """Print the guide hint if a coding agent runs this process.

    Parameters
    ----------
    version : str
        The pymiediff version to name.
    environ : mapping, optional
        Environment to inspect and mark. Default: ``os.environ``.
    stream : file, optional
        Where to write. Default: ``sys.stderr``.
    argv : list of str, optional
        Command line of the interpreter. Default: ``sys.orig_argv``.

    Returns
    -------
    bool
        Whether the line was written.
    """
    environ = os.environ if environ is None else environ
    if _truthy(environ.get(_QUIET)) or environ.get(_SHOWN):
        return False
    if not any(_truthy(environ.get(k)) for k in AGENT_ENV_VARS):
        return False
    argv = getattr(sys, "orig_argv", []) if argv is None else argv
    environ[_SHOWN] = "1"
    if _runs_guide(argv):
        return False
    stream = sys.stderr if stream is None else stream
    try:
        stream.write(
            f"pymiediff {version} - offline guide for this version: "
            f"python -m pymiediff.guide (silence: {_QUIET}=1)\n"
        )
        stream.flush()
    except (AttributeError, OSError, ValueError):
        return False
    return True
