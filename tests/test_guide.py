# encoding=utf-8
"""The offline guide (`pymiediff.guide`), the agent hint and `python -m pymiediff`."""
import contextlib
import io
import os
import pathlib
import re
import subprocess
import sys
import warnings

import pytest

import pymiediff as pmd
from pymiediff import _agent_hint, guide

GUIDE_DIR = pathlib.Path(guide.__file__).resolve().parent
REPO = GUIDE_DIR.parents[2]

#: size budgets in characters (about 4 characters per token)
BUDGET_INDEX = 10_000
BUDGET_TOPIC = 10_000
BUDGET_SKILL = 5_000

_BLOCK = re.compile(r"((?:<!-- [a-z ]+ -->\s*\n)*)```python\n(.*?)```", re.S)
_NAME = re.compile(r"`(pmd\.[A-Za-z_][\w.]*)")
_EXAMPLE = re.compile(r"\b(ex_\d\d_\w+?)(?:\.py)?\b")
SLOW = os.environ.get("PYMIEDIFF_SLOW_TESTS", "").lower() in ("1", "true", "yes")


def _texts():
    texts = {name: p.read_text(encoding="utf-8") for name, p in guide._pages().items()}
    texts["SKILL"] = (GUIDE_DIR / "SKILL.md").read_text(encoding="utf-8")
    return texts


def test_index_lists_every_topic():
    pages = guide._pages()
    assert list(pages)[0] == "index"
    listed = set(re.findall(r"^\| `(\w+)` \|", pages["index"].read_text(encoding="utf-8"), re.M))
    assert listed == set(pages) - {"index"}


def test_budgets():
    for name, text in _texts().items():
        limit = {"index": BUDGET_INDEX, "SKILL": BUDGET_SKILL}.get(name, BUDGET_TOPIC)
        assert len(text) <= limit, (name, len(text))


def test_skill_front_matter():
    text = _texts()["SKILL"]
    assert text.startswith("---\nname: pymiediff\ndescription: ")


def test_names_resolve():
    for page, text in _texts().items():
        for name in set(_NAME.findall(text)):
            guide._resolve(name.rstrip("."))  # raises with a suggestion


def test_gallery_names_exist():
    examples = REPO / "examples"
    if not examples.is_dir():
        pytest.skip("no examples directory (installed package)")
    present = {p.stem for p in examples.glob("ex_*.py")}
    for page, text in _texts().items():
        for ex in set(_EXAMPLE.findall(text)):
            assert ex in present, (page, ex)


@pytest.mark.parametrize("page", list(guide._pages()))
def test_code_blocks_run(page, tmp_path, monkeypatch):
    """The python blocks of a page run in order, in one namespace, without warnings."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    text = guide._pages()[page].read_text(encoding="utf-8")
    ns = {"__name__": "__guide__"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # notices of other packages (torchgdm behaviour changes, deprecations of
        # their dependencies) are not the guide's concern
        warnings.filterwarnings("ignore", module="torchgdm")
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        try:  # torchgdm's notices for users of its earlier releases
            from torchgdm._internal.deprecation import BehaviourChangeWarning

            warnings.simplefilter("ignore", BehaviourChangeWarning)
        except ImportError:
            pass
        for i, (marks, code) in enumerate(_BLOCK.findall(text)):
            if "requires torchgdm" in marks:
                pytest.importorskip("torchgdm")
            if "slow" in marks and not SLOW:
                break
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, "<guide {} block {}>".format(page, i), "exec"), ns)
    import matplotlib.pyplot as plt

    plt.close("all")


# --- command line


def _main(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = guide._main(list(args))
    return code, out.getvalue(), err.getvalue()


def test_pages_carry_the_version():
    code, out, _ = _main()
    assert code == 0
    assert out.startswith("pymiediff {} ".format(pmd.__version__))
    assert "observables" in _main("topics")[1]
    assert "chunk_size" in _main("observables")[1]


def test_unknown_topic_suggests():
    code, _, err = _main("observable")
    assert code == 1
    assert "did you mean 'observables'" in err


def test_api_module_and_object():
    code, out, _ = _main("api", "pmd.multishell")
    assert code == 0
    assert "nearfields [function]" in out
    assert "numpy" not in out.split("\n", 2)[2]  # imported modules are not listed
    code, out, _ = _main("api", "pmd.Particle.get_nearfields")
    assert code == 0 and "r_probe" in out
    code, _, err = _main("api", "pmd.multishell.nearfeilds")
    assert code == 1 and "nearfields" in err


def test_skill_print_and_install(tmp_path):
    code, out, _ = _main("--skill")
    assert code == 0 and "name: pymiediff" in out
    code, out, _ = _main("--install-skill", str(tmp_path))
    assert code == 0
    target = tmp_path / "pymiediff" / "SKILL.md"
    assert target.read_text(encoding="utf-8") == (GUIDE_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert _main("--install-skill")[0] == 2


def test_module_is_callable():
    text = pmd.guide("accuracy", print_=False)
    assert text.startswith("pymiediff ")
    assert pmd.guide.show("accuracy", print_=False) == text


def test_python_m_entry_points():
    env = dict(os.environ, PYMIEDIFF_QUIET="1", TORCHGDM_QUIET="1")
    res = subprocess.run(
        [sys.executable, "-m", "pymiediff"], capture_output=True, text=True, env=env, timeout=300
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.startswith("pymiediff {}".format(pmd.__version__))
    assert "python -m pymiediff.guide" in res.stdout
    res = subprocess.run(
        [sys.executable, "-m", "pymiediff.guide", "topics"],
        capture_output=True, text=True, env=env, timeout=300,
    )
    assert res.returncode == 0, res.stderr
    assert "autodiff" in res.stdout


# --- the agent hint


def test_hint_only_for_agents_and_once():
    stream = io.StringIO()
    env = {}
    assert not _agent_hint.maybe_show("9.9", environ=env, stream=stream, argv=["python", "x.py"])
    env = {"CLAUDECODE": "1"}
    assert _agent_hint.maybe_show("9.9", environ=env, stream=stream, argv=["python", "x.py"])
    assert stream.getvalue() == (
        "pymiediff 9.9 - offline guide for this version: python -m pymiediff.guide "
        "(silence: PYMIEDIFF_QUIET=1)\n"
    )
    # once per process tree: the marker is inherited by child processes
    assert env["PYMIEDIFF_GUIDE_HINT_SHOWN"] == "1"
    assert not _agent_hint.maybe_show("9.9", environ=env, stream=stream, argv=["python", "x.py"])


def test_hint_quiet_and_guide_runs():
    stream = io.StringIO()
    env = {"CLAUDECODE": "1", "PYMIEDIFF_QUIET": "1"}
    assert not _agent_hint.maybe_show("9.9", environ=env, stream=stream, argv=["python", "x.py"])
    env = {"PI_CODING_AGENT": "true", "PYMIEDIFF_QUIET": "0"}
    assert not _agent_hint.maybe_show(
        "9.9", environ=env, stream=stream, argv=["python", "-m", "pymiediff.guide"]
    )
    assert env["PYMIEDIFF_GUIDE_HINT_SHOWN"] == "1"
    env = {"GEMINI_CLI": "no"}
    assert not _agent_hint.maybe_show("9.9", environ=env, stream=stream, argv=[])
    assert stream.getvalue() == ""


def test_hint_at_import_in_agent_shell():
    env = {k: v for k, v in os.environ.items() if k not in _agent_hint.AGENT_ENV_VARS}
    env.pop("PYMIEDIFF_GUIDE_HINT_SHOWN", None)
    env.pop("PYMIEDIFF_QUIET", None)
    env["TORCHGDM_QUIET"] = "1"
    code = "import pymiediff"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=env, timeout=300)
    assert "pymiediff.guide" not in res.stderr
    env["CODEX_SANDBOX"] = "seatbelt"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=env, timeout=300)
    assert "python -m pymiediff.guide" in res.stderr
    assert res.stdout == ""
