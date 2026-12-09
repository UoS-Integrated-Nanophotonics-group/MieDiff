# -*- coding: utf-8 -*-
"""
offline user guide, written for coding agents and humans in a hurry

The guide ships with the package, so it always matches the installed version.
It has three levels:

- level 0, the overview (``python -m pymiediff.guide``, or ``pmd.guide()``):
  what pymiediff does, the mental model, a complete script, units and traps;
- level 1, one page per topic (``python -m pymiediff.guide observables``, or
  ``pmd.guide("observables")``; ``topics`` lists them);
- level 2, the API reference built from the docstrings of the installed code
  (``python -m pymiediff.guide api pmd.multishell`` lists a module,
  ``python -m pymiediff.guide api pmd.Particle.get_nearfields`` prints one
  docstring).

``python -m pymiediff.guide --skill`` prints the agent skill file
(``SKILL.md``), ``--install-skill DIR`` writes it to
``DIR/pymiediff/SKILL.md``.

The module itself is callable: ``pmd.guide(topic)`` is
``pmd.guide.show(topic)``.

.. currentmodule:: pymiediff.guide

.. autosummary::

   show
   topics
   api
   install_skill
"""
import difflib
import importlib
import inspect
import os
import pathlib
import sys
import types

__all__ = [
    "api",
    "install_skill",
    "show",
    "topics",
]

_HERE = pathlib.Path(__file__).resolve().parent
_INDEX = "index"
_SKILL = "SKILL.md"
_CMD = "python -m pymiediff.guide"


def _version():
    import pymiediff

    return getattr(pymiediff, "__version__", "?")


def _pages():
    """topic name -> path of every guide page (the overview first)"""
    pages = {p.stem: p for p in sorted(_HERE.glob("*.md")) if p.name != _SKILL}
    if _INDEX in pages:
        pages = {_INDEX: pages.pop(_INDEX), **pages}
    return pages


def _title(path):
    """the first heading of a page, without the leading '#'"""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return path.stem


def _header(name):
    return "pymiediff {} | guide: {} | all topics: {} topics\n{}\n".format(
        _version(), name, _CMD, "-" * 72
    )


def _emit(text, print_):
    if print_:
        print(text)
    return text


def topics(print_=True):
    """List the topics of the guide, one line each.

    Parameters
    ----------
    print_ : bool, default=True
        Print the list.

    Returns
    -------
    str
        The list.
    """
    lines = [_header("topics"), "{} <topic>   (or pmd.guide('<topic>'))\n".format(_CMD)]
    for name, path in _pages().items():
        lines.append("  {:16s} {}".format(name, _title(path)))
    lines.append(
        "\n  {:16s} {}".format(
            "api [NAME]",
            "API reference of the installed code, e.g. 'api pmd.multishell' "
            "or 'api pmd.Particle.get_nearfields'",
        )
    )
    return _emit("\n".join(lines), print_)


def show(topic=None, print_=True):
    """Print a page of the guide.

    Parameters
    ----------
    topic : str, optional
        A topic name (see :func:`topics`). Default: the overview page.
    print_ : bool, default=True
        Print the page.

    Returns
    -------
    str
        The page, with a header line that names the installed version.

    Raises
    ------
    ValueError
        Unknown topic; the message names the closest topics.

    Examples
    --------
    >>> import pymiediff as pmd
    >>> text = pmd.guide.show("observables", print_=False)
    >>> text.startswith("pymiediff ")
    True
    """
    name = _INDEX if topic in (None, "", _INDEX) else str(topic).strip().lower()
    pages = _pages()
    if name not in pages:
        close = difflib.get_close_matches(name, list(pages), n=3, cutoff=0.4)
        raise ValueError(
            "unknown guide topic {!r}{}. Topics: {}".format(
                topic,
                " - did you mean {}?".format(" or ".join(repr(c) for c in close))
                if close
                else "",
                ", ".join(pages),
            )
        )
    return _emit(_header(name) + pages[name].read_text(encoding="utf-8"), print_)


# --- level 2: API reference from the installed code --------------------------
def _resolve(name):
    """object for a dotted name; 'pmd.' is short for 'pymiediff.'"""
    name = name.strip()
    if name in ("pmd", "pymiediff"):
        return importlib.import_module("pymiediff")
    if name.startswith("pmd."):
        name = "pymiediff." + name[4:]
    elif not name.startswith("pymiediff."):
        name = "pymiediff." + name
    parts = name.split(".")
    obj, i = None, len(parts)
    while i > 0:  # the longest importable module prefix
        try:
            obj = importlib.import_module(".".join(parts[:i]))
            break
        except ImportError:
            i -= 1
    for j, attr in enumerate(parts[i:]):
        if not hasattr(obj, attr):
            here = ".".join(parts[: i + j])
            options = [n for n in dir(obj) if not n.startswith("_")]
            close = difflib.get_close_matches(attr, options, n=3, cutoff=0.5)
            raise AttributeError(
                "{} has no attribute {!r}{}".format(
                    here,
                    attr,
                    " - did you mean {}?".format(", ".join(close)) if close else "",
                )
            )
        obj = getattr(obj, attr)
    return obj


def _first_line(obj):
    doc = inspect.getdoc(obj) or ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def _signature(obj):
    try:
        target = obj.__init__ if inspect.isclass(obj) else obj
        sig = str(inspect.signature(target))
    except (TypeError, ValueError):
        return ""
    return sig.replace("(self, ", "(").replace("(self)", "()")


def _public_names(mod):
    names = getattr(mod, "__all__", None)
    if names:
        return list(names)
    out = []
    for n in dir(mod):
        if n.startswith("_"):
            continue
        obj = getattr(mod, n)
        # skip what the module imported from elsewhere (torch, numpy, ...)
        home = getattr(obj, "__module__", None) or getattr(obj, "__name__", "")
        if isinstance(obj, types.ModuleType):
            home = obj.__name__
        if not str(home).startswith("pymiediff"):
            continue
        out.append(n)
    return out


def _module_index(mod):
    lines = ["{} - {}".format(mod.__name__, _first_line(mod)), ""]
    for n in _public_names(mod):
        obj = getattr(mod, n, None)
        if obj is None:
            continue
        if isinstance(obj, types.ModuleType):
            kind, sig = "module", ""
        elif inspect.isclass(obj):
            kind, sig = "class", _signature(obj)
        elif callable(obj):
            kind, sig = "function", _signature(obj)
        else:
            kind, sig = type(obj).__name__, ""
        lines.append("  {} [{}]{}".format(n, kind, sig))
        first = _first_line(obj) if kind in ("module", "class", "function") else ""
        if first:
            lines.append("      " + first)
    lines.append(
        "\nfull docstring of one name: {} api {}.<name>".format(
            _CMD, mod.__name__.replace("pymiediff", "pmd", 1)
        )
    )
    return "\n".join(lines)


def _object_doc(obj, name):
    lines = ["{}{}".format(name, _signature(obj)), ""]
    lines.append(inspect.getdoc(obj) or "(no docstring)")
    if inspect.isclass(obj):
        methods = [
            m for m, v in inspect.getmembers(obj) if not m.startswith("_") and callable(v)
        ]
        if methods:
            lines += ["", "public methods: " + ", ".join(methods)]
    return "\n".join(lines)


def api(name=None, print_=True):
    """API reference of the installed pymiediff, built from its docstrings.

    Parameters
    ----------
    name : str, optional
        A module (``"pmd.multishell"``, ``"materials"``) lists its public names
        with their first docstring line; any other object
        (``"pmd.Particle.get_nearfields"``) prints its signature and full
        docstring. Default: the top level package.
    print_ : bool, default=True
        Print the result.

    Returns
    -------
    str
        The reference text.

    Raises
    ------
    AttributeError
        Unknown name; the message names the closest ones.

    Examples
    --------
    >>> import pymiediff as pmd
    >>> text = pmd.guide.api("pmd.multishell.nearfields", print_=False)
    >>> "chunk_size" in text
    True
    """
    obj = _resolve(name or "pymiediff")
    label = (name or "pmd").strip()
    if isinstance(obj, types.ModuleType):
        body = _module_index(obj)
    else:
        body = _object_doc(obj, label)
    return _emit(_header("api " + label) + body, print_)


# --- the skill ---------------------------------------------------------------
def install_skill(directory):
    """Write the agent skill file to ``directory/pymiediff/SKILL.md``.

    Parameters
    ----------
    directory : str
        The skill directory of the agent, for instance ``~/.claude/skills``
        (Claude Code) or ``~/.pi/agent/skills`` (pi).

    Returns
    -------
    str
        Path of the written file.
    """
    target = pathlib.Path(os.path.expanduser(str(directory))) / "pymiediff" / _SKILL
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((_HERE / _SKILL).read_text(encoding="utf-8"), encoding="utf-8")
    return str(target)


_USAGE = """usage: python -m pymiediff.guide [TOPIC | topics | api [NAME] | --skill | --install-skill DIR]

  (no argument)        the overview: start here
  TOPIC                one topic page, e.g. 'observables' (list: 'topics')
  api [NAME]           API reference from the installed code, e.g.
                       'api pmd.multishell', 'api pmd.Particle.get_nearfields'
  --skill              print the agent skill file (SKILL.md)
  --install-skill DIR  write it to DIR/pymiediff/SKILL.md"""


def _main(argv=None):
    """command line of ``python -m pymiediff.guide``; returns the exit code"""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args:
            show()
        elif args[0] in ("-h", "--help", "help"):
            print(_USAGE)
        elif args[0] == "topics":
            topics()
        elif args[0] == "api":
            api(args[1] if len(args) > 1 else None)
        elif args[0] == "--skill":
            print((_HERE / _SKILL).read_text(encoding="utf-8"))
        elif args[0] == "--install-skill":
            if len(args) < 2:
                print(
                    "--install-skill needs a directory, e.g. ~/.claude/skills",
                    file=sys.stderr,
                )
                return 2
            print("wrote " + install_skill(args[1]))
        else:
            show(" ".join(args))
    except (ValueError, AttributeError) as err:
        print("error: {}".format(err), file=sys.stderr)
        return 1
    return 0


class _CallableModule(types.ModuleType):
    """``pmd.guide(topic)`` calls :func:`show`"""

    def __call__(self, topic=None, print_=True):
        return show(topic, print_=print_)


sys.modules[__name__].__class__ = _CallableModule
