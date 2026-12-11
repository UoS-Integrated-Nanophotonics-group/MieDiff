# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os

# before pymiediff import:
# lower tqdm update rate to reduce progress bar "spam"
os.environ["TQDM_MININTERVAL"] = "30"

import sys
import warnings
import pymiediff

# _agent_setup.py (next to this file): the agent setup page
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _agent_setup

project = "pymiediff-doc"
copyright = "2025, P. R. Wiecha"
author = "P. R. Wiecha, O. K. Jackson"

# The short X.Y version.
version = pymiediff.__version__
# The full version, including alpha/beta/rc tags.
release = version


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
]


exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_agent_setup_template.md"]


source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
pygments_style = "sphinx"

# The master toctree document.
master_doc = "index"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = "alabaster"
# html_theme = "pydata_sphinx_theme"
html_theme = "sphinx_book_theme"
html_theme_options = {
    "logo": {
        "alt_text": "pyMieDiff - Home",
        "text": "Mie + autodiff",
        "image_light": "_static/pymiediff_logo-light.png",
        "image_dark": "_static/pymiediff_logo-dark.png",
    }
}

# -- options for autodoc -------------------------------------------------
autosummary_generate = True
templates_path = ['_templates']


# -- Options for automatic gallery -------------------------------------------------
# https://sphinx-gallery.github.io/stable/configuration.html
image_scrapers = ("matplotlib")
sphinx_gallery_conf = {
    "examples_dirs": "../../examples",  # path to your example scripts
    "gallery_dirs": "auto_gallery",  # path to where to save gallery generated output
    "filename_pattern": "/ex_",  # prefix of files to execute for image generation
    "ignore_pattern": "dev_",  # prefix / suffix of ignored files
    "remove_config_comments": True,  # remove sphinx config comments
    "image_scrapers": image_scrapers,
    "reset_modules": ("matplotlib"),
    "compress_images": ("images", "thumbnails"),
    "within_subsection_order": "FileNameSortKey",  # example order
    "show_memory": True,
    # "parallel": 4,  # faster evaluation, but no memory profiling
}

# Remove matplotlib agg warnings from generated doc when using plt.show
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Matplotlib is currently using agg, which is a"
    " non-GUI backend, so cannot show the figure.",
)


# -- pages for AI coding agents ------------------------------------------------
# agent-setup.md (install instructions an agent follows) and llms.txt (the guide
# overview with links) are written to the root of the HTML output.


def _write_llms_txt(app, exception):
    """llms.txt at the root of the HTML output: the guide overview and its topics

    Agents that fetch the documentation site find the same guide as
    ``python -m pymiediff.guide``; the links point to the HTML pages.
    """
    if exception is not None or app.builder.format != "html":
        return
    from docutils.nodes import make_id  # the section ids of the HTML pages
    from pymiediff import guide

    pages = guide._pages()
    lines = [
        "# pymiediff {}".format(pymiediff.__version__),
        "",
        "> Differentiable Mie theory in PyTorch: cross sections, multipoles, angular "
        "scattering and near fields of homogeneous, core-shell and multilayer spheres "
        "and infinite cylinders, with automatic differentiation, vectorized, on CPU "
        "and GPU.",
        "",
        "The same guide ships with the package: `python -m pymiediff.guide` "
        "(it matches the installed version).",
        "",
        "## Guide",
        "",
        "- [Agent setup](agent-setup.md): install pymiediff and its agent skill, step by step",
        "- [Using pymiediff with AI agents](agents.html): offline guide, skill",
    ]
    for name, path in pages.items():
        title = guide._title(path)
        command = "python -m pymiediff.guide" + ("" if name == "index" else " " + name)
        lines.append(
            "- [{}](agent_guide.html#{}): `{}`".format(title, make_id(title), command)
        )
    lines += ["", "## Overview", "", pages["index"].read_text(encoding="utf-8")]
    with open(os.path.join(app.outdir, "llms.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_agent_setup(app, exception):
    """agent-setup.md at the root of the HTML output"""
    if exception is not None or app.builder.format != "html":
        return
    with open(os.path.join(app.outdir, "agent-setup.md"), "w", encoding="utf-8") as f:
        f.write(_agent_setup.render(pymiediff.__version__))


def _insert_agent_setup_url(app, docname, source):
    """the pages name the setup page of the site"""
    source[0] = source[0].replace("@AGENT_SETUP_URL@", _agent_setup.SETUP_URL)


def setup(app):
    app.connect("build-finished", _write_llms_txt)
    app.connect("build-finished", _write_agent_setup)
    app.connect("source-read", _insert_agent_setup_url)
