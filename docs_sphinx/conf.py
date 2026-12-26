# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import shutil
import sys
import os

from qtpy.QtCore import Signal

sys.path.insert(0, os.path.dirname(__file__))
from _scraper import ReprScraper

project = "B-ASIC"
copyright = "2020-2026, Oscar Gustafsson et al"
author = "Oscar Gustafsson et al"
html_logo = "../logos/logo_tiny.png"

pygments_style = "default"
pygments_dark_style = "monokai"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
    "numpydoc",  # Needs to be loaded *after* autodoc.
    "sphinx_copybutton",
]
language = "en"

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_docstring_signature = True

# nitpicky = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "graphviz": ("https://graphviz.readthedocs.io/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sympy": ("https://docs.sympy.org/latest/", None),
    "networkx": ("https://networkx.org/documentation/stable", None),
    "mplsignal": ("https://mplsignal.readthedocs.io/en/stable/", None),
    "pulp": ("https://coin-or.github.io/pulp/", None),
    "cpmpy": ("https://cpmpy.readthedocs.io/en/latest/", None),
    "apytypes": ("https://apytypes.github.io/apytypes/", None),
}

numpydoc_show_class_members = False
# numpydoc_validation_checks = {
#     "all",
#     "ES01",
#     "SA01",
#     "EX01",
#     "RT01",
#     "GL08",
#     "SA04",
#     "RT03",
# }

inheritance_node_attrs = {"fontsize": 16}

graphviz_dot = shutil.which("dot")

html_favicon = "_static/icon_logo.png"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = ["_static"]
html_theme_options = {
    # Add GitHub icon in footer
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/b-asic-eda/b-asic",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
}

# -- Options for sphinx-gallery --
sphinx_gallery_conf = {
    "examples_dirs": [
        "../galleries/examples",
        "../galleries/tutorial",
    ],
    "gallery_dirs": ["examples", "tutorial"],
    "copyfile_regex": r".*\.c$",
    "capture_repr": (),
    "subsection_order": [
        "../galleries/examples/design_examples",
        "../galleries/examples/creating_and_transforming_sfgs",
        "../galleries/examples/simulation_and_analysis",
        "../galleries/examples/scheduling",
        "../galleries/examples/architecture",
        "*",
    ],
    "within_subsection_order": "FileNameSortKey",
    "plot_gallery": "True",  # sphinx-gallery/913
    "filename_pattern": ".",
    "ignore_pattern": r"^(?:__init__|tb)\.py$",
    "doc_module": ("b_asic",),
    "reference_url": {"b_asic": None},
    "image_scrapers": (
        ReprScraper(),
        #    qtgallery.qtscraper,
        "matplotlib",
    ),
    "reset_modules": (
        #    qtgallery.reset_qapp,
        "matplotlib",
    ),
}


def fix_qt_signal_docstring(app, what, name, obj, options, lines):
    if isinstance(obj, Signal):
        lines[:] = [line.replace("*types", r"\*types") for line in lines]


# Autodoc sees the type-checking-only sp alias, not SymPy's inventory names.
_SYMPY_TYPES = {
    "sp.Basic": "sympy.core.basic.Basic",
    "sp.Expr": "sympy.core.expr.Expr",
    "sp.ImmutableDenseMatrix": "sympy.matrices.immutable.ImmutableDenseMatrix",
    "sp.Symbol": "sympy.core.symbol.Symbol",
}


def resolve_sympy_type(app, env, node, contnode):
    """Expand SymPy targets before intersphinx runs, preserving the displayed name."""
    if node.get("refdomain") == "py" and node["reftarget"] in _SYMPY_TYPES:
        node["reftarget"] = _SYMPY_TYPES[node["reftarget"]]


def setup(app):
    app.connect("autodoc-process-docstring", fix_qt_signal_docstring)
    app.connect("missing-reference", resolve_sympy_type, priority=400)
