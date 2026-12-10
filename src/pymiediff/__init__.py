# encoding=utf-8
#
# Copyright (C) 2024-2026, O. K. Jackson, P. R. Wiecha
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
"""
pyMieDiff - Mie + auto-diff

Mie theory for core-shell particles, implemted in pytorch.

API
===

Particle class
--------------

The :class:`pymiediff.Particle` class describes core-shell particles
and provides high-level access to the main functionalities:


.. currentmodule:: pymiediff

.. autosummary::
   :recursive:
   :toctree: generated/

   Particle
   Cylinder


Multishell
----------

This contains the multishell Mie coefficients and observables
like cross sections, angular scattering and near-fields

.. autosummary::
   :toctree: generated/

   multishell


Cylinder
--------

Mie theory of infinitely long, homogeneous circular cylinders (2D): Mie
coefficients, cross sections per unit length and angular scattering at normal
incidence. Multilayer (core-shell) cylinders are not supported yet.

.. autosummary::
   :toctree: generated/

   cylinder


Materials
----------

pymiediff contains pyTorch autodiff classes to interpolate tabulated material
permittivities, compatible with the refractiveindex.info format.

.. autosummary::
   :toctree: generated/

   materials


Special
----------

pymiediff contains pyTorch autodiff comptible spherical bessel functions and
their derivatives.

.. autosummary::
   :toctree: generated/

   special


Helper
------

pyMieDiff contains tools e.g. for truncation critera, interpolation,
numerical gradients.

.. autosummary::
   :toctree: generated/

   helper
   helper.tg


Offline guide
-------------

New here, or a coding agent? Read the offline guide of the installed version:
``python -m pymiediff.guide`` (or ``pmd.guide()``), its topics with
``python -m pymiediff.guide topics``, the API with
``python -m pymiediff.guide api pmd.Particle``.

.. autosummary::
   :toctree: generated/

   guide

"""

__name__ = "pymiediff"
__version__ = "0.15"
__date__ = "12/09/2026"  # MM/DD/YYY
__license__ = "GPL3"
__status__ = "alpha"

__copyright__ = "Copyright 2024-2026"
__author__ = "Peter R. Wiecha, Oscar K. Jackson"
__maintainer__ = "Peter R. Wiecha, Oscar K. Jackson"
__email__ = "pwiecha@laas.fr, O.K.Jackson@soton.ac.uk"
# other contributors:
__credits__ = []


# --- populate namespace
# import here all modules, subpackages, functions, classes available from the package
# that should be available from the top-level of the package namespace

# modules
from pymiediff.main import Particle, Cylinder
from . import special
from . import multishell
from . import cylinder
from . import coreshell
from . import helper
from . import materials
from . import guide  # offline guide; the module is callable: pmd.guide(topic)

# --- coding agents get one line on stderr pointing to the offline guide
from ._agent_hint import maybe_show as _maybe_show_agent_hint

_maybe_show_agent_hint(__version__)
del _maybe_show_agent_hint
