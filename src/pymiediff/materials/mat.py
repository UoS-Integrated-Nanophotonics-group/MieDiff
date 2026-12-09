# -*- coding: utf-8 -*-
"""
provider for dielectric functions of selected materials.
"""
# %%

import warnings
import importlib.resources as pkg_resources
import pathlib

import torch

from pymiediff.helper import interp1d
from pymiediff import materials  # caution, dangerous wrt circular imports


# material data is stored and evaluated in double precision, to match the
# default (double precision) Mie solver.
DTYPE_FLOAT = torch.float64
DTYPE_COMPLEX = torch.complex128


# --- get all available tabulated materials
DATA_FOLDER = "data/"
data_files = pkg_resources.files(materials).joinpath(DATA_FOLDER).iterdir()

REFINDEX_DATA = {}
for f in data_files:
    f_n = pathlib.Path(f).name
    mat_name = f_n.split("_")[0]
    REFINDEX_DATA[mat_name.lower()] = [f, mat_name]


def list_available_materials(verbose=False):
    """Return all keys for the database materials"""
    if verbose:
        for f in REFINDEX_DATA:
            print("{}: {}".format(f, pathlib.Path(REFINDEX_DATA[f][0]).name))
    return [f for f in REFINDEX_DATA]


# --- internal helpers
def _load_tabulated(dat_str):
    rows = dat_str["data"].split("\n")
    splitrows = [c.split() for c in rows]
    wl = []
    eps = []
    for s in splitrows:
        if len(s) > 0:
            wl.append(1000.0 * float(s[0]))  # microns --> nm
            _n = float(s[1])
            if len(s) > 2:
                _k = float(s[2])
            else:
                _k = 0.0
            eps.append((_n + 1j * _k) ** 2)
    return wl, eps


def _load_formula(dat_str):
    model_type = int((dat_str["type"].split())[1])
    coeff = [float(s) for s in dat_str["coefficients"].split()]

    # validity range (convert to nm). no range given: assume valid everywhere
    wl_range = [0.0, float("inf")]
    for k in ["range", "wavelength_range"]:
        if k in dat_str:
            wl_range = [1e3 * float(v) for v in dat_str[k].split()[:2]]
            break

    return model_type, wl_range, coeff


def _get_axis_existing_or_new_axes():
    """return current matplotlib axes, create a figure if none exists

    Returns:
        tuple: (axes, show), `show` is True if a new figure was created
    """
    import matplotlib.pyplot as plt

    show = len(plt.get_fignums()) == 0
    if show:
        plt.figure()
    return plt.gca(), show


# --- material defining base class
class MaterialBase:
    """base class for material permittivity"""

    __name__ = "material dielectric constant base class"

    def __init__(self, device: torch.device = "cpu"):
        self.device = device

    def __repr__(self, verbose: bool = False):
        """description about material"""
        out_str = " ------ base material class - doesn't define anything yet -------"
        return out_str

    def set_device(self, device):
        """move all tensors of the class to device"""
        self.device = device

    def get_epsilon(self, wavelength: float):
        """return permittivity at `wavelength`"""
        raise NotImplementedError("Needs to be implemented in child class.")

    def plot_epsilon(self, wavelengths=torch.linspace(400, 1400, 100)):
        """plot the permittivity dispersion

        Args:
            wavelengths (torch.Tensor, optional): wavelengths to evaluate. Defaults to torch.linspace(400, 1400, 100).
        """
        import matplotlib.pyplot as plt
        from pymiediff.helper import detach_tensor

        eps = self.get_epsilon(wavelengths)

        # plot
        ax, show = _get_axis_existing_or_new_axes()

        ax.set_title("epsilon - '{}'".format(self.__name__))
        ax.plot(
            detach_tensor(wavelengths),
            detach_tensor(eps.real),
            label=r"Re($\epsilon$)",
        )
        ax.plot(
            detach_tensor(wavelengths),
            detach_tensor(eps.imag),
            label=r"Im($\epsilon$)",
        )
        ax.legend()
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("permittivity")

        if show:
            plt.show()

    def plot_refractive_index(self, wavelengths=torch.linspace(400, 1400, 100)):
        """plot the refractive index dispersion

        Args:
            wavelengths (torch.Tensor, optional): wavelengths to evaluate. Defaults to torch.linspace(400, 1400, 100).
        """
        import matplotlib.pyplot as plt
        from pymiediff.helper import detach_tensor

        n_mat = self.get_epsilon(wavelengths) ** 0.5

        # plot
        ax, show = _get_axis_existing_or_new_axes()

        ax.set_title("ref. index - '{}'".format(self.__name__))
        ax.plot(
            detach_tensor(wavelengths),
            detach_tensor(n_mat.real),
            label="n",
        )
        ax.plot(
            detach_tensor(wavelengths),
            detach_tensor(n_mat.imag),
            label="k",
        )
        ax.legend()
        ax.set_xlabel("wavelength (nm)")
        ax.set_ylabel("refractive index")

        if show:
            plt.show()


class MatConstant(MaterialBase):
    """constant permittivity (material without dispersion)

    Takes the **permittivity** eps = n^2, not the refractive index:
    ``MatConstant(1.45**2)`` for glass.
    """

    def __init__(self, eps=2.0 + 0.0j, device: torch.device = "cpu"):
        """constant permittivity material

        Args:
            eps (complex, optional): complex permittivity value. Defaults to (2.0 + 0.0j).
            device (torch.device, optional): Defaults to "cpu"
        """
        super().__init__(device=device)

        self.eps_scalar = torch.as_tensor(eps, dtype=DTYPE_COMPLEX, device=self.device)

        _eps_re = torch.round(self.eps_scalar.real, decimals=2)
        _eps_im = torch.round(self.eps_scalar.imag, decimals=3)
        if _eps_im == 0:
            self.__name__ = "eps={:.2f}".format(_eps_re)
        else:
            self.__name__ = "eps={:.2f}+i{:.3f}".format(_eps_re, _eps_im)

    def __repr__(self, verbose: bool = False):
        """description about material"""
        out_str = "constant, isotropic material. permittivity = {:.2f}".format(
            self.eps_scalar
        )
        return out_str

    def set_device(self, device):
        super().set_device(device)
        self.eps_scalar = self.eps_scalar.to(device)

    def get_epsilon(self, wavelength):
        """dispersionless, constant permittivity function

        Args:
            wavelength (float or torch.Tensor): in nm, scalar or 1D

        Returns:
            torch.Tensor: complex permittivity at `wavelength` (complex128)
        """
        ones = 1.0
        wavelength = torch.as_tensor(wavelength, device=self.device)
        wavelength = wavelength.squeeze()

        # multiple wavelengths
        if len(wavelength.shape) == 1:
            ones = torch.ones(wavelength.shape[0], dtype=DTYPE_FLOAT, device=self.device)

        return ones * self.eps_scalar


# --- main interface classes for tabulated permittivity
class MatDatabase(MaterialBase):
    """dispersion from a database entry

    Use permittivity data from included database (data from https://refractiveindex.info/),
    or by loading a yaml file downloaded from https://refractiveindex.info/. Currently
    supported ref.index formats are tabulated n(k) data or Sellmeier model.

    Tabulated materials natively available in pymiediff can be
    printed via :func:`pymiediff.materials.list_available_materials()`

    Requires `pyyaml` (pip3 install pyyaml)

    Parameters
    ----------
    name : str
        name of database entry

    yaml_file : str, default: None
        optional filename of yaml refractiveindex data to load. In case a
        filename is provided, `name` will only be used as __name__ attribute
        for the class instance.

    """

    def __init__(
        self,
        name="",
        yaml_file=None,
        device: torch.device = "cpu",
        init_lookup_wavelengths=None,
    ):
        """dispersion from a database entry

        supports data following the yaml format of refractiveindex.info.
        Currently tabulated permittivity and Sellmeier models are supported.

        Args:
            name (str, optional): Name of database entry. Defaults to "".
            yaml_file (_type_, optional): path to optional yaml file with material data to load. If given, file is loaded and no data-base entry will be used, even if the name matches. Defaults to None.
            device (torch.device, optional): Defaults to "cpu".
            init_lookup_wavelengths (torch.Tensor, optional): deprecated, has no effect (evaluation is vectorized). Defaults to None.

        Raises:
            ValueError: Unknown material or unknown dispersion model type
        """
        import yaml

        super().__init__(device=device)

        if (name == "") and (yaml_file is None):
            raise ValueError(
                "No material specified. Available materials in database: {}".format(
                    list(REFINDEX_DATA.keys())
                )
            )
        if (yaml_file is None) and (name.lower() not in REFINDEX_DATA):
            raise ValueError(
                "'{}': Unknown material. Available materials in database: {}".format(
                    name, REFINDEX_DATA.keys()
                )
            )

        # load database entry from yaml
        if yaml_file is None:
            yaml_file = REFINDEX_DATA[name.lower()][0]
            self.__name__ = REFINDEX_DATA[name.lower()][1]
        else:
            if name:
                self.__name__ = name
            else:
                self.__name__ = pathlib.Path(yaml_file).stem

        with open(yaml_file, "r", encoding="utf8") as f:
            self.dset = yaml.load(f, Loader=yaml.BaseLoader)

        if len(self.dset["DATA"]) > 1:
            warnings.warn(
                "Several model entries in data-set for '{}' ({}). Using first entry.".format(
                    name, yaml_file
                )
            )
        dat = self.dset["DATA"][0]
        self.type = dat["type"]
        self.wl_dat = torch.Tensor([])
        self.eps_dat = torch.Tensor([])
        self._warned_range = False

        # load refractive index model.
        # currently supported: tabulated data and Sellmeier model.
        # - tabulated data
        if self.type.split()[0] == "tabulated":
            wl_dat, eps_dat = _load_tabulated(dat)
            self.wl_dat = torch.as_tensor(wl_dat, dtype=DTYPE_FLOAT, device=self.device)
            self.eps_dat = torch.as_tensor(
                eps_dat, dtype=DTYPE_COMPLEX, device=self.device
            )
            self.model_type = "data"
            self.coeff = []
            self.wl_range = [
                float(torch.min(self.wl_dat)),
                float(torch.max(self.wl_dat)),
            ]

        # - Sellmeier
        elif self.type.split()[0] == "formula":
            self.model_type, self.wl_range, self.coeff = _load_formula(dat)
            if self.model_type != 1:
                raise ValueError(
                    "'{}': refractiveindex.info formula {} not supported. "
                    "Only formula 1 (Sellmeier) is implemented.".format(
                        self.__name__, self.model_type
                    )
                )
            self.model_type = "sellmeier"
        else:
            raise ValueError(
                "refractiveindex.info data type '{}' not implemented yet.".format(
                    self.type
                )
            )

        # `init_lookup_wavelengths` is kept for backwards compatibility only:
        # the permittivity is evaluated vectorized, so no lookup table is used.
        if init_lookup_wavelengths is not None:
            warnings.warn(
                "`init_lookup_wavelengths` is deprecated and has no effect: "
                "permittivities are evaluated vectorized without a lookup table.",
                DeprecationWarning,
                stacklevel=2,
            )

    def __repr__(self, verbose: bool = False):
        """description about material"""
        out_str = ' ----- Material "{}" ({}) -----'.format(
            self.__name__, self.model_type
        )
        if self.model_type == "data":
            out_str += "\n tabulated wavelength range: {:.1f}nm - {:.1f}nm".format(
                *self.wl_range
            )
        elif self.model_type == "sellmeier":
            out_str += "\n Sellmeier model validity range: {:.1f}nm - {:.1f}nm".format(
                *self.wl_range
            )
        return out_str

    def set_device(self, device):
        super().set_device(device)
        self.wl_dat = self.wl_dat.to(device)
        self.eps_dat = self.eps_dat.to(device)

    def _eval(self, wavelength):
        """evaluate refractiveindex.info model"""

        # - tabulated, using bilinear interpolation
        if self.model_type == "data":
            # torch implementation of 1d interpolation:
            eps = interp1d(wavelength, self.wl_dat, self.eps_dat)

        # - Sellmeier
        elif self.model_type == "sellmeier":
            # wavelength factor 1/1000: nm --> microns
            wl_mu_sq = (wavelength / 1000.0) ** 2
            eps = 1 + self.coeff[0] + torch.zeros_like(wl_mu_sq)
            for i in range(1, len(self.coeff), 2):
                c1, c2 = self.coeff[i], self.coeff[i + 1]
                eps = eps + c1 * wl_mu_sq / (wl_mu_sq - c2**2)

        else:
            raise ValueError(
                "Only formula '1' (Sellmeier) or 'data' models supported so far."
            )

        return eps

    def _check_range(self, wavelength):
        """Warn (once per material) if `wavelength` leaves the validity range.

        Outside the tabulated range, the permittivity is held constant at the
        value of the closest data point; Sellmeier models are evaluated but
        are not validated there.
        """
        if self._warned_range or wavelength.numel() == 0:
            return
        wl_min = float(wavelength.detach().min())
        wl_max = float(wavelength.detach().max())
        lo, hi = self.wl_range
        if wl_min < lo or wl_max > hi:
            self._warned_range = True
            if self.model_type == "data":
                behaviour = "constant extrapolation of the closest data point"
            else:
                behaviour = "model evaluated outside its validity range"
            warnings.warn(
                "Material '{}': wavelength(s) {:.1f}nm - {:.1f}nm outside the "
                "available range {:.1f}nm - {:.1f}nm ({}).".format(
                    self.__name__, wl_min, wl_max, lo, hi, behaviour
                ),
                stacklevel=3,
            )

    def get_epsilon(self, wavelength):
        """get permittivity at `wavelength`

        Evaluation is vectorized and differentiable with respect to
        `wavelength`. A warning is issued (once per material instance) if
        `wavelength` is outside the range of the data or model.

        Args:
            wavelength (float or torch.Tensor): in nm, scalar or 1D

        Returns:
            torch.Tensor: complex permittivity at `wavelength` (complex128)
        """
        wavelength = torch.as_tensor(wavelength, dtype=DTYPE_FLOAT, device=self.device)
        wavelength = wavelength.squeeze()

        self._check_range(wavelength)
        eps = self._eval(wavelength)

        return torch.as_tensor(eps, device=self.device).to(dtype=DTYPE_COMPLEX)
