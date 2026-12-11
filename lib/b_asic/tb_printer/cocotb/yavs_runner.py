"""YAVS runner for cocotb's VHDL tests."""

import shutil
from typing import ClassVar

from cocotb_tools.config import lib_name_path
from cocotb_tools.runner import Runner


class YavsRunner(Runner):
    """Run VHDL through YAVS using cocotb's NVC VHPI library."""

    supported_gpi_interfaces: ClassVar[dict[str, list[str]]] = {"vhdl": ["vhpi"]}

    def _simulator_in_path(self):
        if shutil.which("yavs") is None:
            raise SystemExit("yavs executable not found")

    def _get_include_options(self, includes):
        raise NotImplementedError("VHDL does not use include directories")

    def _get_define_options(self, defines):
        raise NotImplementedError("VHDL does not use preprocessor definitions")

    def _get_parameter_options(self, parameters):
        return [f"-g{name}={value}" for name, value in parameters.items()]

    def _build_command(self):
        library = self.hdl_library
        return [
            [
                "yavs",
                "analyze",
                "--work",
                f"{library}:{self.build_dir / library}",
                *(arg.value for arg in self._build_args),
                *(str(source.value) for source in self._sources + self._vhdl_sources),
            ]
        ]

    def _test_command(self):
        library = self.hdl_toplevel_library
        plugin = lib_name_path("vhpi", "nvc")
        return [
            [
                "yavs",
                "run",
                "--work",
                f"{library}:{self.build_dir / library}",
                "--vhpi",
                f"{plugin}:vhpi_startup_routines_bootstrap",
                *(["--wave", f"{self.sim_hdl_toplevel}.fst"] if self.waves else []),
                *(["--surfer"] if self.gui else []),
                *self.elab_args,
                *self._get_parameter_options(self.parameters),
                *self.test_args,
                self.sim_hdl_toplevel,
                *self.plusargs,
            ]
        ]
