"""IP-XACT metadata for the VHDL implementation of an architecture."""

import xml.etree.ElementTree as ET

from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType


def test_ip_xact(tmp_path, arch_simple):
    printer = VhdlPrinter(DataType((2, 6), output_wl=(1, 4), is_complex=True))
    printer.print(arch_simple, path=tmp_path, ip_xact=True, enable_pin=False)
    component = ET.parse(tmp_path / "simple.xml").getroot()
    ns = {"": "http://www.accellera.org/XMLSchema/IPXACT/1685-2014"}
    assert component.findtext("name", namespaces=ns) == "simple"
    assert (
        component.findtext(
            "model/instantiations/componentInstantiation/moduleName", namespaces=ns
        )
        == "simple"
    )
    files = component.findall("fileSets/fileSet/file/name", ns)
    assert [file.text for file in files] == printer.get_compile_order(arch_simple)
    ports = {
        port.findtext("name", namespaces=ns): (
            port.findtext("wire/direction", namespaces=ns),
            port.findtext("wire/vectors/vector/left", namespaces=ns),
            port.findtext("wire/vectors/vector/right", namespaces=ns),
        )
        for port in component.findall("model/ports/port", ns)
    }
    assert ports == {
        "clk": ("in", None, None),
        "rst": ("in", None, None),
        "input_0_in_re": ("in", "7", "0"),
        "input_0_in_im": ("in", "7", "0"),
        "output_0_out_re": ("out", "4", "0"),
        "output_0_out_im": ("out", "4", "0"),
    }
