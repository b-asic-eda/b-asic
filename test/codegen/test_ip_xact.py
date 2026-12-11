"""IP-XACT metadata for the VHDL implementation of an architecture."""

import pytest
from lxml import etree
from pyEDAA.IPXACT import __VERSION_TABLE__

from b_asic.code_printer import VhdlPrinter
from b_asic.data_type import DataType


@pytest.mark.parametrize("edition", ["2009", "2014", "2022"])
def test_ip_xact(tmp_path, arch_simple, edition):
    printer = VhdlPrinter(dt=DataType((2, 6), output_wl=(1, 4), is_complex=True))
    printer.print(arch=arch_simple, path=tmp_path, ip_xact=edition, enable_pin=False)
    document = etree.parse(tmp_path / "simple.xml")
    schema = __VERSION_TABLE__[edition]
    etree.XMLSchema(etree.parse(schema.LocalPath)).assertValid(document)
    component = document.getroot()
    ns = {"": schema.SchemaUri}
    assert component.tag == f"{{{schema.SchemaUri}}}component"
    assert component.findtext("name", namespaces=ns) == "simple"
    if edition == "2009":
        assert (
            component.findtext("model/views/view/modelName", namespaces=ns)
            == "simple(rtl)"
        )
        vector = "wire/vector"
    else:
        assert (
            component.findtext(
                "model/instantiations/componentInstantiation/moduleName", namespaces=ns
            )
            == "simple"
        )
        vector = "wire/vectors/vector"
    files = component.findall("fileSets/fileSet/file/name", ns)
    assert [file.text for file in files] == printer.get_compile_order(arch_simple)
    ports = {
        port.findtext("name", namespaces=ns): (
            port.findtext("wire/direction", namespaces=ns),
            port.findtext(f"{vector}/left", namespaces=ns),
            port.findtext(f"{vector}/right", namespaces=ns),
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


@pytest.mark.parametrize("invalid", [True, False, "", "2023"])
def test_invalid_ip_xact(tmp_path, arch_simple, invalid):
    printer = VhdlPrinter(dt=DataType(8))
    with pytest.raises(ValueError, match="ip_xact must be"):
        printer.print(arch=arch_simple, path=tmp_path, ip_xact=invalid)
    assert not list(tmp_path.iterdir())


def test_no_ip_xact_by_default(tmp_path, arch_simple):
    VhdlPrinter(dt=DataType(8)).print(arch=arch_simple, path=tmp_path)
    assert not (tmp_path / "simple.xml").exists()
