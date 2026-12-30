"""B-ASIC icons."""

from importlib import resources
from pathlib import Path

import qtawesome
from qtpy.QtGui import QIcon

from b_asic.gui_utils.theme import current_theme

ICONS = {
    "save": "mdi6.content-save",
    "save-as": "mdi6.content-save-edit",
    "undo": "mdi6.undo",
    "redo": "mdi6.redo",
    "new": "mdi6.file-outline",
    "open": "mdi6.folder-open",
    "import": "mdi6.import",
    "legend": "mdi6.map-legend",
    "close": "mdi6.close",
    "all": "mdi6.select-all",
    "none": "mdi6.select-remove",
    "new-sfg": "ph.selection-plus",
    "plot-schedule": "mdi6.chart-gantt",
    "increase-timeresolution": "ph.clock-clockwise",
    "decrease-timeresolution": "ph.clock-counter-clockwise",
    "quit": "ph.power",
    "info": "ph.info",
    "gitlab": "ph.gitlab-logo-simple",
    "docs": "ph.book",
    "about": "ph.question",
    "keys": "ph.keyboard",
    "add-operations": "ph.math-operations",
    "zoom-to-fit": "mdi6.fit-to-page",
    "faq": "mdi6.frequently-asked-questions",
    "sim": "mdi6.chart-line",
    "reorder": ("msc.graph-left", {"rotated": -90}),
    "full-screen": "mdi6.fullscreen",
    "full-screen-exit": "mdi6.fullscreen-exit",
    "warning": "fa5s.exclamation-triangle",
    "port-numbers": "fa5s.hashtag",
    "swap": "fa5s.arrows-alt-v",
    "asap": "fa5s.fast-backward",
    "alap": "fa5s.fast-forward",
}


def get_logo_icon() -> QIcon:
    """Load the B-ASIC logo from the installed package or source tree."""
    logo = resources.files("b_asic").joinpath("logos", "small_logo.png")
    if not logo.is_file():
        logo = Path(__file__).resolve().parents[3] / "logos" / "small_logo.png"
    return QIcon(str(logo))


def get_icon(name: str) -> QIcon:
    """Return icon for given name."""
    info = ICONS[name]
    colors = current_theme()
    options = {
        "color": colors.text.name(),
        "color_active": colors.accent.name(),
        "color_disabled": colors.text_muted.name(),
        "color_selected": colors.text.name(),
    }
    if isinstance(info, str):
        return qtawesome.icon(info, **options)
    return qtawesome.icon(info[0], **info[1], **options)
