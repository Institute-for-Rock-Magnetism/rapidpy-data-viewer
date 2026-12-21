"""RapidPy DataViewer — lightweight live demagnetization viewer.

This module is intentionally smaller than pmag_gui / demag_gui. It focuses on:
    - quick opening of live CIT or MagIC data files while an experiment is running
    - rapid directional inspection in 2D or 3D
    - simple PCA fit feedback over a chosen step interval
    - lightweight next-step hints for students during AF, thermal, or IZZI runs
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from html import escape
import math
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

try:
    from rapidpy_common.plots import pg
    _HAS_PG = True
except ImportError:
    _HAS_PG = False

from data_viewer.analysis import (
    next_step_suggestion, principal_component_fit, summarize_paleointensity, vector_for_step,
)
from data_viewer.data_loading import (
    MeasurementStep, SpecimenMeta, SusceptibilityPoint, ViewerDataset, ViewerSpecimen,
    load_cit_specimen, load_input, load_magic_directory, watch_paths_for_dataset,
)
from data_viewer.plot3d import Vector3DWidget
from data_viewer.plots import IntensityWidget, StereonetWidget, ZijderveldWidget, control_group, direction_of
from rapidpy_common.docks import create_dock_host, make_dock_widget, populate_panels_menu
from rapidpy_common.flow_layout import FlowLayout
from rapidpy_common.glass import (
    GLASS,
    apply_glass_shadow,
    apply_glassmorphism_theme,
    install_glass_shell,
)
from rapidpy_common.ui import apply_window_bounds_guard, load_app_icon, set_app_icon
from rapidpy_common.resources import asset_directory
from rapidpy_common.widgets import ContentComboBox

FitBounds = tuple[tuple[str, int] | None, tuple[str, int] | None]
_COMPACT_VIEW_WIDTH = 850
_LAYOUT_VERSION = 1
_PLOT_BG = "#FFFDF9"
_PLOT_AXIS = "#5F5154"
_PLOT_INK = GLASS.ink
_ICON_NAME = "data_viewer_icon.png"


def _viewer_assets_dir() -> Path:
    return asset_directory(
        "data_viewer_assets",
        Path(__file__).resolve().parent.parent / "assets",
    )


def _style_viewer_plot(
    plot_widget,
    *,
    x_label: str | None = None,
    y_label: str | None = None,
    compact_labels: bool = False,
) -> None:
    plot_widget.setBackground(_PLOT_BG)
    item = plot_widget.getPlotItem()
    axis_pen = pg.mkPen(_PLOT_AXIS, width=1)
    text_pen = pg.mkPen(_PLOT_INK)
    label_style = {"color": _PLOT_INK, "font-size": "9pt" if compact_labels else "9.5pt"}
    for name in ("left", "bottom", "right", "top"):
        axis = item.getAxis(name)
        axis.setPen(axis_pen)
        axis.setTextPen(text_pen)
    if x_label is not None:
        item.setLabel("bottom", x_label, **label_style)
    if y_label is not None:
        item.setLabel("left", y_label, **label_style)
    item.showGrid(x=True, y=True, alpha=0.14)


DATA_VIEWER_GLASS_QSS = f"""
QMainWindow#dataViewerWindow {{
    background: #F4EBE6;
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QMenuBar {{
    background: rgba(255, 252, 250, 0.92);
    border-bottom: 1px solid rgba(122, 2, 25, 0.14);
    color: {GLASS.ink};
    padding: 2px 6px;
}}
QMainWindow#dataViewerWindow QMenuBar::item {{
    background: transparent;
    padding: 4px 9px;
    border-radius: 6px;
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QMenuBar::item:selected {{
    background: rgba(122, 2, 25, 0.10);
    color: {GLASS.maroon_dark};
}}
QMainWindow#dataViewerWindow QStatusBar {{
    background: rgba(255, 252, 250, 0.92);
    border-top: 1px solid rgba(122, 2, 25, 0.14);
    color: {GLASS.muted};
    font-size: 11px;
}}
QMainWindow#dataViewerWindow QStatusBar::item {{
    border: none;
}}
QMainWindow#dataViewerWindow QLabel#statusBarMeta {{
    background: transparent;
    color: {GLASS.maroon_dark};
    font-size: 11px;
    font-weight: 620;
    padding: 0 6px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop,
QMainWindow#dataViewerWindow QWidget#glassBackdrop QWidget {{
    background: transparent;
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QScrollArea,
QMainWindow#dataViewerWindow QWidget#glassBackdrop QScrollArea > QWidget,
QMainWindow#dataViewerWindow QWidget#glassBackdrop QScrollArea > QWidget > QWidget {{
    background: transparent;
    border: none;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#glassHeader {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.92), stop:1 rgba(255, 250, 248, 0.78));
    border: 1px solid rgba(122, 2, 25, 0.18);
    border-radius: 15px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#glassHeaderTitle {{
    color: {GLASS.maroon_dark};
    font-size: 18px;
    font-weight: 780;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#glassHeaderSubtitle {{
    color: {GLASS.muted};
    font-size: 11px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#glassHeaderBadge {{
    color: #fff9eb;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 {GLASS.maroon}, stop:1 {GLASS.maroon_dark});
    border: 1px solid rgba(255, 255, 255, 0.45);
    border-radius: 11px;
    padding: 4px 10px;
    font-size: 10.5px;
    font-weight: 720;
    letter-spacing: 0.6px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#brandMark {{
    background: transparent;
    border: none;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#statusChip {{
    background: rgba(242, 236, 237, 0.92);
    border: 1px solid rgba(73, 59, 62, 0.24);
    border-radius: 11px;
    padding: 4px 11px;
    color: #493b3e;
    font-size: 11px;
    font-weight: 700;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#statusChip[status="ready"] {{
    color: #14532d;
    background: rgba(220, 252, 231, 0.92);
    border-color: rgba(21, 128, 61, 0.42);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#statusChip[status="active"] {{
    color: #713f12;
    background: rgba(254, 249, 195, 0.94);
    border-color: rgba(202, 138, 4, 0.48);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#statusChip[status="warning"] {{
    color: #7c2d12;
    background: rgba(255, 237, 213, 0.94);
    border-color: rgba(180, 83, 9, 0.48);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#statusChip[status="error"] {{
    color: #7f1d1d;
    background: rgba(254, 226, 226, 0.94);
    border-color: rgba(185, 28, 28, 0.50);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#viewerToolbar {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.88), stop:1 rgba(255, 250, 247, 0.74));
    border: 1px solid rgba(122, 2, 25, 0.16);
    border-radius: 13px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost {{
    background: transparent;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost::separator {{
    background: transparent;
    width: 8px;
    height: 8px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost::separator:hover {{
    background: rgba(122, 2, 25, 0.22);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost QDockWidget {{
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#dockTitleBar {{
    background: #ffffff;
    border: 1px solid #dfe2e7;
    border-bottom: none;
    border-top-left-radius: 9px;
    border-top-right-radius: 9px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#dockTitleBar QLabel#dockTitleLabel {{
    background: transparent;
    color: {GLASS.maroon_dark};
    font-size: 12.5px;
    font-weight: 640;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#dockTitleBar QToolButton#dockTitleBtn {{
    background: transparent;
    border: none;
    border-radius: 5px;
    padding: 2px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#dockTitleBar QToolButton#dockTitleBtn:hover {{
    background: #eef0f3;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QFrame#dockBody {{
    background: #ffffff;
    border: 1px solid #dfe2e7;
    border-top: none;
    border-bottom-left-radius: 9px;
    border-bottom-right-radius: 9px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost > QTabBar {{
    background: transparent;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost > QTabBar::tab {{
    background: transparent;
    color: #6b7280;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 5px 12px;
    font-size: 12px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost > QTabBar::tab:selected {{
    color: {GLASS.maroon_dark};
    border-bottom: 2px solid {GLASS.maroon};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QMainWindow#viewerDockHost > QTabBar::tab:hover {{
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#plotLegend,
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#stepReadout {{
    color: #374151;
    font-size: 11.5px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QToolButton#viewButton {{
    background: #ffffff;
    border: 1px solid #d0d4da;
    border-radius: 7px;
    padding: 4px 9px;
    color: #374151;
    font-size: 11.5px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QToolButton#viewButton:hover {{
    border-color: {GLASS.maroon};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QToolButton#viewButton:checked {{
    background: {GLASS.maroon};
    border-color: {GLASS.maroon_dark};
    color: #ffffff;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QToolButton#viewButton::menu-indicator {{
    image: none;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QSlider::groove:horizontal {{
    height: 4px;
    border-radius: 2px;
    background: #d0d4da;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QSlider::sub-page:horizontal {{
    border-radius: 2px;
    background: {GLASS.maroon};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QSlider::handle:horizontal {{
    width: 13px;
    margin: -5px 0;
    border-radius: 6px;
    background: {GLASS.maroon};
    border: 1px solid #ffffff;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#sectionTitle {{
    color: {GLASS.maroon_dark};
    font-size: 12.5px;
    font-weight: 760;
    letter-spacing: 0.2px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#cardNote {{
    color: {GLASS.muted};
    font-size: 11px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#fieldLabel {{
    color: #4a3b3e;
    font-size: 11px;
    font-weight: 640;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#metaBadge {{
    background: rgba(122, 2, 25, 0.08);
    border: 1px solid rgba(122, 2, 25, 0.18);
    border-radius: 8px;
    padding: 2px 8px;
    color: {GLASS.maroon_dark};
    font-size: 10.5px;
    font-weight: 700;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#sourceTitle {{
    color: {GLASS.ink};
    font-size: 11.5px;
    font-weight: 620;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#metaDetail {{
    color: {GLASS.muted};
    font-size: 11px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#fitReadout {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.98), stop:1 rgba(253, 248, 244, 0.92));
    border: 1px solid rgba(122, 2, 25, 0.18);
    border-left: 3px solid {GLASS.teal};
    border-top-left-radius: 4px;
    border-bottom-left-radius: 4px;
    border-top-right-radius: 9px;
    border-bottom-right-radius: 9px;
    padding: 7px 9px;
    color: {GLASS.ink};
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 11px;
    font-weight: 640;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#suggestionTitle {{
    background: rgba(253, 181, 21, 0.22);
    border: 1px solid rgba(180, 120, 10, 0.35);
    border-left: 3px solid {GLASS.maroon};
    border-radius: 8px;
    padding: 6px 9px;
    color: {GLASS.maroon_dark};
    font-size: 12px;
    font-weight: 720;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#watchPill {{
    background: rgba(242, 236, 237, 0.88);
    border: 1px solid rgba(73, 59, 62, 0.22);
    border-radius: 9px;
    padding: 3px 9px;
    color: #5b4c50;
    font-size: 11px;
    font-weight: 640;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#watchPill[state="watching"] {{
    background: rgba(254, 249, 195, 0.90);
    border-color: rgba(202, 138, 4, 0.45);
    color: #713f12;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#watchPill[state="reloaded"] {{
    background: rgba(220, 252, 231, 0.90);
    border-color: rgba(21, 128, 61, 0.40);
    color: #14532d;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QLabel#watchPill[state="error"] {{
    background: rgba(254, 226, 226, 0.92);
    border-color: rgba(185, 28, 28, 0.45);
    color: #7f1d1d;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton {{
    min-height: 20px;
    padding: 4px 12px;
    border-radius: 9px;
    font-size: 11.5px;
    font-weight: 600;
    color: {GLASS.ink};
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.96), stop:1 rgba(250, 244, 241, 0.84));
    border: 1px solid rgba(122, 2, 25, 0.26);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton:hover {{
    background: #ffffff;
    border-color: rgba(122, 2, 25, 0.50);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton:pressed {{
    background: rgba(242, 228, 224, 0.96);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton:focus {{
    border: 2px solid {GLASS.maroon};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton#accent {{
    color: #fff9eb;
    font-weight: 700;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 {GLASS.maroon}, stop:1 {GLASS.maroon_dark});
    border: 1px solid rgba(76, 0, 16, 0.80);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton#accent:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #940422, stop:1 #5d0013);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton#accent:focus {{
    border: 2px solid {GLASS.gold};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton#secondaryTint {{
    color: {GLASS.maroon_dark};
    background: rgba(253, 181, 21, 0.26);
    border: 1px solid rgba(180, 120, 10, 0.50);
    font-weight: 660;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QPushButton#secondaryTint:hover {{
    background: rgba(253, 181, 21, 0.40);
    border-color: rgba(140, 88, 6, 0.65);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QComboBox {{
    min-height: 20px;
    padding: 3px 32px 3px 9px;
    border-radius: 9px;
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid rgba(122, 2, 25, 0.24);
    color: {GLASS.ink};
    font-size: 11.5px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QComboBox:focus {{
    border: 2px solid {GLASS.maroon};
    background: #ffffff;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    margin: 2px;
    border: none;
    border-radius: 7px;
    background: rgba(122, 2, 25, 0.10);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QComboBox::drop-down:hover {{
    background: rgba(122, 2, 25, 0.20);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QCheckBox {{
    spacing: 6px;
    color: {GLASS.ink};
    font-size: 11.5px;
    font-weight: 560;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    background: #ffffff;
    border: 1px solid rgba(122, 2, 25, 0.45);
    border-radius: 4px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QCheckBox::indicator:checked {{
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.55, fx:0.5, fy:0.5,
        stop:0 #FFFDF9, stop:0.38 #FFFDF9, stop:0.46 {GLASS.maroon}, stop:1 {GLASS.maroon_dark});
    border: 1px solid {GLASS.maroon_dark};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QListWidget {{
    background: {_PLOT_BG};
    border: 1px solid rgba(122, 2, 25, 0.16);
    border-radius: 10px;
    padding: 4px;
    outline: none;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QListWidget::item {{
    padding: 5px 8px;
    border-radius: 6px;
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QListWidget::item:hover {{
    background: rgba(122, 2, 25, 0.07);
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QListWidget::item:selected {{
    background: rgba(122, 2, 25, 0.14);
    color: {GLASS.maroon_dark};
    font-weight: 700;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QTextBrowser {{
    background: {_PLOT_BG};
    border: 1px solid rgba(122, 2, 25, 0.15);
    border-radius: 10px;
    padding: 6px 8px;
    color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QTableWidget {{
    background: {_PLOT_BG};
    alternate-background-color: #FAF3EE;
    border: 1px solid rgba(122, 2, 25, 0.15);
    border-radius: 10px;
    gridline-color: rgba(122, 2, 25, 0.08);
    selection-background-color: rgba(122, 2, 25, 0.11);
    selection-color: {GLASS.ink};
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QHeaderView::section {{
    background: #F5ECE9;
    color: {GLASS.maroon_dark};
    padding: 6px 8px;
    border: none;
    border-right: 1px solid rgba(122, 2, 25, 0.09);
    border-bottom: 1px solid rgba(122, 2, 25, 0.20);
    font-weight: 700;
    font-size: 11px;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QSplitter::handle {{
    background: transparent;
}}
QMainWindow#dataViewerWindow QWidget#glassBackdrop QSplitter::handle:hover {{
    background: rgba(122, 2, 25, 0.18);
    border-radius: 3px;
}}
"""


# ── Demo data ────────────────────────────────────────────────────────────────
def _synthetic_dataset() -> ViewerDataset:
    """Generate a synthetic AF dataset for demo use."""
    rng = np.random.default_rng(7)
    nrm = np.array([0.850, 0.450, -0.120], dtype=float)
    steps_mT = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100]
    decay = 0.74
    steps: list[MeasurementStep] = []
    vec = nrm.copy()
    for mT in steps_mT:
        noise = rng.normal(0, 0.004, 3)
        sample = vec + noise
        moment = float(np.linalg.norm(sample))
        dec = math.degrees(math.atan2(float(sample[1]), float(sample[0]))) % 360.0
        inc = math.degrees(math.asin(float(-sample[2]) / max(moment, 1e-15)))
        steps.append(
            MeasurementStep(
                demag_label="NRM" if mT == 0 else f"AF{mT}",
                gdec=dec,
                ginc=inc,
                sdec=dec,
                sinc=inc,
                moment=moment,
                error_angle=max(1.0, mT / 12 if mT else 1.0),
                crdec=dec,
                crinc=inc,
                sdx=float(sample[0]),
                sdy=float(sample[1]),
                sdz=float(sample[2]),
            )
        )
        vec = vec * decay
    specimen = ViewerSpecimen(
        name="DEMO_AF01",
        meta=SpecimenMeta(name="DEMO_AF01", comment="Synthetic AF demo specimen"),
        steps=steps,
        experiment_type="AF",
        source_kind="demo",
        source_path=None,
    )
    return ViewerDataset(source_kind="demo", source_path=None, specimens=[specimen])


# ── Geometry helpers ──────────────────────────────────────────────────────────
def _vector_headers_for_coordinate_system(coordinate_system: str) -> tuple[str, str, str]:
    if coordinate_system == "specimen":
        return ("X", "Y", "Z")  # +Z points down the core, as in the CIT files
    return ("North", "East", "Up")


def _has_paleointensity_data(specimen: ViewerSpecimen | None) -> bool:
    return bool(specimen and specimen.paleointensity_points)


class SusceptibilityWidget(QtWidgets.QWidget):
    """Review readings in RMG order or by a single demagnetization unit."""

    def __init__(self) -> None:
        super().__init__()
        self._specimen: ViewerSpecimen | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        axis_row = QtWidgets.QHBoxLayout()
        axis_row.setContentsMargins(0, 0, 0, 0)
        axis_row.setSpacing(8)
        axis_lbl = QtWidgets.QLabel("Horizontal axis")
        axis_lbl.setObjectName("fieldLabel")
        self._axis = ContentComboBox()
        self._axis.setAccessibleName("Susceptibility horizontal axis")
        self._axis.setToolTip("Choose measurement order, AF levels as stored in the RMG, or treatment temperature.")
        self._axis.currentIndexChanged.connect(self._refresh)
        axis_row.addWidget(axis_lbl)
        axis_row.addWidget(self._axis)
        axis_row.addStretch()
        layout.addLayout(axis_row)
        if _HAS_PG:
            plot_frame = QtWidgets.QFrame()
            plot_frame.setObjectName("plotContainer")
            plot_layout = QtWidgets.QVBoxLayout(plot_frame)
            plot_layout.setContentsMargins(4, 4, 4, 4)
            self._plot = pg.PlotWidget(background=_PLOT_BG)
            self._plot.setAccessibleName("RMG moment susceptibility plot")
            _style_viewer_plot(self._plot, y_label="Moment susceptibility (emu/Oe)")
            self._plot.setMenuEnabled(False)
            self._dots = pg.ScatterPlotItem(
                size=8, brush=pg.mkBrush(GLASS.maroon), pen=pg.mkPen(GLASS.maroon),
                hoverable=True, tip=self._reading_tip,
            )
            self._plot.addItem(self._dots)
            plot_layout.addWidget(self._plot)
            layout.addWidget(plot_frame, 1)
        else:
            self._table = QtWidgets.QTableWidget(0, 3)
            self._table.setAccessibleName("RMG moment susceptibility readings")
            self._table.setHorizontalHeaderLabels(["RMG step", "Treatment", "Susceptibility (emu/Oe)"])
            self._table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            self._table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            layout.addWidget(self._table, 1)

    def set_specimen(self, specimen: ViewerSpecimen | None) -> None:
        if specimen is self._specimen:
            return
        self._specimen = specimen
        previous_axis = self._axis.currentData()
        points = specimen.susceptibility_points if specimen else []
        level_kinds = {point.level_kind for point in points if point.level is not None}
        with QtCore.QSignalBlocker(self._axis):
            self._axis.clear()
            self._axis.addItem("Step (RMG order)", "")
            if "af" in level_kinds:
                self._axis.addItem("Recorded AF level", "af")
            if "thermal" in level_kinds:
                self._axis.addItem("Temperature (°C)", "thermal")
            self._axis.setCurrentIndex(max(0, self._axis.findData(previous_axis)))
        self._axis.setEnabled(self._axis.count() > 1)
        self._refresh()

    @staticmethod
    def _reading_tip(*, x: float, y: float, data: str) -> str:
        return f"<span>{escape(data)}<br>{y:.7g} emu/Oe</span>"

    @staticmethod
    def _treatment_description(point: SusceptibilityPoint) -> str:
        if point.level is None:
            return point.treatment
        unit = " °C" if point.level_kind == "thermal" else ""
        return f"{point.treatment} {point.level:g}{unit}"

    def _refresh(self) -> None:
        level_kind = self._axis.currentData()
        points = self._specimen.susceptibility_points if self._specimen else []
        if level_kind:
            points = [point for point in points if point.level is not None and point.level_kind == level_kind]
        if _HAS_PG:
            self._plot.setLabel("bottom", self._axis.currentText())
            self._dots.setData(
                x=[point.level if level_kind else point.rmg_step for point in points],
                y=[point.susceptibility for point in points],
                data=[f"RMG step {point.rmg_step} · {self._treatment_description(point)}" for point in points],
            )
        else:
            self._table.setRowCount(len(points))
            for row, point in enumerate(points):
                values = (str(point.rmg_step), self._treatment_description(point), f"{point.susceptibility:.7g}")
                for column, value in enumerate(values):
                    self._table.setItem(row, column, QtWidgets.QTableWidgetItem(value))


class PaleointensityWidget(QtWidgets.QWidget):
    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._summary = QtWidgets.QLabel("Load an IZZI specimen to view the Arai-style plot.")
        self._summary.setObjectName("cardNote")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)

        if _HAS_PG:
            pg.setConfigOptions(antialias=True, background="#ffffff", foreground="#1f2937")
            plot_frame = QtWidgets.QFrame()
            plot_frame.setObjectName("plotContainer")
            plot_layout = QtWidgets.QVBoxLayout(plot_frame)
            plot_layout.setContentsMargins(4, 4, 4, 4)
            self._plot = pg.PlotWidget()
            self._plot.setAccessibleName("Paleointensity Arai plot")
            _style_viewer_plot(self._plot, x_label="pTRM gained / NRM", y_label="NRM remaining / NRM")
            self._plot.setMenuEnabled(False)
            self._zf_curve = self._plot.plot(
                [], [], pen=pg.mkPen(GLASS.ink, width=1.6), symbol="o",
                symbolBrush=pg.mkBrush(GLASS.ink), symbolPen=pg.mkPen(GLASS.ink), name="ZF/IF path",
            )
            self._ptrm_curve = self._plot.plot(
                [], [], pen=None, symbol="t", symbolSize=10,
                symbolBrush=pg.mkBrush(GLASS.teal), symbolPen=pg.mkPen(GLASS.teal), name="pTRM checks",
            )
            self._fit_line = self._plot.plot(
                [], [], pen=pg.mkPen(GLASS.maroon, width=2, style=QtCore.Qt.DashLine), name="Linear fit",
            )
            plot_layout.addWidget(self._plot)
            layout.addWidget(plot_frame, 1)
        else:
            self._plot = None
            label = QtWidgets.QLabel("pyqtgraph not installed")
            label.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(label, 1)

    def set_specimen(self, specimen: ViewerSpecimen | None) -> None:
        if self._plot is None:
            return
        if not specimen or not specimen.paleointensity_points:
            self._summary.setText("No IZZI/Thellier sequence was detected for the current specimen.")
            self._zf_curve.setData([], [])
            self._ptrm_curve.setData([], [])
            self._fit_line.setData([], [])
            return
        summary = summarize_paleointensity(specimen.paleointensity_points)
        zf_if = [point for point in specimen.paleointensity_points if point.step_kind in {"ZF", "IF"}]
        ptrm = [point for point in specimen.paleointensity_points if point.step_kind == "PTRM"]
        self._zf_curve.setData([point.ptrm_gained for point in zf_if], [point.nrm_remaining for point in zf_if])
        self._ptrm_curve.setData([point.ptrm_gained for point in ptrm], [point.nrm_remaining for point in ptrm])
        if summary.slope is not None and summary.intercept is not None:
            xs = np.array([point.ptrm_gained for point in zf_if], dtype=float)
            lo = float(xs.min()) if xs.size else 0.0
            hi = float(xs.max()) if xs.size else 1.0
            if math.isclose(lo, hi):
                hi = lo + 1.0
            span = np.array([lo, hi])
            self._fit_line.setData(span, summary.slope * span + summary.intercept)
            temp_span = ""
            if summary.temperature_span is not None:
                temp_span = f" across {summary.temperature_span[0]:.0f}-{summary.temperature_span[1]:.0f} C"
            self._summary.setText(
                f"Arai fit slope {summary.slope:.2f} from {summary.point_count} points{temp_span}. Use this as a quick trend check, not a full paleointensity solution."
            )
        else:
            self._fit_line.setData([], [])
            self._summary.setText("There are not enough ZF/IF points yet to draw a paleointensity trend.")


# ── Data table widget ─────────────────────────────────────────────────────────
class DataTableWidget(QtWidgets.QTableWidget):
    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(0, 8)
        self.setAccessibleName("Measurement table")
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.verticalHeader().setVisible(False)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setSortingEnabled(False)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.verticalHeader().setDefaultSectionSize(25)
        self._numeric_font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self._numeric_font.setPointSize(max(9, self._numeric_font.pointSize()))
        self._apply_headers("specimen")

    def _apply_headers(self, coordinate_system: str, specimen: ViewerSpecimen | None = None) -> None:
        vector_headers = _vector_headers_for_coordinate_system(coordinate_system)
        magnitude = specimen.magnitude_label if specimen else "Recorded magnitude"
        labels = ["Step", *vector_headers, "Inc (°)", "Dec (°)", magnitude.replace("Recorded magnitude", "Magnitude"), "CSD (°)"]
        self.setHorizontalHeaderLabels(labels)
        for col in range(len(labels)):
            header_item = self.horizontalHeaderItem(col)
            if header_item is not None:
                header_item.setTextAlignment(
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
                    if col > 0 else QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter
                )

    def set_specimen(self, specimen: ViewerSpecimen | None, coordinate_system: str) -> None:
        with QtCore.QSignalBlocker(self):
            self._fill(specimen, coordinate_system)

    def _fill(self, specimen: ViewerSpecimen | None, coordinate_system: str) -> None:
        self.setRowCount(0)
        self._apply_headers(coordinate_system, specimen)
        if not specimen:
            return
        for step in specimen.steps:
            row = self.rowCount()
            self.insertRow(row)
            vector = vector_for_step(step, coordinate_system)
            dec, inc = direction_of(vector)
            vertical = -vector[2] if coordinate_system == "specimen" else vector[2]
            for col, val in enumerate([
                step.demag_label,
                f"{vector[0]:.3e}",
                f"{vector[1]:.3e}",
                f"{vertical:.3e}",
                f"{inc:.1f}",
                f"{dec:.1f}",
                f"{step.moment:.3e}",
                f"{step.error_angle:.1f}",
            ]):
                item = QtWidgets.QTableWidgetItem(val)
                item.setTextAlignment(
                    QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
                    if col > 0 else QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter
                )
                if col > 0:
                    item.setFont(self._numeric_font)
                self.setItem(row, col, item)
        self.resizeColumnsToContents()
        self.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        for col in range(1, self.columnCount()):
            self.horizontalHeader().setSectionResizeMode(
                col, QtWidgets.QHeaderView.ResizeToContents if col == 6 else QtWidgets.QHeaderView.Stretch)


# ── Main window ───────────────────────────────────────────────────────────────
class _ReviewContent(QtWidgets.QWidget):
    def heightForWidth(self, width: int) -> int:
        # Scroll when the wrapped controls and panels need extra height.
        layout = self.layout()
        return layout.minimumHeightForWidth(width) if layout is not None else super().heightForWidth(width)


class ZijderveldWindow(QtWidgets.QMainWindow):
    """Main application window for RapidPy DataViewer."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("dataViewerWindow")
        self.setWindowTitle("RapidPy DataViewer — RAPID")
        self.resize(1380, 860)
        self._compact_layout = False
        self._resizing_layout = False
        self._shown = False
        self._size_timer = QtCore.QTimer(self)  # owned by the window, so it stops with it
        self._size_timer.setSingleShot(True)
        self._size_timer.setInterval(0)
        self._size_timer.timeout.connect(self._size_panels)
        self._panel_sizes: list[tuple[list, list[int], QtCore.Qt.Orientation]] = []
        self._wide_state: QtCore.QByteArray | None = None
        self._settings: QtCore.QSettings | None = None
        self._selected_step: int | None = None
        self._dataset: ViewerDataset | None = None
        self._current_specimen: ViewerSpecimen | None = None
        self._recent_step_count = 0
        self._load_request: tuple[Callable[[Path], ViewerDataset], Path] | None = None
        self._loaded_dataset_name = ""
        self._watcher = QtCore.QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._schedule_watched_reload)
        self._watcher.directoryChanged.connect(self._schedule_watched_reload)
        self._reload_timer = QtCore.QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.setInterval(800)
        self._reload_timer.timeout.connect(self._reload_watched_source)
        self._build_ui()
        self._build_menu()
        self._load_demo()

    # ── UI ─────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        root = _ReviewContent()
        vl = QtWidgets.QVBoxLayout(root)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(10)

        self._toolbar = self._build_toolbar()
        vl.addWidget(self._toolbar)

        # Dataset
        self._experiment_badge = QtWidgets.QLabel("AF")
        self._experiment_badge.setObjectName("metaBadge")
        self._source_lbl = QtWidgets.QLabel("Demo dataset")
        self._source_lbl.setObjectName("sourceTitle")
        self._source_lbl.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._experiment_lbl = QtWidgets.QLabel("Experiment type: AF")
        self._experiment_lbl.setObjectName("metaDetail")
        self._step_count_lbl = QtWidgets.QLabel("Steps: 0")
        self._step_count_lbl.setObjectName("metaDetail")
        self._fit_summary = QtWidgets.QLabel("Fit summary will appear here once a specimen is loaded.")
        self._fit_summary.setObjectName("fitReadout")
        self._fit_summary.setAccessibleName("PCA fit summary")
        for widget in (self._source_lbl, self._experiment_lbl, self._step_count_lbl, self._fit_summary):
            widget.setWordWrap(True)

        self._specimen_count_badge = QtWidgets.QLabel("0")
        self._specimen_count_badge.setObjectName("metaBadge")
        self._specimen_list = QtWidgets.QListWidget()
        self._specimen_list.setMinimumHeight(56)
        self._specimen_list.setAccessibleName("Specimen list")
        self._specimen_list.currentRowChanged.connect(self._change_specimen)

        self._suggestion_title = QtWidgets.QLabel("No suggestion yet")
        self._suggestion_title.setObjectName("suggestionTitle")
        self._suggestion_title.setWordWrap(True)
        self._suggestion_text = QtWidgets.QTextBrowser()
        self._suggestion_text.setAccessibleName("Next-step interpretation guidance")
        self._suggestion_text.setOpenExternalLinks(True)
        self._suggestion_text.document().setDefaultStyleSheet(
            f"body {{ color: {GLASS.ink}; font-size: 11px; }} "
            f"b {{ color: {GLASS.maroon_dark}; }} "
            "p { margin: 0 0 5px 0; } "
            "ul { margin: 2px 0 0 0; padding-left: 16px; } "
            "li { margin-bottom: 2px; }"
        )

        self._zij = ZijderveldWidget()
        self._vector3d = Vector3DWidget()
        self._susceptibility_widget = SusceptibilityWidget()

        self._stereo = StereonetWidget()
        self._show_csd = QtWidgets.QCheckBox("CSD contours")
        self._show_csd.setAccessibleName("Show stereonet CSD contours")
        self._show_csd.setToolTip("Show recorded circular standard deviation. Solid is lower hemisphere, dashed is upper.")
        self._show_csd.toggled.connect(self._stereo.set_show_csd)

        self._int_widget = IntensityWidget()
        self._pint_widget = PaleointensityWidget()

        self._table = DataTableWidget()
        self._table.itemSelectionChanged.connect(self._select_table_step)
        self._table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._show_table_menu)
        for plot in (self._zij, self._vector3d, self._stereo, self._int_widget):
            plot.step_selected.connect(self._select_step)
            plot.step_hovered.connect(self._hover_step)
            plot.menu.fit_edge.connect(self._set_fit_edge)

        self._docks_host = create_dock_host("viewerDockHost")
        self._docks = {
            key: self._make_panel(key, title, widgets, extras)
            for key, title, widgets, extras in (
                ("dataset", "Dataset", (self._source_lbl, self._experiment_lbl, self._step_count_lbl,
                                        self._fit_summary, None), (self._experiment_badge,)),
                ("specimens", "Specimens", (self._specimen_list,), (self._specimen_count_badge,)),
                ("hint", "Next step", (self._suggestion_title, self._suggestion_text), ()),
                ("zijderveld", "Zijderveld", (self._zij,), ()),
                ("3d", "3D view", (self._vector3d,), ()),
                ("susceptibility", "Susceptibility", (self._susceptibility_widget,), ()),
                ("net", "Equal area", (self._stereo,), (self._show_csd,)),
                ("decay", "Intensity", (self._int_widget,), ()),
                ("arai", "Paleointensity (Arai)", (self._pint_widget,), ()),
                ("table", "Measurements", (self._table,), ()),
            )
        }
        # These two appear with data that fills them.
        self._available = {"susceptibility": False, "arai": False}
        self._arrange("standard")
        vl.addWidget(self._docks_host, 1)

        self._body = QtWidgets.QScrollArea()
        self._body.setAccessibleName("Data Review content")
        self._body.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._body.setWidgetResizable(True)
        self._body.setWidget(root)

        self.setMinimumSize(640, 480)
        self._header = install_glass_shell(
            self,
            self._body,
            title="Data Review",
            subtitle="Live demagnetization plots, stereonet projection, PCA fit & next-step guidance",
            badge="DATA REVIEW",
            margins=8,
        )
        header_layout = self._header.layout()
        if isinstance(header_layout, QtWidgets.QHBoxLayout):
            header_layout.setContentsMargins(14, 7, 12, 7)
            icon = load_app_icon(_ICON_NAME, _viewer_assets_dir())
            if not icon.isNull():
                brand = QtWidgets.QLabel()
                brand.setObjectName("brandMark")
                brand.setPixmap(icon.pixmap(34, 34))
                brand.setFixedSize(34, 34)
                header_layout.insertWidget(0, brand, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self._status_meta = QtWidgets.QLabel("")
        self._status_meta.setObjectName("statusBarMeta")
        self.statusBar().addPermanentWidget(self._status_meta)
        self.statusBar().showMessage("Open a CIT specimen, a sample index, or a MagIC directory.")
        self.setStyleSheet(DATA_VIEWER_GLASS_QSS)

    def _make_panel(self, key: str, title: str, widgets, extras) -> QtWidgets.QDockWidget:
        body = QtWidgets.QFrame()
        body.setObjectName("dockBody")
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(10, 6, 10, 10)
        layout.setSpacing(6)
        for widget in widgets:
            if widget is None:
                layout.addStretch(1)
            else:
                stretches = widget.sizePolicy().verticalPolicy() == QtWidgets.QSizePolicy.Policy.Expanding
                layout.addWidget(widget, 1 if stretches or len(widgets) == 1 else 0)
        return make_dock_widget(title, f"viewer_{key}", body, self._docks_host, icon_color="#6b7280",
                                grip_color="#b6bbc4", extra_title_widgets=extras, uppercase=False)

    def _arrange(self, name: str) -> None:
        """Put every panel in one of the built-in layouts."""
        host, docks = self._docks_host, self._docks
        right, below = QtCore.Qt.Orientation.Horizontal, QtCore.Qt.Orientation.Vertical
        for dock in docks.values():
            dock.setFloating(False)
            host.removeDockWidget(dock)
        self._panel_sizes = []
        hidden: tuple[str, ...] = ()
        first = {"stacked": "zijderveld", "plots": "zijderveld", "compare": "zijderveld"}.get(name, "dataset")
        host.addDockWidget(QtCore.Qt.DockWidgetArea.TopDockWidgetArea, docks[first])

        def split(*moves) -> None:
            for anchor, panel, direction in moves:
                host.splitDockWidget(docks[anchor], docks[panel], direction)

        def tabs(*groups) -> None:
            for anchor, panel in groups:
                host.tabifyDockWidget(docks[anchor], docks[panel])

        def sizes(direction, **panels) -> None:
            self._panel_sizes.append(([docks[key.strip("_")] for key in panels], list(panels.values()), direction))

        for dock in docks.values():
            dock.show()
        if name == "stacked":
            split(("zijderveld", "net", below), ("net", "decay", below), ("decay", "table", below),
                  ("table", "specimens", below), ("specimens", "dataset", below), ("dataset", "hint", below))
            tabs(("zijderveld", "3d"), ("3d", "susceptibility"), ("decay", "arai"))
            sizes(below, zijderveld=420, net=330, decay=250, table=230, specimens=130, dataset=190, hint=210)
        elif name == "compare":
            split(("zijderveld", "net", below), ("zijderveld", "3d", right), ("net", "decay", right),
                  ("decay", "table", right), ("table", "specimens", right))
            tabs(("3d", "susceptibility"), ("decay", "arai"), ("specimens", "dataset"), ("dataset", "hint"))
            sizes(below, zijderveld=430, net=260)
            sizes(right, zijderveld=690, _3d=690)
            sizes(right, net=270, decay=300, table=585, specimens=250)
        elif name == "plots":
            hidden = ("dataset", "specimens", "hint", "table")
            split(("zijderveld", "decay", below), ("zijderveld", "3d", right), ("decay", "net", right))
            tabs(("3d", "susceptibility"), ("decay", "arai"))
            for key in hidden:
                host.addDockWidget(QtCore.Qt.DockWidgetArea.TopDockWidgetArea, docks[key])
                docks[key].hide()
            sizes(below, zijderveld=400, decay=290)
        else:
            split(("dataset", "zijderveld", right), ("zijderveld", "net", right), ("dataset", "specimens", below),
                  ("specimens", "hint", below), ("zijderveld", "table", below), ("net", "decay", below))
            tabs(("zijderveld", "3d"), ("3d", "susceptibility"), ("decay", "arai"))
            sizes(right, dataset=250, zijderveld=710, net=400)
            sizes(below, dataset=200, specimens=170, hint=300)
            sizes(below, zijderveld=480, table=190)
            sizes(below, net=390, decay=280)
        # A stack needs room for each panel, so the page scrolls instead of squeezing them.
        host.setMinimumHeight(1760 if name == "stacked" else 0)
        self._show_available()
        docks["zijderveld"].raise_()
        docks["decay"].raise_()
        if "specimens" not in hidden:
            docks["specimens"].raise_()
        self._size_panels()
        self._size_timer.start()  # again once Qt has placed them

    def _size_panels(self) -> None:
        self._tidy_tabs()
        for docks, sizes, direction in self._panel_sizes:
            self._docks_host.resizeDocks(docks, sizes, direction)

    def _tidy_tabs(self) -> None:
        for bar in self._docks_host.findChildren(QtWidgets.QTabBar, options=QtCore.Qt.FindChildOption.FindDirectChildrenOnly):
            bar.setElideMode(QtCore.Qt.TextElideMode.ElideNone)
            bar.setExpanding(False)
            bar.setDrawBase(False)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if not self._shown:
            self._shown = True
            self._size_timer.start()

    def _show_available(self) -> None:
        for key, ready in self._available.items():
            self._docks[key].toggleViewAction().setEnabled(ready)
            if not ready:
                self._docks[key].hide()

    def _set_available(self, key: str, ready: bool) -> None:
        """Show a panel when its data arrives, and leave it as the operator set it after that."""
        if self._available[key] == ready:
            return
        self._available[key] = ready
        self._docks[key].toggleViewAction().setEnabled(ready)
        self._docks[key].setVisible(ready)

    def restore_layout(self, settings: QtCore.QSettings) -> None:
        """Open with the panels as they were left, and remember them when the window closes."""
        self._settings = settings
        geometry, state = settings.value("window/geometry"), settings.value("panels/state")
        if isinstance(geometry, QtCore.QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)
        if isinstance(state, QtCore.QByteArray) and not state.isEmpty():
            if self._docks_host.restoreState(state, _LAYOUT_VERSION):
                self._panel_sizes = []
                self._tidy_tabs()
                self._show_available()
            else:
                self._arrange("standard")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._settings is not None:
            state = self._wide_state if self._compact_layout else self._docks_host.saveState(_LAYOUT_VERSION)
            self._settings.setValue("panels/state", state)
            self._settings.setValue("window/geometry", self.saveGeometry())
            self._settings.sync()
        for dock in self._docks.values():
            if dock.isFloating():
                dock.close()
        super().closeEvent(event)

    def _hover_step(self, index: int | None) -> None:
        for plot in (self._zij, self._vector3d, self._stereo, self._int_widget):
            plot.hover_step(index)

    def _set_fit_edge(self, index: int, edge: str) -> None:
        (self._fit_start if edge == "start" else self._fit_end).setCurrentIndex(index)

    def _show_table_menu(self, position: QtCore.QPoint) -> None:
        item = self._table.itemAt(position)
        if item is None:
            return
        menu, row, label = QtWidgets.QMenu(self), item.row(), self._table.item(item.row(), 0).text()
        menu.addAction(f"Start the fit at {label}", lambda: self._set_fit_edge(row, "start"))
        menu.addAction(f"End the fit at {label}", lambda: self._set_fit_edge(row, "end"))
        menu.popup(self._table.viewport().mapToGlobal(position))

    def _build_toolbar(self) -> QtWidgets.QFrame:
        toolbar = QtWidgets.QFrame()
        toolbar.setObjectName("viewerToolbar")
        apply_glass_shadow(toolbar, blur=20, offset_y=4, alpha=20)
        controls = FlowLayout(toolbar, margin=7, h_spacing=9, v_spacing=5)

        self._open_file_btn = QtWidgets.QPushButton("Open File…")
        self._open_file_btn.setObjectName("accent")
        self._open_file_btn.setAccessibleName("Open data file")
        self._open_file_btn.clicked.connect(self._open_file)

        self._open_magic_btn = QtWidgets.QPushButton("Open MagIC…")
        self._open_magic_btn.setObjectName("secondaryTint")
        self._open_magic_btn.setAccessibleName("Open MagIC directory")
        self._open_magic_btn.clicked.connect(self._open_directory)

        self._load_demo_btn = QtWidgets.QPushButton("Load Demo")
        self._load_demo_btn.setAccessibleName("Load demo dataset")
        self._load_demo_btn.clicked.connect(self._load_demo)
        controls.addWidget(control_group(self._open_file_btn, self._open_magic_btn, self._load_demo_btn))

        self._coord_combo = ContentComboBox()
        self._coord_combo.setAccessibleName("Coordinate system")
        self._coord_combo.addItem("Specimen", "specimen")
        self._coord_combo.addItem("Geographic", "geographic")
        self._coord_combo.addItem("Tilt-corrected", "tilt-corrected")
        self._coord_combo.currentIndexChanged.connect(self._update_all)
        controls.addWidget(control_group(_field_label("Frame"), self._coord_combo))

        self._scale_csd = QtWidgets.QCheckBox("Scale by CSD")
        self._scale_csd.setAccessibleName("Scale point size by circular standard deviation")
        self._scale_csd.setToolTip("Scale point size by circular standard deviation.")
        self._scale_csd.toggled.connect(self._update_all)
        controls.addWidget(control_group(self._scale_csd))

        self._fit_start = ContentComboBox()
        self._fit_end = ContentComboBox()
        for combo, name in ((self._fit_start, "Fit start"), (self._fit_end, "Fit end")):
            combo.setAccessibleName(name)
            combo.currentTextChanged.connect(combo.setToolTip)
            combo.currentIndexChanged.connect(self._handle_fit_range_change)
        controls.addWidget(control_group(_field_label("Fit from"), self._fit_start))
        controls.addWidget(control_group(_field_label("Fit to"), self._fit_end))

        self._include_origin = QtWidgets.QCheckBox("Anchor fit to origin")
        self._include_origin.setAccessibleName("Anchor PCA fit to origin")
        self._include_origin.toggled.connect(self._update_all)
        controls.addWidget(control_group(self._include_origin))

        self._auto_watch = QtWidgets.QCheckBox("Auto-watch")
        self._auto_watch.setAccessibleName("Auto-watch dataset files for updates")
        self._auto_watch.setChecked(True)
        self._auto_watch.toggled.connect(self._refresh_watch_paths)

        self._watch_lbl = QtWidgets.QLabel("Watch off")
        self._watch_lbl.setObjectName("watchPill")
        self._watch_lbl.setProperty("state", "off")
        self._watch_lbl.setAccessibleName("File watch status")
        controls.addWidget(control_group(self._auto_watch, self._watch_lbl))

        self._layout_btn = QtWidgets.QToolButton()
        self._layout_btn.setObjectName("viewButton")
        self._layout_btn.setText("Layout")
        self._layout_btn.setToolTip("Drag a panel by its title to move, stack or tab it. Drag the gaps to resize.")
        self._layout_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        controls.addWidget(control_group(self._layout_btn))
        return toolbar

    def _build_layout_menu(self, menu: QtWidgets.QMenu) -> None:
        for text, name in (("&Standard", "standard"), ("&2D and 3D side by side", "compare"), ("&Plots only", "plots"),
                           ("Single &column", "stacked")):
            menu.addAction(text, lambda name=name: self._arrange(name))
        menu.addSeparator()
        populate_panels_menu(menu.addMenu("Show &panels"), list(self._docks.values()))

    def _set_watch_state(self, text: str, state: str = "off") -> None:
        self._watch_lbl.setText(text)
        if self._watch_lbl.property("state") != state:
            self._watch_lbl.setProperty("state", state)
            style = self._watch_lbl.style()
            style.unpolish(self._watch_lbl)
            style.polish(self._watch_lbl)
        self._watch_lbl.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._resizing_layout:
            return
        compact = event.size().width() < _COMPACT_VIEW_WIDTH
        if compact == self._compact_layout:
            return
        self._resizing_layout = True
        try:
            self._compact_layout = compact
            if compact:
                self._wide_state = self._docks_host.saveState(_LAYOUT_VERSION)
                self._arrange("stacked")
            else:
                self._docks_host.setMinimumHeight(0)
                if self._wide_state is None or not self._docks_host.restoreState(self._wide_state, _LAYOUT_VERSION):
                    self._arrange("standard")
                else:
                    self._panel_sizes = []
                self._show_available()
            self._body.verticalScrollBar().setValue(0)
        finally:
            self._resizing_layout = False

    # ── Menu ───────────────────────────────────────────────────────────────
    def _build_menu(self) -> None:
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        fm.addAction("&Open File…", self._open_file)
        fm.addAction("Open CIT &Specimen…", self._open_cit_specimen)
        fm.addAction("Open &MagIC Directory…", self._open_directory)
        fm.addAction("Load &Demo Dataset", self._load_demo)
        fm.addSeparator()
        figures = fm.addMenu("Save &figure")
        for text, plot in (("&Zijderveld diagram…", self._zij), ("&3D view…", self._vector3d),
                           ("&Equal-area net…", self._stereo), ("&Intensity decay…", self._int_widget)):
            figures.addAction(text, plot.menu.save)
        fm.addSeparator()
        fm.addAction("E&xit", QtWidgets.QApplication.quit)

        view = mb.addMenu("&View")
        view.addAction("&Recent steps…", self._change_recent_steps)
        labels = view.addMenu("Step &labels")
        modes = QtGui.QActionGroup(self)
        for text, mode in (("&Endpoints", "endpoints"), ("&All steps", "all"), ("&Hidden", "hidden")):
            action = labels.addAction(text)
            modes.addAction(action)
            action.setData(mode)
            action.setCheckable(True)
            action.setChecked(mode == "endpoints")
        modes.triggered.connect(self._change_step_labels)
        view.addSeparator()
        self._build_layout_menu(view.addMenu("&Layout"))
        menu = QtWidgets.QMenu(self._layout_btn)
        self._build_layout_menu(menu)
        self._layout_btn.setMenu(menu)

        hm = mb.addMenu("&Help")
        hm.addAction("Data &Format Help", self._show_format_help)

    def _change_step_labels(self, action: QtGui.QAction) -> None:
        mode = action.data()
        self._zij.set_label_mode(mode)
        self._stereo.set_label_mode(mode)
        self._vector3d.set_label_mode(mode)

    def _change_recent_steps(self) -> None:
        count, accepted = QtWidgets.QInputDialog.getInt(
            self, "Recent treatment steps", "Latest recorded steps (0 shows all)", self._recent_step_count, 0,
        )
        if accepted and count != self._recent_step_count:
            fit_bounds = self._capture_fit_bounds()
            self._recent_step_count = count
            self._selected_step = None  # the visible rows move
            self._populate_fit_ranges(fit_bounds)
            self._update_all()

    # ── Actions ────────────────────────────────────────────────────────────
    def _load_demo(self) -> None:
        dataset = _synthetic_dataset()
        self._apply_dataset(dataset, dataset_name="Demo — synthetic AF demagnetization", load_request=None)
        self.statusBar().showMessage(f"Demo dataset loaded: {len(dataset.specimens[0].steps)} steps.")

    def _open_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open CIT specimen, SAM index, or demagnetization CSV",
            "",
            "Data files (*);;SAM indexes (*.sam);;CSV files (*.csv)",
        )
        self._open_source(path, load_input)

    def _open_cit_specimen(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open CIT specimen", "", "Specimen files (*)")
        self._open_source(path, load_cit_specimen)

    def _open_directory(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open MagIC directory or RAPID archive", "")
        self._open_source(path, load_magic_directory)

    def _open_source(self, path: str, load: Callable[[Path], ViewerDataset]) -> None:
        if not path:
            return
        try:
            source_path = Path(path)
            dataset = load(source_path)
            self._apply_dataset(dataset, dataset_name=source_path.name, load_request=(load, source_path))
            self.statusBar().showMessage(f"Loaded {source_path.name}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load Error", str(exc))

    def _apply_dataset(
        self,
        dataset: ViewerDataset,
        dataset_name: str,
        load_request: tuple[Callable[[Path], ViewerDataset], Path] | None,
        preferred_specimen: str | None = None,
        preferred_fit_bounds: FitBounds = (None, None),
    ) -> None:
        self._dataset = dataset
        self._load_request = load_request
        self._loaded_dataset_name = dataset_name
        waiting = len(dataset.missing_names)
        self._source_lbl.setText(
            f"Source: {dataset_name}\nKind: {dataset.source_kind.replace('_', ' ')}"
            + (f"\nNo data file yet: {waiting} listed" if waiting else ""))
        self._source_lbl.setToolTip(", ".join(dataset.missing_names[:40]))
        self._specimen_count_badge.setText(str(len(dataset.specimens)))
        row = -1
        with QtCore.QSignalBlocker(self._specimen_list):
            self._specimen_list.clear()
            self._specimen_list.addItems(dataset.specimen_names)
            if dataset.specimens:
                row = 0
            if preferred_specimen:
                for index, specimen in enumerate(dataset.specimens):
                    if specimen.name == preferred_specimen:
                        row = index
                        break
                else:
                    preferred_fit_bounds = (None, None)
            self._specimen_list.setCurrentRow(row)
        self._change_specimen(row, preferred_fit_bounds)
        self._refresh_watch_paths()

    def _select_step(self, index: int | None) -> None:
        """Show one visible step in every plot and in the table."""
        self._selected_step = index
        for plot in (self._zij, self._vector3d, self._stereo, self._int_widget):
            plot.select_step(index)
        with QtCore.QSignalBlocker(self._table):
            if index is None:
                self._table.clearSelection()
            elif [item.row() for item in self._table.selectionModel().selectedRows()] != [index]:
                self._table.selectRow(index)

    def _select_table_step(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if len(rows) == 1:
            self._select_step(rows[0].row())

    def _change_specimen(self, row: int, fit_bounds: FitBounds = (None, None)) -> None:
        previous = self._current_specimen.name if self._current_specimen else None
        self._current_specimen = (
            self._dataset.specimens[row] if self._dataset and 0 <= row < len(self._dataset.specimens) else None
        )
        if self._current_specimen is not None:
            frames = self._current_specimen.coordinate_frames
            preferred = self._coord_combo.currentData() if self._coord_combo.count() > 1 else None
            with QtCore.QSignalBlocker(self._coord_combo):
                self._coord_combo.clear()
                for frame in frames:
                    display = "Recorded" if len(frames) == 1 else frame.capitalize()
                    self._coord_combo.addItem(display, frame)
                if preferred in frames:
                    self._coord_combo.setCurrentIndex(self._coord_combo.findData(preferred))
        if previous is None or self._current_specimen is None or self._current_specimen.name != previous:
            self._selected_step = None
        self._populate_fit_ranges(fit_bounds)
        self._update_all()

    def _first_visible_step(self) -> int:
        if self._current_specimen and self._recent_step_count:
            return max(0, len(self._current_specimen.steps) - self._recent_step_count)
        return 0

    def _populate_fit_ranges(self, fit_bounds: FitBounds) -> None:
        steps = self._current_specimen.steps if self._current_specimen else []
        first = self._first_visible_step()
        with QtCore.QSignalBlocker(self._fit_start), QtCore.QSignalBlocker(self._fit_end):
            self._fit_start.clear()
            self._fit_end.clear()
            for index in range(first, len(steps)):
                step = steps[index]
                label = f"{index + 1}. {step.demag_label}"
                self._fit_start.addItem(label, index)
                self._fit_end.addItem(label, index)
            if steps:
                last = len(steps) - 1
                for combo, bound, edge in zip((self._fit_start, self._fit_end), fit_bounds, (first, last)):
                    index = edge
                    if bound is not None:
                        label, occurrence = bound
                        matches = [row for row, step in enumerate(steps) if step.demag_label == label]
                        if occurrence < len(matches):
                            index = max(first, matches[occurrence])
                    combo.setCurrentIndex(index - first)
                if self._fit_start.currentIndex() > self._fit_end.currentIndex():
                    self._fit_start.setCurrentIndex(0)
                    self._fit_end.setCurrentIndex(last - first)
        for combo in (self._fit_start, self._fit_end):
            combo.setToolTip(combo.currentText())

    def _handle_fit_range_change(self) -> None:
        if self._fit_start.currentIndex() > self._fit_end.currentIndex():
            sender = self.sender()
            if sender is self._fit_start:
                self._fit_end.setCurrentIndex(self._fit_start.currentIndex())
            else:
                self._fit_start.setCurrentIndex(self._fit_end.currentIndex())
        self._update_all()

    def _current_coordinate_system(self) -> str:
        value = self._coord_combo.currentData()
        return value if isinstance(value, str) else self._coord_combo.currentText().lower()

    def _current_fit_steps(self) -> list[MeasurementStep]:
        if not self._current_specimen or not self._current_specimen.steps:
            return []
        start = self._fit_start.currentData()
        end = self._fit_end.currentData()
        if start is None or end is None:
            return self._current_specimen.steps[self._first_visible_step():]
        return self._current_specimen.steps[start : end + 1]

    def _capture_fit_bounds(self) -> FitBounds:
        # Endpoints at the edges move with the displayed window. Interior
        # endpoints keep their occurrence of a treatment label after reloading.
        return (
            self._capture_fit_bound(self._fit_start, 0),
            self._capture_fit_bound(self._fit_end, self._fit_end.count() - 1),
        )

    def _capture_fit_bound(self, combo: QtWidgets.QComboBox, edge: int) -> tuple[str, int] | None:
        index = combo.currentData()
        if self._current_specimen is None or index is None or combo.currentIndex() == edge:
            return None
        steps = self._current_specimen.steps
        label = steps[index].demag_label
        occurrence = sum(step.demag_label == label for step in steps[:index])
        return label, occurrence

    def _refresh_watch_paths(self) -> None:
        self._watch_lbl.setToolTip("")
        existing = self._watcher.files() + self._watcher.directories()
        if existing:
            self._watcher.removePaths(existing)

        if not self._auto_watch.isChecked() or self._dataset is None or self._load_request is None:
            self._set_watch_state("Watch off", "off")
            if self._dataset is not None and self._dataset.source_kind == "demo":
                self._header.set_status("Demo dataset")
            elif self._current_specimen is None:
                self._header.set_status("No specimen loaded", "warning")
            else:
                self._header.set_status("Loaded · Watch off", "ready")
            return

        paths = [path for path in watch_paths_for_dataset(self._dataset) if path.exists()]
        files = [str(path) for path in paths if path.is_file()]
        dirs = [str(path) for path in paths if path.is_dir()]
        if files:
            self._watcher.addPaths(files)
        if dirs:
            self._watcher.addPaths(dirs)
        count = len(files) + len(dirs)
        watch_text = f"Watching {count} path{'s' if count != 1 else ''}"
        self._set_watch_state(watch_text, "watching" if count else "off")
        self._header.set_status(watch_text, "active" if count else "ready")

    def _schedule_watched_reload(self, changed_path: str) -> None:
        if not self._auto_watch.isChecked() or self._load_request is None:
            return
        self._set_watch_state("Change detected", "watching")
        self._watch_lbl.setToolTip(Path(changed_path).name)
        self._reload_timer.start()
        self._header.set_status("Change detected", "active")

    def _reload_watched_source(self) -> None:
        if self._load_request is None:
            return
        load, source_path = self._load_request
        specimen_name = self._current_specimen.name if self._current_specimen else None
        fit_bounds = self._capture_fit_bounds()
        try:
            dataset = load(source_path)
            self._apply_dataset(
                dataset,
                dataset_name=self._loaded_dataset_name or source_path.name,
                load_request=(load, source_path),
                preferred_specimen=specimen_name,
                preferred_fit_bounds=fit_bounds,
            )
            stamp = QtCore.QTime.currentTime().toString("HH:mm:ss")
            self._set_watch_state(f"Reloaded {stamp}", "reloaded")
            self.statusBar().showMessage(f"Auto-reloaded {source_path.name} at {stamp}")
            self._header.set_status(f"Reloaded {stamp}", "ready")
        except Exception as exc:
            self._set_watch_state("Auto-reload failed", "error")
            self.statusBar().showMessage(f"Auto-reload failed: {exc}")
            self._header.set_status("Auto-reload failed", "error")

    def _update_all(self) -> None:
        coordinate_system = self._current_coordinate_system()
        fit_steps = self._current_fit_steps()
        scale_by_csd = self._scale_csd.isChecked()
        include_origin = self._include_origin.isChecked()
        first = self._first_visible_step()
        visible_specimen = self._current_specimen
        if visible_specimen and first:
            visible_specimen = replace(visible_specimen, steps=visible_specimen.steps[first:])
        self._zij.set_specimen(visible_specimen, coordinate_system, scale_by_csd, fit_steps, include_origin)
        self._vector3d.set_specimen(visible_specimen, coordinate_system, scale_by_csd, fit_steps, include_origin)
        fit = principal_component_fit(
            fit_steps, coordinate_system=coordinate_system, include_origin=include_origin) if fit_steps else None
        fit_range = range(0)
        if fit_steps and self._current_specimen:
            start = self._fit_start.currentData() or 0
            fit_range = range(start - first, start - first + len(fit_steps))
        self._stereo.set_specimen(visible_specimen, coordinate_system, scale_by_csd, fit_range,
                                  (fit.dec, fit.inc) if fit else None)
        steps = self._current_specimen.steps if self._current_specimen else []
        self._int_widget.set_specimen(visible_specimen, first, fit_range, steps[0].moment if steps else None)
        self._pint_widget.set_specimen(self._current_specimen)
        self._table.set_specimen(visible_specimen, coordinate_system)
        count = len(visible_specimen.steps) if visible_specimen else 0
        self._select_step(self._selected_step if self._selected_step is not None and self._selected_step < count else None)
        self._sync_analysis_panels()

        if not self._current_specimen:
            self._experiment_badge.setText("n/a")
            self._experiment_lbl.setText("Experiment type: n/a")
            self._step_count_lbl.setText("Steps: 0")
            self._fit_summary.setText("Fit summary will appear here once a specimen is loaded.")
            self._suggestion_title.setText("No suggestion yet")
            self._suggestion_text.setHtml("<p>Load a specimen to see interpretation guidance.</p>")
            self._status_meta.setText("No specimen loaded")
            return

        suggestion = next_step_suggestion(self._current_specimen)
        self._experiment_badge.setText(self._current_specimen.experiment_type)
        self._experiment_lbl.setText(f"Experiment type: {self._current_specimen.experiment_type}")
        total = len(self._current_specimen.steps)
        shown = f"{total - first} of {total}" if first else str(total)
        self._step_count_lbl.setText(f"Steps: {shown} | Fit window: {len(fit_steps)} steps")
        self._fit_summary.setText(_format_fit_summary(fit))
        self._suggestion_title.setText(f"{suggestion.title} ({suggestion.confidence} confidence)")
        self._suggestion_text.setHtml(
            "<p><b>Suggested next step:</b> "
            + suggestion.suggested_step
            + "</p><ul>"
            + "".join(f"<li>{reason}</li>" for reason in suggestion.reasons)
            + "</ul>"
        )
        frame_label = self._coord_combo.currentText()
        self._status_meta.setText(
            f"{self._current_specimen.name} · {frame_label} frame · {shown} steps"
        )

    def _show_format_help(self) -> None:
        QtWidgets.QMessageBox.information(
            self,
            "Supported Inputs",
            "Open one of the following:\n\n"
            "  1. CIT specimen file or .sam index\n"
            "     Open the specimen file directly or browse the files listed in its .sam index.\n\n"
            "  2. MagIC directory\n"
            "     The directory must contain measurements.txt. Specimens are grouped automatically.\n\n"
            "  3. Legacy CSV\n"
            "     Expected columns: label, n, e, u\n\n"
            "The experiment type is auto-detected from the step labels or MagIC treatment fields.\n"
            "Coordinate views use available recorded directions. RAPID MagIC folders and archives can recover "
            "Specimen and Tilt-corrected directions from verified companion files.\n"
            "Turn on Auto-watch to refresh the plots automatically while files are being updated.\n"
            "Click a step in the table or in any plot to ring it everywhere. Right-click a step to start or end the fit there.\n"
            "Right-click a plot to save it as SVG, PDF or PNG.\n"
            "Drag a panel by its title to move, tab or float it. Layout brings back hidden panels.\n"
            "The 3D view follows the idea of Ji-In Jung's 3D Zijderveld plot (jiinjung.io). "
            "The plot colours follow PmagPy's interactive figures.\n"
            "Use the fit-range controls to inspect quick PCA lines without opening the heavier PmagPy GUIs.",
        )

    def _sync_analysis_panels(self) -> None:
        specimen = self._current_specimen
        self._susceptibility_widget.set_specimen(specimen)
        self._set_available("susceptibility", bool(specimen and specimen.susceptibility_points))
        self._set_available("arai", _has_paleointensity_data(specimen))


# ── Helpers ───────────────────────────────────────────────────────────────────
def _field_label(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setObjectName("fieldLabel")
    return label


def _format_fit_summary(fit) -> str:
    if fit is None:
        return "Fit summary unavailable. Select at least two steps in the fit window."
    return (
        f"Dec {fit.dec:.1f}°   Inc {fit.inc:.1f}°\n"
        f"MAD {fit.mad:.1f}°   DANG {fit.dang:.1f}°"
    )


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    from rapidpy_common import gui_gc
    gui_gc.install(app)  # worker threads must never free cyclic Qt garbage
    app.setStyle("Fusion")
    apply_window_bounds_guard(app)
    apply_glassmorphism_theme(app)

    assets_dir = _viewer_assets_dir()
    set_app_icon(app, _ICON_NAME, assets_dir)

    win = ZijderveldWindow()
    win.restore_layout(QtCore.QSettings("RapidPy", "DataViewer"))
    set_app_icon(win, _ICON_NAME, assets_dir)
    win.show()
    from rapidpy_common.updates import start_module_updates
    from . import __version__

    start_module_updates(win, "data_viewer", "RapidPy DataViewer", __version__)
    return app.exec()
