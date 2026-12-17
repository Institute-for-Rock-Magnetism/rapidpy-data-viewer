"""What every specimen plot shares: vector export, the right-click menu and step signals.

Plots draw straight to a ``QPainter`` in floating-point units, so the screen,
an SVG, a PDF and a 600 dpi PNG all come from the same drawing.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

PNG_DPI = 600
FORMATS = "SVG vector (*.svg);;PDF vector (*.pdf);;PNG 600 dpi (*.png)"


def draw_text(painter: QtGui.QPainter, rect: QtCore.QRectF, text: str, color, *,
              align=QtCore.Qt.AlignmentFlag.AlignCenter, halo: bool = False) -> None:
    """Text that stays text in an SVG or PDF, with an optional white edge to lift it off the data."""
    if halo:
        metrics = QtGui.QFontMetricsF(painter.font())
        bounds = metrics.boundingRect(rect, int(align), text)
        path = QtGui.QPainterPath()
        path.addText(bounds.left(), bounds.top() + metrics.ascent(), painter.font(), text)
        painter.save()
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 3.2, QtCore.Qt.PenStyle.SolidLine,
                                  QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(path)
        painter.restore()
    painter.setPen(QtGui.QColor(color))
    painter.drawText(rect, int(align), text)


def set_font(painter: QtGui.QPainter, points: float, *, bold: bool = False) -> QtGui.QFontMetricsF:
    font = QtGui.QFont(painter.font())
    font.setPointSizeF(points)
    font.setWeight(QtGui.QFont.Weight.DemiBold if bold else QtGui.QFont.Weight.Normal)
    painter.setFont(font)
    return QtGui.QFontMetricsF(font)


def place_label(point: QtCore.QPointF, size: QtCore.QSizeF, marks: np.ndarray, taken: list[QtCore.QRectF],
                area: QtCore.QRectF) -> QtCore.QRectF | None:
    """The spot beside ``point`` that covers the fewest ``marks`` (pixel x, y rows).

    ``None`` when every spot runs into a label already in ``taken`` or leaves ``area``.
    """
    best, least = None, math.inf
    width, height = size.width(), size.height()
    for gap in (9.0, 22.0):
        near = gap * 0.6
        for x, y in ((gap, -height / 2), (-gap - width, -height / 2), (near, -near - height * 0.8),
                     (-near - width, -near - height * 0.8), (near, near - height * 0.2),
                     (-near - width, near - height * 0.2), (-width / 2, -gap - height * 0.8), (-width / 2, gap - height * 0.2)):
            rect = QtCore.QRectF(point.x() + x, point.y() + y, width, height)
            if not area.contains(rect) or any(rect.intersects(other) for other in taken):
                continue
            covered = int(np.count_nonzero((marks[:, 0] > rect.left() - 3) & (marks[:, 0] < rect.right() + 3)
                                           & (marks[:, 1] > rect.top()) & (marks[:, 1] < rect.bottom())))
            if covered < least:
                best, least = rect, covered
            if not covered:
                return best
    return best


def _draw(plot: QtWidgets.QWidget, painter: QtGui.QPainter) -> None:
    painter.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing)
    painter.setFont(plot.font())
    if isinstance(plot, QtWidgets.QGraphicsView):
        plot.render(painter, QtCore.QRectF(plot.rect()), plot.viewport().rect())
    else:
        plot.draw(painter)


def _laid_out_size(plot: QtWidgets.QWidget) -> QtCore.QSize:
    """The plot's size. One behind a tab takes its place in the layout only when it is drawn."""
    if not plot.isVisible():
        plot.grab()
    return plot.size()


def figure_image(plot: QtWidgets.QWidget, dpi: int = PNG_DPI) -> QtGui.QImage:
    scale = dpi / 96.0
    size = _laid_out_size(plot)
    image = QtGui.QImage(round(size.width() * scale), round(size.height() * scale), QtGui.QImage.Format.Format_ARGB32)
    image.setDotsPerMeterX(round(96 / 0.0254))  # fonts keep their size relative to the plot
    image.setDotsPerMeterY(round(96 / 0.0254))
    image.fill(QtCore.Qt.GlobalColor.white)
    painter = QtGui.QPainter(image)
    painter.scale(scale, scale)
    _draw(plot, painter)
    painter.end()
    image.setDotsPerMeterX(round(dpi / 0.0254))
    image.setDotsPerMeterY(round(dpi / 0.0254))
    return image


def save_figure(plot: QtWidgets.QWidget, path: str | Path, title: str = "") -> None:
    """Write the plot as it stands on screen, as vectors for ``.svg`` and ``.pdf``."""
    path = Path(path)
    kind = path.suffix.lower()
    size = _laid_out_size(plot)
    if kind == ".svg":
        from PySide6 import QtSvg

        device = QtSvg.QSvgGenerator()
        device.setFileName(str(path))
        device.setSize(size)
        device.setViewBox(QtCore.QRect(QtCore.QPoint(), size))
        device.setResolution(96)
        device.setTitle(title or "RapidPy DataViewer figure")
    elif kind == ".pdf":
        device = QtGui.QPdfWriter(str(path))
        device.setResolution(96)
        device.setPageSize(QtGui.QPageSize(QtCore.QSizeF(size.width() * 0.75, size.height() * 0.75),
                                           QtGui.QPageSize.Unit.Point, "Figure",
                                           QtGui.QPageSize.SizeMatchPolicy.ExactMatch))
        device.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0))
        device.setTitle(title or "RapidPy DataViewer figure")
    elif kind == ".png":
        if not figure_image(plot).save(str(path)):
            raise OSError(f"Could not write {path}")
        return
    else:
        raise ValueError("Choose a .svg, .pdf or .png file name.")
    painter = QtGui.QPainter()
    if not painter.begin(device):
        raise OSError(f"Could not write {path}")
    _draw(plot, painter)
    painter.end()


class PlotMenu(QtCore.QObject):
    """The right-click menu: fit limits for the step under the pointer, then the figure itself."""

    fit_edge = QtCore.Signal(int, str)

    def __init__(self, plot: QtWidgets.QWidget, name: str, step_at, label_of, reset) -> None:
        super().__init__(plot)
        self._plot, self._name = plot, name
        self._step_at, self._label_of, self._reset = step_at, label_of, reset

    def build(self, position: QtCore.QPointF) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self._plot)
        index = self._step_at(position)
        if index is not None:
            label = self._label_of(index)
            menu.addAction(f"Start the fit at {label}", lambda: self.fit_edge.emit(index, "start"))
            menu.addAction(f"End the fit at {label}", lambda: self.fit_edge.emit(index, "end"))
            menu.addSeparator()
        if self._reset is not None:
            menu.addAction("Reset the view", self._reset)
        menu.addAction("Save figure…", self.save)
        menu.addAction("Copy figure", lambda: QtWidgets.QApplication.clipboard().setImage(figure_image(self._plot, 300)))
        return menu

    def show(self, position: QtCore.QPointF) -> None:
        self.build(position).popup(self._plot.mapToGlobal(position.toPoint()))

    def save(self) -> None:
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(self._plot, "Save figure", self._name + ".svg", FORMATS)
        if not path:
            return
        if Path(path).suffix.lower() not in {".svg", ".pdf", ".png"}:
            path += chosen[chosen.index("*") + 1:chosen.index(")")]
        try:
            save_figure(self._plot, path, self._name)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self._plot, "Figure not saved", str(error))
