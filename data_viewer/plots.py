"""The specimen plots: Zijderveld diagram, equal-area net and intensity decay.

The colours and symbols follow PmagPy's interactive figures
(``pmagpy/pmagplotlib_interactive.py``, BSD-3-Clause, PmagPy contributors):
horizontal components are red circles and vertical components are blue squares.
Every plot rings the selected step and reports a clicked one through
``step_selected``, so a step can be followed from plot to plot.
"""
from __future__ import annotations

from html import escape
import math
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

try:
    from rapidpy_common.plots import pg
except ImportError:
    pg = None

from data_viewer.analysis import (
    principal_component_fit, principal_component_segment, stereonet_csd_arcs, vector_for_step,
)
from data_viewer.data_loading import MeasurementStep, ViewerSpecimen
from rapidpy_common.flow_layout import FlowLayout
from rapidpy_common.widgets import ContentComboBox

HORIZONTAL = "#c8102e"
VERTICAL = "#1f4e9c"
FIT = "#2a9d8f"
INK = "#2b2b2b"
TEXT = "#374151"
MUTED = "#6b7280"
AXIS = "#9aa1ab"
GRID = "#eef0f3"
PAPER = "#ffffff"
FRAME = "#d0d4da"
RING = "#1f2937"


def direction_of(vector: np.ndarray) -> tuple[float, float]:
    """Declination and inclination of a north, east, up vector."""
    north, east, up = map(float, vector)
    return math.degrees(math.atan2(east, north)) % 360.0, math.degrees(math.atan2(-up, math.hypot(north, east)))


def equal_area(dec_deg: float, inc_deg: float) -> tuple[float, float]:
    inc, dec = math.radians(abs(inc_deg)), math.radians(dec_deg)
    r = math.sqrt(2.0) * math.sin((math.pi / 2.0 - inc) / 2.0)
    return r * math.sin(dec), r * math.cos(dec)


def projection_components(vector: np.ndarray, projection: str = "ns") -> tuple[float, float, float]:
    """The common abscissa and both ordinates on upward-positive plot axes."""
    north, east, up = map(float, vector)
    return (north, -east, up) if projection == "ew" else (east, north, up)


def axis_names(coordinate_system: str) -> dict[str, str]:
    """Names for the six ends of the plot axes. A specimen's +Z points down its core."""
    if coordinate_system == "specimen":
        return dict(n="+X", s="−X", e="+Y", w="−Y", up="−Z", down="+Z")
    return dict(n="N", s="S", e="E", w="W", up="Up", down="Down")


def step_label_indices(count: int, mode: str) -> range | tuple[int, ...]:
    if mode == "all":
        return range(count)
    if mode == "endpoints" and count:
        return (0,) if count == 1 else (0, count - 1)
    return ()


def dot_radius(error_angle: float, scale_by_csd: bool) -> float:
    return max(4.0, min(12.0, 4.0 + float(error_angle) * 0.55)) if scale_by_csd else 4.5


def nice_step(span: float, divisions: int = 5) -> float:
    """A 1, 2 or 5 tick spacing that gives about ``divisions`` ticks over ``span``."""
    if not (math.isfinite(span) and span > 0):
        return 1.0
    raw = span / divisions
    power = 10.0 ** math.floor(math.log10(raw))
    return next(factor * power for factor in (1, 2, 5, 10) if factor * power >= raw * 0.999)


def step_text(step: MeasurementStep, coordinate_system: str, unit: str = "") -> str:
    dec, inc = direction_of(vector_for_step(step, coordinate_system))
    return (f"{step.demag_label}  ·  Dec {dec:.1f}°  Inc {inc:.1f}°  ·  {step.moment:.3g}{' ' + unit if unit else ''}"
            f"  ·  CSD {step.error_angle:.1f}°")


def treatment_axis(steps: list[MeasurementStep]) -> tuple[list[float], str] | None:
    """Treatment values for the decay plot, when every step belongs to one kind of treatment."""
    values, kinds = [], set()
    for step in steps:
        field, temperature = step.treat_ac_field_mT(), step.treat_temp_K()
        if re.match(r"(?i)A?RM|IRM|RRM|SUSC", step.demag_label):
            return None
        if field:
            kinds.add("AF field (mT)")
            values.append(field)
        elif temperature is not None:
            kinds.add("Temperature (°C)")
            values.append(temperature - 273.15)
        elif re.fullmatch(r"(?i)NRM|AF0*|TT0*", step.demag_label):
            values.append(0.0)
        else:
            return None
    return (values, kinds.pop()) if len(kinds) == 1 else None


def style_plot(plot, *, x_label: str = "", y_label: str = "") -> None:
    plot.setBackground(PAPER)
    item = plot.getPlotItem()
    for name in ("left", "bottom", "right", "top"):
        axis = item.getAxis(name)
        axis.setPen(pg.mkPen(AXIS, width=1))
        axis.setTextPen(pg.mkPen(TEXT))
    label = {"color": TEXT, "font-size": "9pt"}
    if x_label:
        item.setLabel("bottom", x_label, **label)
    if y_label:
        item.setLabel("left", y_label, **label)
    item.getAxis("left").enableAutoSIPrefix(False)
    item.getAxis("bottom").enableAutoSIPrefix(False)
    item.showGrid(x=True, y=True, alpha=0.12)
    plot.setMenuEnabled(False)


def legend_label(*entries: tuple[str, str, str]) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel("&nbsp;&nbsp;&nbsp;".join(
        f"<span style='color:{color}'>{symbol}</span>&nbsp;{escape(text)}" for symbol, text, color in entries))
    label.setObjectName("plotLegend")
    label.setTextFormat(QtCore.Qt.TextFormat.RichText)
    return label


def control_group(*widgets: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """Controls that stay together when their row wraps."""
    group = QtWidgets.QWidget()
    group.setMinimumHeight(28)
    layout = QtWidgets.QHBoxLayout(group)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for widget in widgets:
        layout.addWidget(widget, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
    return group


def plot_frame(widget: QtWidgets.QWidget) -> QtWidgets.QFrame:
    frame = QtWidgets.QFrame()
    frame.setObjectName("plotContainer")
    layout = QtWidgets.QVBoxLayout(frame)
    layout.setContentsMargins(3, 3, 3, 3)
    layout.addWidget(widget)
    return frame


class _MissingPlot(QtWidgets.QLabel):
    def __init__(self):
        super().__init__("pyqtgraph not installed\npip install pyqtgraph")
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)


if pg is not None:
    class OriginAxes(pg.GraphicsObject):
        """The diagram's axes: they cross at the origin, with ticks and a name at each end."""

        def __init__(self):
            super().__init__()
            self.names = dict(right="", left="", top="", horizontal="", vertical="")
            self.setZValue(-5)

        def set_names(self, **names):
            self.names.update(names)
            self.update()

        def viewRangeChanged(self):
            self.prepareGeometryChange()
            self.update()

        def boundingRect(self):
            view = self.getViewBox()
            return view.viewRect() if view is not None else QtCore.QRectF()

        def paint(self, painter, _option, _widget):
            rect, transform = self.boundingRect(), self.deviceTransform()
            if rect.isEmpty() or transform is None:
                return
            corner = transform.map(QtCore.QPointF(rect.left(), rect.bottom()))   # y points up in the view
            far = transform.map(QtCore.QPointF(rect.right(), rect.top()))
            left, right = sorted((corner.x(), far.x()))
            top, bottom = sorted((corner.y(), far.y()))
            origin = transform.map(QtCore.QPointF(0.0, 0.0))
            tick = nice_step(max(rect.width(), rect.height()), 8)
            spacing = transform.map(QtCore.QPointF(tick, 0.0)).x() - origin.x()
            painter.resetTransform()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            if spacing > 4:
                painter.setPen(QtGui.QPen(QtGui.QColor(GRID), 1))
                for index in range(math.ceil((left - origin.x()) / spacing), math.floor((right - origin.x()) / spacing) + 1):
                    x = origin.x() + index * spacing
                    painter.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, bottom))
                for index in range(math.ceil((top - origin.y()) / spacing), math.floor((bottom - origin.y()) / spacing) + 1):
                    y = origin.y() + index * spacing
                    painter.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(right, y))
            painter.setPen(QtGui.QPen(QtGui.QColor(INK), 1.1))
            on_x, on_y = left <= origin.x() <= right, top <= origin.y() <= bottom
            if on_y:
                painter.drawLine(QtCore.QPointF(left, origin.y()), QtCore.QPointF(right, origin.y()))
            if on_x:
                painter.drawLine(QtCore.QPointF(origin.x(), top), QtCore.QPointF(origin.x(), bottom))
            font = QtGui.QFont(painter.font())
            font.setPointSizeF(9.0)
            font.setBold(True)
            painter.setFont(font)
            metrics = QtGui.QFontMetricsF(font)

            def write(text, x, y, color, right_aligned=False):
                if right_aligned:
                    x -= metrics.horizontalAdvance(text)
                painter.setPen(QtGui.QColor(color))
                painter.drawText(QtCore.QPointF(x, y), text)

            if on_y:
                above = origin.y() - 5 if origin.y() - top > 18 else origin.y() + metrics.ascent() + 4
                write(self.names["right"], right - 5, above, TEXT, True)
                write(self.names["left"], left + 5, above, TEXT)
            if on_x:
                flip = right - origin.x() < 70
                x = origin.x() + (-6 if flip else 6)
                write(self.names["top"], x, top + metrics.ascent() + 3, TEXT, flip)
                write(self.names["horizontal"], x, bottom - metrics.height() - 4, HORIZONTAL, flip)
                write(self.names["vertical"], x, bottom - 5, VERTICAL, flip)
            font.setBold(False)
            font.setPointSizeF(8.0)
            painter.setFont(font)
            metrics = QtGui.QFontMetricsF(font)
            write(f"Grid {tick:.3g}", right - 5, bottom - 5, MUTED, True)


class ZijderveldWidget(QtWidgets.QWidget):
    """Orthogonal projections: horizontal in red circles, vertical in blue squares."""

    step_selected = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._specimen: ViewerSpecimen | None = None
        self._coordinate_system = "specimen"
        self._scale_by_csd = False
        self._fit_steps: list[MeasurementStep] = []
        self._include_origin = False
        self._label_mode = "endpoints"
        self._label_items: list = []
        self._selected: int | None = None
        self._view_key = None
        self._points = ([], [], [])
        if pg is None:
            layout.addWidget(_MissingPlot())
            return

        controls_row = QtWidgets.QWidget()
        controls = FlowLayout(controls_row, margin=0, h_spacing=12, v_spacing=4)  # wraps on a narrow screen
        name = QtWidgets.QLabel("Projection")
        name.setObjectName("fieldLabel")
        self._projection = ContentComboBox()
        self._projection.setAccessibleName("Zijderveld projection")
        self._projection.addItem("N–S projection", "ns")
        self._projection.addItem("E–W projection", "ew")
        self._projection.setToolTip("N–S has east to the right. E–W has north to the right.")
        self._projection.currentIndexChanged.connect(self._update_plot)
        legend = legend_label(("●", "Horizontal", HORIZONTAL), ("■", "Vertical", VERTICAL), ("━", "Fit", FIT))
        legend.setMinimumHeight(self._projection.sizeHint().height())
        controls.addWidget(control_group(name, self._projection))
        controls.addWidget(legend)
        layout.addWidget(controls_row)

        self._plot = pg.PlotWidget()
        self._plot.setAccessibleName("Zijderveld orthogonal projection plot")
        self._plot.setToolTip("Scroll to zoom, drag to pan, double-click to fit. Click a point to select its step.")
        self._plot.setAspectLocked(True)
        style_plot(self._plot)
        self._plot.getPlotItem().showGrid(x=False, y=False)
        for axis in ("left", "bottom"):
            self._plot.getPlotItem().hideAxis(axis)
        self._axes = OriginAxes()
        self._plot.addItem(self._axes, ignoreBounds=True)
        # Keeps the origin in every first view.
        self._plot.addItem(pg.ScatterPlotItem([0.0], [0.0], size=1, pen=None, brush=pg.mkBrush(0, 0, 0, 0)))

        def line(color, width=1.2, alpha=110):
            shade = QtGui.QColor(color)
            shade.setAlpha(alpha)
            return self._plot.plot([], [], pen=pg.mkPen(shade, width=width))

        self._horiz_line, self._vert_line = line(HORIZONTAL), line(VERTICAL)
        self._fit_line, self._fit_line_v = line(FIT, 2.6, 255), line(FIT, 2.6, 255)
        self._heads = []

        def points(symbol, color):
            item = pg.ScatterPlotItem(symbol=symbol, pen=pg.mkPen(PAPER, width=0.8), brush=pg.mkBrush(color), size=9,
                                      hoverable=True, hoverPen=pg.mkPen(RING, width=1.6), tip=self._tip)
            item.sigClicked.connect(self._clicked)
            self._plot.addItem(item)
            return item

        self._horiz_pts, self._vert_pts = points("o", HORIZONTAL), points("s", VERTICAL)
        self._bounds = pg.ScatterPlotItem(size=16, brush=None, pen=pg.mkPen(FIT, width=2.2))
        self._halo = pg.ScatterPlotItem(size=17, brush=None, pen=pg.mkPen(PAPER, width=5))
        self._ring = pg.ScatterPlotItem(size=17, brush=None, pen=pg.mkPen(RING, width=2))
        for item in (self._bounds, self._halo, self._ring):
            self._plot.addItem(item)
        self._plot.getViewBox().sigTransformChanged.connect(self._declutter_labels)
        self._plot.scene().sigMouseClicked.connect(self._reset_on_double_click)
        layout.addWidget(plot_frame(self._plot), 1)

    def set_specimen(self, specimen: ViewerSpecimen | None, coordinate_system: str, scale_by_csd: bool,
                     fit_steps: list[MeasurementStep], include_origin: bool) -> None:
        self._specimen = specimen
        self._coordinate_system = coordinate_system
        self._scale_by_csd = scale_by_csd
        self._fit_steps = fit_steps
        self._include_origin = include_origin
        self._update_plot()

    def set_label_mode(self, mode: str) -> None:
        self._label_mode = mode
        self._update_plot()

    def select_step(self, index: int | None) -> None:
        self._selected = index
        if pg is not None:
            self._draw_ring()

    def _tip(self, x, y, data) -> str:
        return step_text(self._specimen.steps[data], self._coordinate_system) if self._specimen else ""

    def _clicked(self, _item, points, *_event) -> None:
        if len(points):
            self.step_selected.emit(int(points[0].data()))

    def _reset_on_double_click(self, event) -> None:
        if event.double():
            self._plot.getViewBox().enableAutoRange()

    def _draw_ring(self) -> None:
        x, horizontal, vertical = self._points
        marked = self._selected is not None and 0 <= self._selected < len(x)
        for item in (self._halo, self._ring):
            if marked:
                i = self._selected
                item.setData([x[i], x[i]], [horizontal[i], vertical[i]])
            else:
                item.setData([], [])

    def _update_plot(self) -> None:
        if pg is None:
            return
        projection = self._projection.currentData()
        names = axis_names(self._coordinate_system)
        if projection == "ew":
            ends = dict(right=names["n"], left=names["s"], top=f"{names['w']}, {names['up']}",
                        horizontal=names["e"], vertical=names["down"])
        else:
            ends = dict(right=names["e"], left=names["w"], top=f"{names['n']}, {names['up']}",
                        horizontal=names["s"], vertical=names["down"])
        self._axes.set_names(**ends)
        for item in (*self._label_items, *self._heads):
            self._plot.removeItem(item)
        self._label_items, self._heads = [], []
        steps = self._specimen.steps if self._specimen else []
        projected = [projection_components(vector_for_step(step, self._coordinate_system), projection) for step in steps]
        x, horizontal, vertical = map(list, zip(*projected)) if projected else ([], [], [])
        self._points = (x, horizontal, vertical)
        sizes = [dot_radius(step.error_angle, self._scale_by_csd) * 2 for step in steps]
        self._horiz_line.setData(x, horizontal)
        self._vert_line.setData(x, vertical)
        self._horiz_pts.setData(x, horizontal, size=sizes or 9, data=list(range(len(x))))
        self._vert_pts.setData(x, vertical, size=sizes or 9, data=list(range(len(x))))
        self._draw_fit(projection, steps)
        self._draw_ring()
        self._draw_labels(steps, x, horizontal, vertical)
        # Keep the operator's zoom while a run adds steps. A different view starts fitted.
        key = (self._specimen.name if self._specimen else None, self._coordinate_system, projection)
        if key != self._view_key:
            self._view_key = key
            self._plot.getViewBox().enableAutoRange()

    def _draw_fit(self, projection, steps) -> None:
        fit_steps = self._fit_steps or steps
        arguments = (fit_steps, self._coordinate_system, self._include_origin)
        segment, fit = principal_component_segment(*arguments), principal_component_fit(*arguments)
        if segment is None or fit is None:
            for item in (self._fit_line, self._fit_line_v, self._bounds):
                item.setData([], [])
            return
        # The arrow points along the fitted direction: the moment that the treatment removed.
        if float(np.dot(segment[1] - segment[0], fit.direction)) < 0:
            segment = segment[::-1]
        start, end = (projection_components(point, projection) for point in segment)
        for line, column in ((self._fit_line, 1), (self._fit_line_v, 2)):
            line.setData([start[0], end[0]], [start[column], end[column]])
            dx, dy = end[0] - start[0], end[column] - start[column]
            if math.hypot(dx, dy) > 0:
                head = pg.ArrowItem(angle=180 - math.degrees(math.atan2(dy, dx)), headLen=13, tipAngle=34,
                                    pen=None, brush=pg.mkBrush(FIT))
                head.setPos(end[0], end[column])
                self._plot.addItem(head, ignoreBounds=True)
                self._heads.append(head)
        edges = [projection_components(vector_for_step(step, self._coordinate_system), projection)
                 for step in (fit_steps[0], fit_steps[-1])]
        self._bounds.setData([edge[0] for edge in edges for _ in (1, 2)], [edge[i] for edge in edges for i in (1, 2)])

    def _draw_labels(self, steps, x, horizontal, vertical) -> None:
        if not steps:
            return
        xs, ys = ([value for value in values if math.isfinite(value)] for values in (x + [0.0], horizontal + vertical + [0.0]))
        pad = max(max(xs) - min(xs), max(ys) - min(ys), 1e-12) * 0.018
        for index in step_label_indices(len(steps), self._label_mode):
            if not math.isfinite(x[index]):
                continue
            # Vertical points carry the label, as in PmagPy. Keep it off the axis the point sits beside.
            left = x[index] < 0
            label = pg.TextItem(steps[index].demag_label, color=MUTED, anchor=(1.0 if left else 0.0, 0.5),
                                fill=pg.mkBrush(255, 255, 255, 190))
            label.setPos(x[index] + (-pad if left else pad), vertical[index])
            label.setZValue(-1)  # behind the data
            self._plot.addItem(label, ignoreBounds=True)
            self._label_items.append(label)
        self._declutter_labels()

    def _declutter_labels(self, *_event) -> None:
        """Hide labels that would cover an earlier one. Zooming in brings them back."""
        view, shown = self._plot.getViewBox(), []
        # The last step matters most, then the first, then the rest in order.
        for label in (self._label_items[-1:] + self._label_items[:-1]):
            size, anchor = label.boundingRect(), label.anchor
            spot = view.mapViewToScene(label.pos())
            rect = QtCore.QRectF(spot.x() - anchor.x() * size.width(), spot.y() - size.height() / 2,
                                 size.width(), size.height()).adjusted(0, 3, 0, -3)
            clear = not any(rect.intersects(other) for other in shown)
            label.setVisible(clear)
            if clear:
                shown.append(rect)


class StereonetWidget(QtWidgets.QWidget):
    """Lambert equal-area net. Filled symbols point down and open ones point up."""

    step_selected = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(170, 170)
        self.setMouseTracking(True)
        self.setAccessibleName("Equal-area stereonet plot")
        self._specimen: ViewerSpecimen | None = None
        self._coordinate_system = "specimen"
        self._scale_by_csd = False
        self._show_csd = False
        self._label_mode = "endpoints"
        self._fit_range = range(0)
        self._fit_direction: tuple[float, float] | None = None
        self._selected: int | None = None
        self._points: list[QtCore.QPointF] = []

    def set_specimen(self, specimen: ViewerSpecimen | None, coordinate_system: str, scale_by_csd: bool,
                     fit_range: range = range(0), fit_direction: tuple[float, float] | None = None) -> None:
        self._specimen = specimen
        self._coordinate_system = coordinate_system
        self._scale_by_csd = scale_by_csd
        self._fit_range, self._fit_direction = fit_range, fit_direction
        self.update()

    def set_show_csd(self, enabled: bool) -> None:
        self._show_csd = enabled
        self.update()

    def set_label_mode(self, mode: str) -> None:
        self._label_mode = mode
        self.update()

    def select_step(self, index: int | None) -> None:
        self._selected = index
        self.update()

    def _nearest(self, position: QtCore.QPointF) -> int | None:
        found = min(((QtCore.QLineF(position, point).length(), -i) for i, point in enumerate(self._points)),
                    default=(99.0, 0))
        return -found[1] if found[0] <= 10 else None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        index = self._nearest(event.position())
        if index is not None:
            self.step_selected.emit(index)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        index = self._nearest(event.position())
        self.setToolTip(step_text(self._specimen.steps[index], self._coordinate_system)
                        if index is not None and self._specimen else "")
        super().mouseMoveEvent(event)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        width, height = float(self.width()), float(self.height())
        p.setPen(QtGui.QPen(QtGui.QColor(FRAME), 1.0))
        p.setBrush(QtGui.QColor(PAPER))
        p.drawRoundedRect(QtCore.QRectF(0.5, 0.5, width - 1.0, height - 1.0), 8.0, 8.0)
        r = max(30.0, min(width - 44.0, height - 40.0) / 2.0)
        cx, cy = width / 2.0, height / 2.0

        def at(x, y):
            return QtCore.QPointF(cx + x * r, cy - y * r)

        p.setPen(QtGui.QPen(QtGui.QColor(GRID), 1.0))
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        for inc in (30.0, 60.0):
            ring = equal_area(0.0, inc)[1] * r
            p.drawEllipse(QtCore.QPointF(cx, cy), ring, ring)
        p.setPen(QtGui.QPen(QtGui.QColor(INK), 1.2))
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
        for angle in range(0, 360, 10):
            inner = 1 - (6.0 if angle % 30 == 0 else 3.0) / r
            x, y = math.sin(math.radians(angle)), math.cos(math.radians(angle))
            p.drawLine(at(x * inner, y * inner), at(x, y))
        p.drawLine(at(-.025, 0), at(.025, 0))
        p.drawLine(at(0, -.025), at(0, .025))
        font = p.font()
        font.setPointSizeF(9.0)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QtGui.QColor(TEXT))
        names = axis_names(self._coordinate_system)
        for text, x, y in ((names["n"], 0, 1), (names["e"], 1, 0), (names["s"], 0, -1), (names["w"], -1, 0)):
            centre = at(x, y) + QtCore.QPointF(x * 13.0, -y * 10.0)
            p.drawText(QtCore.QRectF(centre.x() - 16, centre.y() - 9, 32, 18), QtCore.Qt.AlignmentFlag.AlignCenter, text)
        self._points = []
        if self._specimen and self._specimen.steps:
            self._paint_steps(p, at)
        self._paint_legend(p, height)
        p.end()

    def _paint_steps(self, p, at) -> None:
        points = []
        for step in self._specimen.steps:
            vector = vector_for_step(step, self._coordinate_system)
            measured = bool(np.isfinite(vector).all() and np.any(vector))  # a zero moment has no direction
            dec, inc = direction_of(vector) if measured else (0.0, 0.0)
            # Off the net, so an empty reading keeps its step number without drawing a direction.
            points.append((at(*equal_area(dec, inc)) if measured else QtCore.QPointF(-1e4, -1e4), step, inc >= 0, measured))
            if self._show_csd and measured:
                p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                for lower, arc in stereonet_csd_arcs(dec, inc, step.error_angle):
                    p.setPen(QtGui.QPen(QtGui.QColor(AXIS), 1.1, QtCore.Qt.PenStyle.SolidLine if lower
                                        else QtCore.Qt.PenStyle.DashLine))
                    p.drawPolyline(QtGui.QPolygonF([at(x, y) for x, y in arc]))
        self._points = [point for point, *_ in points]
        p.setPen(QtGui.QPen(QtGui.QColor(AXIS), 1.0))
        path = [point for point in points if point[3]]
        for (start, _, start_lower, _), (end, _, end_lower, _) in zip(path, path[1:]):
            if start_lower == end_lower:
                p.drawLine(start, end)
        for index, (point, step, lower, measured) in enumerate(points):
            if not measured:
                continue
            color = QtGui.QColor(FIT if index in self._fit_range else INK)
            p.setPen(QtGui.QPen(QtGui.QColor(PAPER) if lower else color, 0.8 if lower else 1.6))
            p.setBrush(color if lower else QtGui.QColor(PAPER))
            radius = dot_radius(step.error_angle, self._scale_by_csd)
            p.drawEllipse(point, radius, radius)
        if self._fit_direction is not None:
            dec, inc = self._fit_direction
            star, centre = QtGui.QPolygonF(), at(*equal_area(dec, inc))
            for i in range(10):
                radius, angle = (10.0 if i % 2 == 0 else 4.2), math.radians(36 * i)
                star.append(centre + QtCore.QPointF(radius * math.sin(angle), -radius * math.cos(angle)))
            p.setPen(QtGui.QPen(QtGui.QColor(INK if inc >= 0 else FIT), 1.0 if inc >= 0 else 1.8))
            p.setBrush(QtGui.QColor(FIT if inc >= 0 else PAPER))
            p.drawPolygon(star)
        if self._selected is not None and 0 <= self._selected < len(points):
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            for color, size in ((PAPER, 5.0), (RING, 2.0)):
                p.setPen(QtGui.QPen(QtGui.QColor(color), size))
                p.drawEllipse(points[self._selected][0], 8.5, 8.5)
        font = p.font()
        font.setPointSizeF(8.0)
        font.setBold(False)
        p.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        for order, index in enumerate(step_label_indices(len(points), self._label_mode)):
            point, step, _, measured = points[index]
            if not measured:
                continue
            size = metrics.size(0, step.demag_label)
            # The first label goes outward and the last one inward, so a tight cluster keeps both readable.
            outward = 1 if point.x() > at(0, 0).x() else -1
            side = outward if order == 0 else -outward
            x = point.x() + 13 * side - (size.width() if side < 0 else 0)
            rect = QtCore.QRectF(x, point.y() - size.height() * 0.5, size.width(), size.height())
            p.fillRect(rect, QtGui.QColor(255, 255, 255, 190))
            p.setPen(QtGui.QColor(MUTED))
            p.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, step.demag_label)

    def _paint_legend(self, p, height) -> None:
        font = p.font()
        font.setPointSizeF(8.0)
        font.setBold(False)
        p.setFont(font)
        for row, (text, filled) in enumerate((("Down", True), ("Up", False))):
            y = height - 24.0 + row * 14.0
            p.setPen(QtGui.QPen(QtGui.QColor(INK), 1.4))
            p.setBrush(QtGui.QColor(INK if filled else PAPER))
            p.drawEllipse(QtCore.QPointF(13.0, y), 3.6, 3.6)
            p.setPen(QtGui.QColor(MUTED))
            p.drawText(QtCore.QPointF(21.0, y + 4.0), text)


class IntensityWidget(QtWidgets.QWidget):
    """Moment left after each treatment, as a fraction of the first recorded step."""

    step_selected = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._selected: int | None = None
        self._labels: list[str] = []
        self._data: tuple[list[float], list[float]] = ([], [])
        if pg is None:
            layout.addWidget(_MissingPlot())
            return
        self._plot = pg.PlotWidget()
        self._plot.setMinimumHeight(130)
        self._plot.setAccessibleName("Intensity decay plot")
        style_plot(self._plot, x_label="Step", y_label="M / M₀")
        self._plot.getPlotItem().setMouseEnabled(x=False, y=False)
        self._curve = self._plot.plot([], [], pen=pg.mkPen(MUTED, width=1.2))
        self._pts = pg.ScatterPlotItem(size=8, pen=pg.mkPen(PAPER, width=0.8), hoverable=True,
                                       hoverPen=pg.mkPen(RING, width=1.6), tip=self._tip)
        self._pts.sigClicked.connect(self._clicked)
        self._halo = pg.ScatterPlotItem(size=15, brush=None, pen=pg.mkPen(PAPER, width=5))
        self._ring = pg.ScatterPlotItem(size=15, brush=None, pen=pg.mkPen(RING, width=2))
        for item in (self._pts, self._halo, self._ring):
            self._plot.addItem(item)
        layout.addWidget(plot_frame(self._plot), 1)

    def set_specimen(self, specimen: ViewerSpecimen | None, first_step: int = 0, fit_range: range = range(0),
                     reference: float | None = None) -> None:
        if pg is None:
            return
        steps = specimen.steps if specimen else []
        reference = reference if reference is not None else (steps[0].moment if steps else 0.0)
        relative = bool(reference) and math.isfinite(reference)
        treatment = treatment_axis(steps)
        x, x_label = treatment or (list(range(first_step + 1, first_step + len(steps) + 1)), "Step")
        y = [step.moment / reference if relative else step.moment for step in steps]
        y_label = "M / M₀" if relative or specimen is None else specimen.magnitude_label
        label = {"color": TEXT, "font-size": "9pt"}
        self._plot.getPlotItem().setLabel("bottom", x_label, **label)
        self._plot.getPlotItem().setLabel("left", y_label, **label)
        self._plot.setToolTip(f"M₀ = {reference:.3g} ({specimen.magnitude_label.lower()})" if specimen and relative else "")
        self._labels = [step.demag_label for step in steps]
        self._data = (x, y)
        self._curve.setData(x, y)
        self._pts.setData(x, y, data=list(range(len(x))),
                          brush=[pg.mkBrush(FIT if i in fit_range else INK) for i in range(len(x))])
        finite = [value for value in y if math.isfinite(value)]
        if relative and finite:
            self._plot.setYRange(min(0.0, *finite), max(1.0, *finite), padding=0.06)
        else:
            self._plot.getPlotItem().enableAutoRange(axis="y")
        self._draw_ring()

    def select_step(self, index: int | None) -> None:
        self._selected = index
        if pg is not None:
            self._draw_ring()

    def _tip(self, x, y, data) -> str:
        return f"{self._labels[data]}  ·  {y:.3g}"

    def _clicked(self, _item, points, *_event) -> None:
        if len(points):
            self.step_selected.emit(int(points[0].data()))

    def _draw_ring(self) -> None:
        x, y = self._data
        marked = self._selected is not None and 0 <= self._selected < len(x)
        for item in (self._halo, self._ring):
            item.setData([x[self._selected]], [y[self._selected]]) if marked else item.setData([], [])
