"""A Zijderveld diagram in three dimensions.

The demagnetization path stands in a box, and its shadow falls on the floor and
the two far walls. The floor shadow is the Zijderveld diagram's horizontal
component (red circles) and each wall shadow is a vertical one (blue squares),
so looking straight at a wall gives the familiar two-dimensional plot.

The idea follows Ji-In Jung's 3D Zijderveld plot,
https://www.jiinjung.io/playground/apps/zjiderveldPlot.html. This is a separate
implementation drawn with QPainter, so it needs no graphics driver and no
internet connection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from data_viewer.analysis import principal_component_fit, principal_component_segment, vector_for_step
from data_viewer.data_loading import MeasurementStep, ViewerSpecimen
from data_viewer.plots import (
    AXIS, FIT, HORIZONTAL, INK, MUTED, PAPER, RING, VERTICAL, axis_names, control_group, dot_radius,
    nice_step, step_label_indices, step_text,
)
from rapidpy_common.flow_layout import FlowLayout
from rapidpy_common.widgets import ContentComboBox
from data_viewer.figure import PlotMenu, draw_text, place_label, set_font

CREDIT_URL = "https://www.jiinjung.io/playground/apps/zjiderveldPlot.html"
#: One plum hue, light to dark, between the red of the horizontal and the blue of the vertical components.
STEP_RAMP = ("#dccbd8", "#ad86a6", "#744a72", "#35193d")
GRID_LINE = "#e6e8ec"
EDGE = "#c3c8d0"
#: name -> direction looked toward (azimuth), degrees above the horizon, perspective strength
VIEWS = {
    "3D": (328.0, 22.0, 1.0),
    "From above": (0.0, 90.0, 0.0),
    "Looking N": (0.0, 0.0, 0.0),
    "Looking W": (270.0, 0.0, 0.0),
}
LAYERS = (("shadows", "Shadows on the walls", True), ("fit", "Fit line", True), ("plane", "Best-fit plane", False),
          ("drops", "Guide lines from every step", False), ("grid", "Wall grid", True))


def to_world(vector) -> np.ndarray:
    """North, east, up to a right-handed east, north, up frame. Skipping this would mirror the plot."""
    north, east, up = map(float, vector)
    return np.array([east, north, up])


def mix(first: str, second: str, amount: float) -> QtGui.QColor:
    a, b = QtGui.QColor(first), QtGui.QColor(second)
    amount = max(0.0, min(1.0, amount))
    return QtGui.QColor(*(round(x + (y - x) * amount) for x, y in
                          ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))))


def ramp_color(fraction: float) -> QtGui.QColor:
    position = max(0.0, min(1.0, fraction)) * (len(STEP_RAMP) - 1)
    index = min(int(position), len(STEP_RAMP) - 2)
    return mix(STEP_RAMP[index], STEP_RAMP[index + 1], position - index)


@dataclass(frozen=True)
class Camera:
    azimuth: float
    elevation: float
    perspective: float
    zoom: float = 1.0
    pan: tuple[float, float] = (0.0, 0.0)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit vectors to the right, up the screen and away from the viewer."""
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        forward = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), -math.sin(el)])
        right = np.array([math.cos(az), -math.sin(az), 0.0])
        return right, np.cross(right, forward), forward


class Vector3DView(QtWidgets.QWidget):
    """The canvas. Drag to turn, scroll to zoom, right-drag to move."""

    step_selected = QtCore.Signal(int)
    step_hovered = QtCore.Signal(object)
    view_changed = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 230)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName("3D demagnetization vector plot")
        self.steps: list[MeasurementStep] = []
        self.rows: list[int] = []  # the table row of each drawn step; readings that aren't numbers are left out
        self.coordinate_system = "specimen"
        self.vectors = np.zeros((0, 3))
        self.fit_range = range(0)
        self.segment = None
        self.plane = None
        self.scale_by_csd = False
        self.label_mode = "endpoints"
        self.color_mode = "treatment"
        self.layers = {key: shown for key, _, shown in LAYERS}
        self.selected: int | None = None
        self._hovered: int | None = None
        self.camera = Camera(*VIEWS["3D"])
        self._drag: tuple[QtCore.QPointF, Camera] | None = None
        self._moved = False
        self._screen: list[QtCore.QPointF] = []
        self._animation = QtCore.QVariantAnimation(self)
        self._animation.setDuration(420)
        self._animation.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.valueChanged.connect(self._animate)
        self._from = self._to = self.camera
        self.menu = PlotMenu(self, "3D Zijderveld diagram", self._row_at,
                             lambda row: self.steps[self.rows.index(row)].demag_label, lambda: self.show_view("3D"))

    # ── View control ────────────────────────────────────────────────────────
    def show_view(self, name: str, *, animate: bool = True) -> None:
        azimuth, elevation, perspective = VIEWS[name]
        if name == "3D":
            azimuth = self.best_azimuth()
        turn = (azimuth - self.camera.azimuth + 180.0) % 360.0 - 180.0
        self._from = self.camera
        self._to = Camera(self.camera.azimuth + turn, elevation, perspective)
        self._animation.stop()
        if animate and self.isVisible():
            self._animation.start()
        else:
            self._animate(1.0)
        self.view_changed.emit(name)

    def best_azimuth(self) -> float:
        """The three-quarter angle that shows the path at its longest, never end-on."""
        best, longest = VIEWS["3D"][0], -1.0
        for azimuth in (328.0, 32.0, 238.0, 148.0):
            right, up, _ = Camera(azimuth, *VIEWS["3D"][1:]).basis()
            flat = np.column_stack([self.vectors @ right, self.vectors @ up])
            length = float(np.hypot(*np.ptp(flat, axis=0))) if len(flat) else 0.0
            if length > longest * 1.05:  # keep north at the back unless another side is clearly better
                best, longest = azimuth, length
        return best

    def _animate(self, amount: float) -> None:
        a, b = self._from, self._to

        def between(x, y):
            return x + (y - x) * amount

        self.camera = Camera(between(a.azimuth, b.azimuth), between(a.elevation, b.elevation),
                             between(a.perspective, b.perspective), between(a.zoom, b.zoom),
                             (between(a.pan[0], b.pan[0]), between(a.pan[1], b.pan[1])))
        self.update()

    def _turn(self, azimuth: float, elevation: float, start: Camera) -> None:
        self._animation.stop()
        # A flat view gains depth as it leaves its wall, so it never jumps.
        depth = max(start.perspective, min(1.0, math.hypot(azimuth, elevation) / 25.0))
        self.camera = Camera((start.azimuth + azimuth) % 360.0, max(-90.0, min(90.0, start.elevation + elevation)),
                             depth, start.zoom, start.pan)
        self.view_changed.emit("")
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self._drag, self._moved = (event.position(), self.camera), False
        self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag is None:
            index = self._nearest(event.position())
            if index != self._hovered:
                self.setToolTip(step_text(self.steps[index], self.coordinate_system) if index is not None else "")
                self.step_hovered.emit(self.rows[index] if index is not None else None)
            return
        origin, start = self._drag
        delta = event.position() - origin
        if not self._moved and math.hypot(delta.x(), delta.y()) < 4:
            return
        self._moved = True
        if event.buttons() & (QtCore.Qt.MouseButton.RightButton | QtCore.Qt.MouseButton.MiddleButton):
            self.camera = Camera(start.azimuth, start.elevation, start.perspective, start.zoom,
                                 (start.pan[0] + delta.x(), start.pan[1] + delta.y()))
            self.update()
        else:
            self._turn(-delta.x() * 0.45, delta.y() * 0.4, start)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag is not None and not self._moved:
            index = self._nearest(event.position())
            if event.button() == QtCore.Qt.MouseButton.RightButton:
                self.menu.show(event.position())
            elif index is not None:
                self.step_selected.emit(self.rows[index])
        self._drag = None
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, _event: QtGui.QMouseEvent) -> None:
        self.show_view("3D")

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self.step_hovered.emit(None)
        super().leaveEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        camera = self.camera
        zoom = max(0.4, min(12.0, camera.zoom * 1.0015 ** event.angleDelta().y()))
        # Keep the point under the pointer in place.
        offset = event.position() - QtCore.QPointF(self.width() / 2, self.height() / 2)
        ratio = zoom / camera.zoom
        pan = tuple(p * ratio + o * (1 - ratio) for p, o in zip(camera.pan, (offset.x(), offset.y())))
        self.camera = Camera(camera.azimuth, camera.elevation, camera.perspective, zoom, pan)
        self.update()
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        turns = {QtCore.Qt.Key.Key_Left: (-6, 0), QtCore.Qt.Key.Key_Right: (6, 0),
                 QtCore.Qt.Key.Key_Up: (0, 6), QtCore.Qt.Key.Key_Down: (0, -6)}
        if event.key() in turns:
            self._turn(*turns[event.key()], self.camera)
        elif event.key() == QtCore.Qt.Key.Key_Home:
            self.show_view("3D")
        elif event.key() in (QtCore.Qt.Key.Key_Comma, QtCore.Qt.Key.Key_Period) and self.steps:
            change = 1 if event.key() == QtCore.Qt.Key.Key_Period else -1
            current = self.selected if self.selected is not None else (-1 if change > 0 else len(self.steps))
            self.step_selected.emit(self.rows[max(0, min(len(self.steps) - 1, current + change))])
        else:
            super().keyPressEvent(event)

    def _nearest(self, position: QtCore.QPointF) -> int | None:
        best = min(((QtCore.QLineF(position, point).length(), i) for i, point in enumerate(self._screen)),
                   default=(99.0, 0))
        return best[1] if best[0] <= 9 else None

    def _row_at(self, position: QtCore.QPointF) -> int | None:
        index = self._nearest(position)
        return None if index is None else self.rows[index]

    # ── Drawing ─────────────────────────────────────────────────────────────
    def box(self) -> tuple[np.ndarray, float]:
        """The centre and half-width of a cube that holds every step and the origin."""
        points = np.vstack([np.zeros(3), self.vectors])
        low, high = points.min(axis=0), points.max(axis=0)
        half = float((high - low).max()) / 2.0
        return (low + high) / 2.0, (half if math.isfinite(half) and half > 0 else 1.0) * 1.16

    def far_walls(self) -> tuple[int, int, int]:
        """For each world axis, the side (-1 or 1) of the wall behind the data."""
        forward = self.camera.basis()[2]
        return tuple(1 if value > 1e-9 else -1 for value in forward)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Screen positions, and depth from -1.7 (near) to 1.7 (far) in half-widths."""
        centre, half = self.box()
        right, up, forward = self.camera.basis()
        local = (np.atleast_2d(points) - centre) / half
        depth = local @ forward
        # An angled cube is wider than a face-on one, so a flat view can fill more of the canvas.
        size = min(self.width() * 0.95, float(self.height())) * (0.41 - 0.095 * self.camera.perspective) * self.camera.zoom
        shrink = 1.0 / (1.0 + self.camera.perspective * depth / 13.0)
        x = self.width() / 2 + self.camera.pan[0] + local @ right * size * shrink
        middle = self.height() * (0.5 - 0.01 * self.camera.perspective)
        y = middle + self.camera.pan[1] - local @ up * size * shrink
        return np.column_stack([x, y]), depth

    def _point(self, world) -> QtCore.QPointF:
        (x, y), = self.project(world)[0]
        return QtCore.QPointF(float(x), float(y))

    def _line(self, painter, start, end, color, width=1.0, alpha=255, style=QtCore.Qt.PenStyle.SolidLine) -> None:
        shade = QtGui.QColor(color)
        shade.setAlpha(alpha)
        painter.setPen(QtGui.QPen(shade, width, style, QtCore.Qt.PenCapStyle.RoundCap))
        painter.drawLine(self._point(start), self._point(end))

    def shadow(self, points: np.ndarray, axis: int) -> np.ndarray:
        centre, half = self.box()
        cast = np.array(np.atleast_2d(points), dtype=float)
        cast[:, axis] = centre[axis] + self.far_walls()[axis] * half
        return cast

    def step_color(self, index: int) -> QtGui.QColor:
        if self.color_mode == "fit":
            return QtGui.QColor(FIT if index in self.fit_range else INK)
        if self.color_mode == "moment":
            first = float(np.linalg.norm(self.vectors[0]))
            return ramp_color(float(np.linalg.norm(self.vectors[index])) / first if first > 0 else 0.0)
        if self.color_mode == "hemisphere":
            return QtGui.QColor(INK)
        return ramp_color(index / max(1, len(self.steps) - 1))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        self.draw(painter)
        painter.end()

    def draw(self, painter: QtGui.QPainter) -> None:
        painter.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing)
        area = QtCore.QRectF(0, 0, self.width(), self.height())
        painter.fillRect(area, QtGui.QColor(PAPER))
        self._screen, self._shadow_marks = [], []
        if not len(self.steps):
            draw_text(painter, area, "No specimen loaded", MUTED)
            return
        self._draw_walls(painter)
        if self.layers["shadows"]:
            self._draw_shadows(painter)
        self._draw_axes(painter)
        if self.layers["plane"] and self.plane is not None:
            self._draw_plane(painter)
        self._draw_guides(painter)
        self._draw_path(painter)
        self._draw_labels(painter)
        self._draw_key(painter)

    def _draw_walls(self, painter) -> None:
        """The three planes behind the data: hairline grids with the diagram's axes across them."""
        centre, half = self.box()
        sides = self.far_walls()
        tick = nice_step(2 * half, 6)
        facing = np.abs(self.camera.basis()[2])
        for axis in range(3):
            if facing[axis] < 0.03:
                continue  # edge-on
            first, second = (other for other in range(3) if other != axis)
            base = centre.copy()
            base[axis] += sides[axis] * half
            for along, across in ((first, second), (second, first)):
                low = centre[along] - half
                lines = [(index * tick, AXIS if index == 0 else GRID_LINE, 0.9 if index == 0 else 0.6)
                         for index in range(math.ceil(low / tick), math.floor((low + 2 * half) / tick) + 1)
                         if index == 0 or self.layers["grid"]]
                lines += [(low, EDGE, 0.8), (low + 2 * half, EDGE, 0.8)]
                for place, color, width in lines:
                    start, end = base.copy(), base.copy()
                    start[along] = end[along] = place
                    start[across] -= half
                    end[across] += half
                    self._line(painter, start, end, color, width)

    def _draw_shadows(self, painter) -> None:
        facing = np.abs(self.camera.basis()[2])
        for axis in range(3):
            if facing[axis] < 0.03:
                continue  # this wall is seen edge-on
            color = QtGui.QColor(HORIZONTAL if axis == 2 else VERTICAL)
            points = self.project(self.shadow(self.vectors, axis))[0]
            path = QtGui.QPolygonF([QtCore.QPointF(*map(float, point)) for point in points])
            self._shadow_marks.extend(path)
            thin = QtGui.QColor(color)
            thin.setAlpha(110)
            painter.setPen(QtGui.QPen(thin, 0.8))
            painter.drawPolyline(path)
            if self.layers["fit"] and self.segment is not None:
                start, end = self.shadow(np.array(self.segment), axis)
                self._line(painter, start, end, FIT, 1.0, 170)
            painter.setPen(QtGui.QPen(QtGui.QColor(PAPER), 0.5))
            painter.setBrush(color)
            for index, point in enumerate(path):
                radius = dot_radius(self.steps[index].error_angle, self.scale_by_csd) * 0.68
                if axis == 2:
                    painter.drawEllipse(point, radius, radius)
                else:
                    painter.drawRect(QtCore.QRectF(point.x() - radius * 0.9, point.y() - radius * 0.9,
                                                   1.8 * radius, 1.8 * radius))

    def _draw_axes(self, painter) -> None:
        centre, half = self.box()
        names = axis_names(self.coordinate_system)
        for axis in range(3):
            start, end = np.zeros(3), np.zeros(3)
            start[axis], end[axis] = centre[axis] - half, centre[axis] + half
            self._line(painter, start, end, INK, 0.9)
        set_font(painter, 9.5)
        facing = self.camera.basis()[2]
        middle = self._point(centre)
        ends = ((0, 1, names["e"]), (0, -1, names["w"]), (1, 1, names["n"]), (1, -1, names["s"]),
                (2, 1, names["up"]), (2, -1, names["down"]))
        for axis, side, name in ends:
            if abs(facing[axis]) > 0.9:
                continue  # seen end-on
            # Name each axis where it leaves the box, just beyond its tip.
            tip = np.zeros(3)
            tip[axis] = centre[axis] + side * half
            inner = tip.copy()
            inner[axis] -= side * half * 0.1
            where, before = self._point(tip), self._point(inner)
            along = where - before
            length = math.hypot(along.x(), along.y())
            along = along / length if length > 0.5 else (where - middle) / max(1.0, QtCore.QLineF(middle, where).length())
            spot = where + along * 11
            draw_text(painter, QtCore.QRectF(spot.x() - 24, spot.y() - 9, 48, 18), name, INK, halo=True)

    def _draw_plane(self, painter) -> None:
        centre, normal = self.plane
        seed = np.eye(3)[int(np.argmin(np.abs(normal)))]
        first = np.cross(normal, seed)
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        half = self.box()[1] * 0.85
        ring = [centre + half * (math.cos(t) * first + math.sin(t) * second) for t in np.linspace(0, math.tau, 121)]
        shade = QtGui.QColor(FIT)
        shade.setAlpha(22)
        painter.setBrush(shade)
        edge = QtGui.QColor(FIT)
        edge.setAlpha(150)
        painter.setPen(QtGui.QPen(edge, 0.8))
        painter.drawPolygon(QtGui.QPolygonF([self._point(point) for point in ring]))

    def _draw_guides(self, painter) -> None:
        focus = self._hovered if self._hovered is not None else self.selected
        facing = np.abs(self.camera.basis()[2])
        for index, vector in enumerate(self.vectors):
            chosen = index == focus
            if not (chosen or self.layers["drops"]):
                continue
            for axis in range(3):
                if facing[axis] < 0.03:
                    continue
                color = HORIZONTAL if axis == 2 else VERTICAL
                self._line(painter, vector, self.shadow(vector, axis)[0], color, 0.9 if chosen else 0.5,
                           230 if chosen else 70, QtCore.Qt.PenStyle.DashLine if chosen else QtCore.Qt.PenStyle.SolidLine)
        if focus is not None and focus < len(self.vectors):
            self._line(painter, np.zeros(3), self.vectors[focus], INK, 1.0)

    def _arrow(self, painter, start, end, color, width) -> None:
        a, b = self._point(start), self._point(end)
        length = QtCore.QLineF(a, b).length()
        if length < 2:
            return
        along = (b - a) / length
        across = QtCore.QPointF(-along.y(), along.x())
        size = min(11.0, length * 0.5)
        pen = QtGui.QPen(QtGui.QColor(color), width, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(a, b - along * size * 0.7)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(color))
        painter.drawPolygon(QtGui.QPolygonF([b, b - along * size + across * size * 0.25, b - along * size * 0.75,
                                             b - along * size - across * size * 0.25]))

    def _draw_path(self, painter) -> None:
        screen, depth = self.project(self.vectors)
        self._screen = [QtCore.QPointF(float(x), float(y)) for x, y in screen]
        # Far pieces first, so nearer ones cover them.
        pieces = [(float(max(depth[i], depth[i + 1])) + 1e-3, "line", i) for i in range(len(self.steps) - 1)]
        pieces += [(float(value), "dot", i) for i, value in enumerate(depth)]
        if self.layers["fit"] and self.segment is not None:
            pieces.append((float(self.project(np.mean(self.segment, axis=0))[1][0]) + 2e-3, "fit", 0))
        for _, kind, i in sorted(pieces, reverse=True):
            if kind == "fit":
                self._arrow(painter, *self.segment, FIT, 1.7)
            elif kind == "line":
                painter.setPen(QtGui.QPen(QtGui.QColor(MUTED), 1.0))
                painter.drawLine(self._screen[i], self._screen[i + 1])
            else:
                self._draw_dot(painter, i)

    def _draw_dot(self, painter, index: int) -> None:
        point, step = self._screen[index], self.steps[index]
        radius = dot_radius(step.error_angle, self.scale_by_csd)
        color = self.step_color(index)
        hollow = self.color_mode == "hemisphere" and self.vectors[index][2] > 0
        painter.setPen(QtGui.QPen(color if hollow else QtGui.QColor(PAPER), 1.2 if hollow else 0.7))
        painter.setBrush(QtGui.QColor(PAPER) if hollow else color)
        painter.drawEllipse(point, radius, radius)
        if index in (self._hovered, self.selected):
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            width = 1.4 if index == self.selected else 1.0
            for shade, size in ((PAPER, width + 2.2), (RING, width)):
                painter.setPen(QtGui.QPen(QtGui.QColor(shade), size))
                painter.drawEllipse(point, radius + 3.4, radius + 3.4)

    def _draw_labels(self, painter) -> None:
        metrics = set_font(painter, 8.5)
        always = [i for i in (self._hovered, self.selected) if i is not None and i < len(self.steps)]
        ends = list(step_label_indices(len(self.steps), self.label_mode))
        taken: list[QtCore.QRectF] = []
        marks = np.array([(point.x(), point.y()) for point in self._screen + self._shadow_marks])
        for index in dict.fromkeys(always + ends[-1:] + ends):
            text = self.steps[index].demag_label
            rect = place_label(self._screen[index], QtCore.QSizeF(metrics.size(0, text)), marks, taken, QtCore.QRectF(self.rect()))
            if rect is None:
                continue
            taken.append(rect)
            draw_text(painter, rect, text, INK if index in always else MUTED, halo=True)

    def _draw_key(self, painter) -> None:
        metrics = set_font(painter, 8.5)
        left = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        right, y = self.width() - 12.0, self.height() - 14.0

        def write(text, end):
            width = metrics.horizontalAdvance(text)
            draw_text(painter, QtCore.QRectF(end - width, y - 8, width + 2, 16), text, MUTED, align=left)
            return end - width

        if self.color_mode in {"treatment", "moment"}:
            low, high = ((self.steps[0].demag_label, self.steps[-1].demag_label) if self.color_mode == "treatment"
                         else ("0", "M / M₀  1"))
            x = write(high, right)
            bar = QtCore.QRectF(x - 88, y - 2, 80, 4)
            gradient = QtGui.QLinearGradient(bar.topLeft(), bar.topRight())
            for i, color in enumerate(STEP_RAMP):
                gradient.setColorAt(i / (len(STEP_RAMP) - 1), QtGui.QColor(color))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QBrush(gradient))
            painter.drawRect(bar)
            write(low, bar.left() - 8)
        else:
            entries = ((FIT, FIT, "In the fit"), (INK, INK, "Other steps")) if self.color_mode == "fit" else (
                (INK, INK, "Down"), (INK, PAPER, "Up"))
            for edge, fill, text in reversed(entries):
                x = write(text, right)
                painter.setPen(QtGui.QPen(QtGui.QColor(edge), 1.0))
                painter.setBrush(QtGui.QColor(fill))
                painter.drawEllipse(QtCore.QPointF(x - 9, y), 3, 3)
                right = x - 24
        if self.layers["grid"]:
            text = f"Grid {nice_step(2 * self.box()[1], 6):.3g}"
            draw_text(painter, QtCore.QRectF(12, y - 8, 120, 16), text, MUTED, align=left)


class Vector3DWidget(QtWidgets.QWidget):
    """The 3D canvas with its view buttons, colours, layers and step slider."""

    step_selected = QtCore.Signal(int)
    step_hovered = QtCore.Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._specimen: ViewerSpecimen | None = None
        self.view = Vector3DView()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        controls_row = QtWidgets.QWidget()
        controls = FlowLayout(controls_row, margin=0, h_spacing=14, v_spacing=4)  # wraps on a narrow screen
        self._view_buttons = {}
        tips = {"3D": "Turn back to the starting angle (Home, or double-click)",
                "From above": "The horizontal component: the red half of the Zijderveld diagram",
                "Looking N": "The vertical component of the N–S projection",
                "Looking W": "The vertical component of the E–W projection"}
        group = QtWidgets.QButtonGroup(self)
        for name in VIEWS:
            button = QtWidgets.QToolButton()
            button.setObjectName("viewButton")
            button.setText(name)
            button.setCheckable(True)
            button.setToolTip(tips[name])
            button.clicked.connect(lambda _checked=False, name=name: self.view.show_view(name))
            group.addButton(button)
            self._view_buttons[name] = button
        self._view_group = group
        self._view_buttons["3D"].setChecked(True)
        names = list(self._view_buttons.values())
        controls.addWidget(control_group(*names[:2]))
        controls.addWidget(control_group(*names[2:]))
        self._color = ContentComboBox()
        self._color.setAccessibleName("3D step colour")
        for text, mode in (("Colour: step order", "treatment"), ("Colour: moment left", "moment"), ("Colour: fit", "fit"),
                           ("Colour: up or down", "hemisphere")):
            self._color.addItem(text, mode)
        self._color.currentIndexChanged.connect(self._change_color)
        show = QtWidgets.QToolButton()
        show.setObjectName("viewButton")
        show.setText("Show")
        show.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(show)
        self.layer_actions = {}
        for key, text, shown in LAYERS:
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(shown)
            action.toggled.connect(lambda checked, key=key: self._set_layer(key, checked))
            self.layer_actions[key] = action
        show.setMenu(menu)
        controls.addWidget(control_group(self._color, show))
        layout.addWidget(controls_row)
        layout.addWidget(self.view, 1)

        walk = QtWidgets.QHBoxLayout()
        walk.setContentsMargins(0, 0, 0, 0)
        walk.setSpacing(8)
        self._slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._slider.setAccessibleName("Step through the demagnetization path")
        self._slider.setToolTip("Walk through the steps (, and . keys)")
        self._slider.setMinimumWidth(90)
        self._slider.setMaximumWidth(210)
        self._slider.valueChanged.connect(self.step_selected)
        self._home_key = None
        self._row: int | None = None
        self._readout = QtWidgets.QLabel()
        self._readout.setObjectName("stepReadout")
        self._readout.setMinimumWidth(40)
        self._readout.setWordWrap(True)  # a cut-off reading could be misread
        self._readout.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        credit = QtWidgets.QLabel(f"<a style='color:{MUTED}' href='{CREDIT_URL}'>After Ji-In Jung</a>")
        credit.setObjectName("cardNote")
        credit.setToolTip("This view follows the idea of Ji-In Jung's 3D Zijderveld plot.")
        credit.setOpenExternalLinks(True)
        walk.addWidget(self._slider)
        walk.addWidget(self._readout, 1)
        walk.addWidget(credit)
        layout.addLayout(walk)
        self._controls, self._walk = controls, walk

        self.menu = self.view.menu
        self.view.step_selected.connect(self.step_selected)
        self.view.step_hovered.connect(self.step_hovered)
        self.view.view_changed.connect(self._mark_view)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        # Qt leaves wrapped rows out of a minimum height, so ask for them here.
        self.setMinimumHeight(self._controls.heightForWidth(self.width()) + self.view.minimumHeight()
                              + self._walk.sizeHint().height() + 2 * self.layout().spacing())

    def _mark_view(self, name: str) -> None:
        self._view_group.setExclusive(False)
        for key, button in self._view_buttons.items():
            button.setChecked(key == name)
        self._view_group.setExclusive(True)

    def _change_color(self) -> None:
        self.view.color_mode = self._color.currentData()
        self.view.update()

    def _set_layer(self, key: str, shown: bool) -> None:
        self.view.layers[key] = shown
        self.view.update()

    def set_specimen(self, specimen: ViewerSpecimen | None, coordinate_system: str, scale_by_csd: bool,
                     fit_steps: list[MeasurementStep], include_origin: bool) -> None:
        self._specimen = specimen
        view, all_steps = self.view, specimen.steps if specimen else []
        readings = [(row, step, to_world(vector_for_step(step, coordinate_system))) for row, step in enumerate(all_steps)]
        readings = [reading for reading in readings if np.isfinite(reading[2]).all()]
        steps = [step for _, step, _ in readings]
        view.rows = [row for row, *_ in readings]
        view.steps, view.coordinate_system, view.scale_by_csd = steps, coordinate_system, scale_by_csd
        names = axis_names(coordinate_system)
        self._view_buttons["Looking N"].setText(f"Looking {names['n']}")
        self._view_buttons["Looking W"].setText(f"Looking {names['w']}")
        view.vectors = np.array([vector for *_, vector in readings]).reshape(-1, 3)
        chosen = fit_steps or steps
        places = [i for i, step in enumerate(steps) if any(step is other for other in chosen)]
        view.fit_range = range(places[0], places[-1] + 1) if places else range(0)
        segment = principal_component_segment(chosen, coordinate_system, include_origin)
        fit = principal_component_fit(chosen, coordinate_system, include_origin)
        view.segment = view.plane = None
        if segment is not None and fit is not None:
            if float(np.dot(segment[1] - segment[0], fit.direction)) < 0:
                segment = segment[::-1]
            view.segment = [to_world(point) for point in segment]
            view.plane = best_fit_plane([to_world(vector_for_step(step, coordinate_system)) for step in chosen],
                                        through_origin=include_origin)
        view._hovered = None
        # A new specimen or frame opens at its own best angle. A reload keeps the operator's angle.
        key = (specimen.name if specimen else None, coordinate_system)
        if key != self._home_key:
            self._home_key = key
            if self._view_buttons["3D"].isChecked():
                view.show_view("3D", animate=False)
        with QtCore.QSignalBlocker(self._slider):
            self._slider.setRange(0, max(0, len(all_steps) - 1))
        self._slider.setEnabled(len(all_steps) > 1)
        self.select_step(self._row if self._row is not None and self._row < len(all_steps) else None)

    def hover_step(self, index: int | None) -> None:
        self.view._hovered = self.view.rows.index(index) if index in self.view.rows else None
        self.view.update()

    def set_label_mode(self, mode: str) -> None:
        self.view.label_mode = mode
        self.view.update()

    def select_step(self, index: int | None) -> None:
        view, self._row = self.view, index
        view.selected = view.rows.index(index) if index in view.rows else None
        if index is None or self._specimen is None or index >= len(self._specimen.steps):
            self._readout.setText("Drag to turn · Scroll to zoom · Click a step")
        else:
            with QtCore.QSignalBlocker(self._slider):
                self._slider.setValue(index)
            self._readout.setText(step_text(self._specimen.steps[index], view.coordinate_system))
        view.update()


def best_fit_plane(points, *, through_origin: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """The centre and unit normal of the plane nearest the points (Kirschvink, 1980)."""
    points = np.asarray(points, dtype=float)
    if len(points) < (2 if through_origin else 3) or not np.isfinite(points).all():
        return None
    centre = np.zeros(3) if through_origin else points.mean(axis=0)
    _, spread, axes = np.linalg.svd(points - centre, full_matrices=True)
    if len(spread) < 2 or spread[0] <= 0 or spread[1] <= spread[0] * 1e-9:
        return None  # points on one line don't define a plane
    return centre, axes[2]
