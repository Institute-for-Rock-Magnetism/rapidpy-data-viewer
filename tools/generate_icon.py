from __future__ import annotations

import sys
from pathlib import Path

from PySide6 import QtCore, QtGui

RAPIDPY_ROOT = Path(__file__).resolve().parents[2]
if str(RAPIDPY_ROOT) not in sys.path:
    sys.path.insert(0, str(RAPIDPY_ROOT))

from rapidpy_common.app_icon import TileStyle, generate_icon_files, generate_icns, run_icon_cli

TILE = TileStyle(start_color="#CBB15C", end_color="#CBB15C")
FILL_RATIO = 0.76
SMALL_FILL_RATIO = 0.81


def draw_glyph(painter: QtGui.QPainter, size: float, stroke_scale: float) -> None:
    ring_color = QtGui.QColor("#E4A83C")
    panel_rect = QtCore.QRectF(140, 152, 744, 720)
    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(QtGui.QColor("#050505"))
    painter.drawRoundedRect(panel_rect, 88, 88)

    border = 28.0 * min(1.12, 0.90 + 0.10 * stroke_scale)
    inner_rect = panel_rect.adjusted(border, border, -border, -border)
    panel_gradient = QtGui.QLinearGradient(inner_rect.topLeft(), inner_rect.bottomRight())
    panel_gradient.setColorAt(0.0, QtGui.QColor("#fbf6eb"))
    panel_gradient.setColorAt(1.0, QtGui.QColor("#e7ddd0"))
    painter.setBrush(panel_gradient)
    painter.drawRoundedRect(inner_rect, 60, 60)

    plot_rect = inner_rect.adjusted(60, 96, -60, -72)
    painter.setPen(
        QtGui.QPen(
            QtGui.QColor("#1b1b1d"),
            16.0 * stroke_scale,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
        )
    )
    painter.drawLine(
        QtCore.QPointF(plot_rect.left(), plot_rect.bottom()),
        QtCore.QPointF(plot_rect.right(), plot_rect.bottom()),
    )
    painter.drawLine(
        QtCore.QPointF(plot_rect.left(), plot_rect.bottom()),
        QtCore.QPointF(plot_rect.left(), plot_rect.top()),
    )

    grid_pen = QtGui.QPen(QtGui.QColor(80, 86, 95, 64), 7.0 * min(1.25, stroke_scale))
    painter.setPen(grid_pen)
    for frac in (0.25, 0.5, 0.75):
        x = plot_rect.left() + plot_rect.width() * frac
        y = plot_rect.top() + plot_rect.height() * frac
        painter.drawLine(QtCore.QPointF(x, plot_rect.top()), QtCore.QPointF(x, plot_rect.bottom()))
        painter.drawLine(QtCore.QPointF(plot_rect.left(), y), QtCore.QPointF(plot_rect.right(), y))

    path = QtGui.QPainterPath()
    points = [
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.10, plot_rect.top() + plot_rect.height() * 0.16),
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.26, plot_rect.top() + plot_rect.height() * 0.24),
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.43, plot_rect.top() + plot_rect.height() * 0.42),
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.59, plot_rect.top() + plot_rect.height() * 0.60),
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.76, plot_rect.top() + plot_rect.height() * 0.72),
        QtCore.QPointF(plot_rect.left() + plot_rect.width() * 0.90, plot_rect.top() + plot_rect.height() * 0.82),
    ]
    path.moveTo(points[0])
    for point in points[1:]:
        path.lineTo(point)
    painter.setPen(
        QtGui.QPen(
            QtGui.QColor("#7A0219"),
            24.0 * stroke_scale,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
    )
    painter.drawPath(path)

    filled_brush = QtGui.QBrush(QtGui.QColor("#7A0219"))
    open_pen = QtGui.QPen(QtGui.QColor("#5b6570"), 14.0 * stroke_scale)
    pt_scale = min(1.22, 0.85 + 0.15 * stroke_scale)
    for index, point in enumerate(points):
        if index in (1, 3, 5):
            painter.setPen(open_pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point, 23 * pt_scale, 23 * pt_scale)
        else:
            painter.setPen(QtGui.QPen(QtGui.QColor("#7A0219"), 4))
            painter.setBrush(filled_brush)
            painter.drawEllipse(point, 19 * pt_scale, 19 * pt_scale)

    net_center = QtCore.QPointF(inner_rect.right() - 148, inner_rect.top() + 150)
    net_r = 106.0
    painter.setPen(QtGui.QPen(QtGui.QColor("#5b6570"), 12.0 * stroke_scale))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.drawEllipse(net_center, net_r, net_r)
    painter.drawLine(
        QtCore.QPointF(net_center.x() - net_r, net_center.y()),
        QtCore.QPointF(net_center.x() + net_r, net_center.y()),
    )
    painter.drawLine(
        QtCore.QPointF(net_center.x(), net_center.y() - net_r),
        QtCore.QPointF(net_center.x(), net_center.y() + net_r),
    )
    painter.setBrush(QtGui.QBrush(QtGui.QColor("#111111")))
    painter.setPen(QtGui.QPen(QtGui.QColor("#111111"), 4))
    painter.drawEllipse(QtCore.QPointF(net_center.x() - 30, net_center.y() + 20), 16 * pt_scale, 16 * pt_scale)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.setPen(QtGui.QPen(QtGui.QColor("#111111"), 10.0 * stroke_scale))
    painter.drawEllipse(QtCore.QPointF(net_center.x() + 40, net_center.y() - 32), 18 * pt_scale, 18 * pt_scale)

    highlight = points[2]
    painter.setPen(QtGui.QPen(ring_color, 16.0 * stroke_scale))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.drawEllipse(highlight, 33 * pt_scale, 33 * pt_scale)


def draw_icon(output_png: Path, output_ico: Path) -> None:
    generate_icon_files(
        output_png=output_png,
        output_ico=output_ico,
        tile=TILE,
        glyph_drawer=draw_glyph,
        fill_ratio=FILL_RATIO,
        small_fill_ratio=SMALL_FILL_RATIO,
    )


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    return run_icon_cli(
        output_png=root / "assets" / "data_viewer_icon.png",
        output_ico=root / "assets" / "data_viewer_icon.ico",
        output_icns=root / "assets" / "data_viewer_icon.icns",
        iconset_name="data_viewer",
        tile=TILE,
        glyph_drawer=draw_glyph,
        fill_ratio=FILL_RATIO,
        small_fill_ratio=SMALL_FILL_RATIO,
    )


if __name__ == "__main__":
    raise SystemExit(main())
