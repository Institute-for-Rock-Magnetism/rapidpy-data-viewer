from __future__ import annotations

import math
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from PySide6 import QtCore, QtTest, QtWidgets

from data_viewer.analysis import principal_component_fit, vector_for_step
from data_viewer.app import ZijderveldWindow, _synthetic_dataset
from data_viewer.figure import figure_image, save_figure
from data_viewer.plot3d import CREDIT_URL, VIEWS, Camera, Vector3DWidget, best_fit_plane, to_world
from data_viewer.plots import IntensityWidget, StereonetWidget, ZijderveldWidget, projection_components, treatment_axis
from rapidpy_common.data_model import MeasurementStep


def steps_from(*labels: str) -> list[MeasurementStep]:
    return [MeasurementStep(label, 80 + i, 35, 80 + i, 35, (len(labels) - i) * 1e-5, 2, 80 + i, 35, 0, 0, 0)
            for i, label in enumerate(labels)]


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def widget(self, kind, steps, **options):
        widget = kind()
        self.addCleanup(widget.deleteLater)
        widget.resize(640, 480)
        specimen = replace(_synthetic_dataset().specimens[0], steps=steps)
        widget.set_specimen(specimen, options.get("frame", "geographic"), False, options.get("fit", []), False)
        return widget

    def test_treatment_axis_needs_one_kind_of_treatment(self) -> None:
        self.assertEqual(treatment_axis(steps_from("NRM", "AF50", "AF1000")), ([0.0, 5.0, 100.0], "AF field (mT)"))
        values, name = treatment_axis(steps_from("NRM", "TT150", "TT580"))
        self.assertEqual(name, "Temperature (°C)")
        np.testing.assert_allclose(values, [0, 150, 580])
        for labels in (("NRM",), ("NRM", "AF50", "TT150"), ("NRM", "ARM1000", "AF50"), ("NRM", "odd")):
            self.assertIsNone(treatment_axis(steps_from(*labels)))

    def test_fit_line_runs_along_the_fitted_direction_in_both_projections(self) -> None:
        steps = steps_from("NRM", "AF50", "AF100", "AF200")
        plot = self.widget(ZijderveldWidget, steps)
        fit = principal_component_fit(steps, "geographic")
        right, horizontal, vertical = projection_components(fit.direction)
        for line, up in ((plot._fit_line, horizontal), (plot._fit_line_v, vertical)):
            x, y = line.getData()
            drawn = np.array([x[1] - x[0], y[1] - y[0]])
            wanted = np.array([right, up])
            self.assertAlmostEqual(float(drawn @ wanted), float(np.linalg.norm(drawn) * np.linalg.norm(wanted)), places=9)
        self.assertEqual(len(plot._heads), 2)

    def test_world_frame_is_not_mirrored(self) -> None:
        north, east, up = (to_world(np.eye(3)[i]) for i in range(3))
        np.testing.assert_allclose(np.cross(east, north), up)
        for azimuth, elevation, _ in VIEWS.values():
            right, screen_up, forward = Camera(azimuth, elevation, 0).basis()
            np.testing.assert_allclose(np.cross(right, forward), screen_up, atol=1e-12)
            self.assertGreater(float(screen_up @ up) + float(screen_up @ north), 0)

    def test_flat_views_match_the_two_dimensional_plot(self) -> None:
        steps = steps_from("NRM", "AF50", "AF100", "AF200")
        view = self.widget(Vector3DWidget, steps).view
        vectors = [vector_for_step(step, "geographic") for step in steps]
        for name, projection, column in (("From above", "ns", 1), ("Looking N", "ns", 2), ("Looking W", "ew", 2)):
            view.show_view(name, animate=False)
            screen = view.project(view.vectors)[0]
            flat = np.array([projection_components(vector, projection) for vector in vectors])[:, [0, column]]
            moved, wanted = screen - screen[0], (flat - flat[0]) * [1, -1]
            scale = np.linalg.norm(moved[-1]) / np.linalg.norm(wanted[-1])
            np.testing.assert_allclose(moved, wanted * scale, atol=1e-6, err_msg=name)

    def test_box_holds_the_origin_and_shadows_lie_on_the_far_walls(self) -> None:
        view = self.widget(Vector3DWidget, steps_from("NRM", "AF50", "AF200")).view
        centre, half = view.box()
        self.assertTrue(np.all(np.abs(centre) < half))
        self.assertTrue(np.all(np.abs(view.vectors - centre) < half))
        forward = view.camera.basis()[2]
        for axis in range(3):
            shadow = view.shadow(view.vectors, axis)
            self.assertTrue(np.all((shadow[:, axis] - centre[axis]) * forward[axis] > 0))
            others = [other for other in range(3) if other != axis]
            np.testing.assert_allclose(shadow[:, others], view.vectors[:, others])

    def test_best_fit_plane(self) -> None:
        points = [(1, 0, 5), (0, 1, 5), (-1, 0, 5), (0.3, -1, 5)]
        centre, normal = best_fit_plane(points)
        self.assertAlmostEqual(centre[2], 5)
        self.assertAlmostEqual(abs(normal[2]), 1)
        self.assertIsNone(best_fit_plane([(0, 0, 0), (1, 1, 1), (2, 2, 2)]))
        self.assertIsNone(best_fit_plane([(0, 0, 1), (1, 1, 1)]))

    def test_every_view_colour_and_layer_draws_with_unusual_readings(self) -> None:
        normal = steps_from("NRM", "AF50", "AF100")
        cases = {
            "none": [], "one": normal[:1], "repeated": [normal[0]] * 3,
            "zero": [replace(step, moment=0.0) for step in normal],
            "nan": [normal[0], replace(normal[1], moment=math.nan), normal[2]],
            "tiny": [replace(step, moment=step.moment * 1e-12) for step in normal],
        }
        for name, steps in cases.items():
            with self.subTest(name):
                widget = self.widget(Vector3DWidget, steps)
                for action in widget.layer_actions.values():
                    action.setChecked(True)
                for mode in range(widget._color.count()):
                    widget._color.setCurrentIndex(mode)
                    for view in VIEWS:
                        widget.view.show_view(view, animate=False)
                        widget.select_step(0 if steps else None)
                        self.assertFalse(widget.grab().isNull())
                self.assertFalse(self.widget(ZijderveldWidget, steps).grab().isNull())
                net = StereonetWidget()
                self.addCleanup(net.deleteLater)
                net.set_show_csd(True)
                net.set_label_mode("all")
                net.set_specimen(replace(_synthetic_dataset().specimens[0], steps=steps), "geographic", False)
                net.select_step(0)
                self.assertFalse(net.grab().isNull())
                decay = IntensityWidget()
                self.addCleanup(decay.deleteLater)
                decay.set_specimen(replace(_synthetic_dataset().specimens[0], steps=steps))
                self.assertFalse(decay.grab().isNull())

    def test_a_reading_that_is_not_a_number_keeps_the_step_numbers(self) -> None:
        steps = steps_from("NRM", "AF50", "AF100")
        steps[1] = replace(steps[1], moment=math.nan)
        widget = self.widget(Vector3DWidget, steps)
        self.assertEqual(widget.view.rows, [0, 2])
        widget.select_step(2)
        self.assertEqual(widget.view.selected, 1)
        self.assertIn("AF100", widget._readout.text())
        widget.select_step(1)
        self.assertIsNone(widget.view.selected)
        self.assertIn("AF50", widget._readout.text())

    def test_drag_turns_scroll_zooms_and_a_click_selects(self) -> None:
        widget = self.widget(Vector3DWidget, steps_from("NRM", "AF50", "AF100", "AF200"))
        widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        widget.show()
        view, chosen = widget.view, []
        widget.step_selected.connect(chosen.append)
        view.grab()
        QtTest.QTest.mouseClick(view, QtCore.Qt.MouseButton.LeftButton, pos=view._screen[2].toPoint())
        self.assertEqual(chosen, [2])
        before = view.camera
        middle = view.rect().center()
        QtTest.QTest.mousePress(view, QtCore.Qt.MouseButton.LeftButton, pos=middle)
        QtTest.QTest.mouseMove(view, middle + QtCore.QPoint(40, 10))
        QtTest.QTest.mouseRelease(view, QtCore.Qt.MouseButton.LeftButton, pos=middle + QtCore.QPoint(40, 10))
        self.assertNotEqual(view.camera.azimuth, before.azimuth)
        self.assertEqual(chosen, [2])
        self.assertFalse(any(button.isChecked() for button in widget._view_buttons.values()))
        widget.select_step(2)
        QtTest.QTest.keyClick(view, QtCore.Qt.Key.Key_Period)
        self.assertEqual(chosen, [2, 3])

    def test_redraw_is_quick_enough_to_turn(self) -> None:
        widget = self.widget(Vector3DWidget, steps_from("NRM", *(f"AF{field}" for field in range(50, 2050, 50))))
        widget.layer_actions["drops"].setChecked(True)
        started = time.perf_counter()
        for _ in range(5):
            widget.view.grab()
        self.assertLess((time.perf_counter() - started) / 5, 0.25)

    def test_a_step_is_selected_everywhere(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        plots = (window._zij, window._vector3d.view, window._stereo, window._int_widget)
        chosen = [lambda: window._zij._selected, lambda: window._vector3d.view.selected,
                  lambda: window._stereo._selected, lambda: window._int_widget._selected]
        self.assertEqual(len(plots), len(chosen))
        window._table.selectRow(3)
        self.assertEqual([read() for read in chosen], [3] * 4)
        window._vector3d.view.step_selected.emit(5)
        self.assertEqual([read() for read in chosen], [5] * 4)
        self.assertEqual([item.row() for item in window._table.selectionModel().selectedRows()], [5])
        window._include_origin.toggle()  # a redraw keeps the step
        self.assertEqual([read() for read in chosen], [5] * 4)
        window._load_demo()
        window.close()

    def test_rows_stay_apart_on_a_narrow_screen(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        window._docks["3d"].raise_()
        for width in (420, 800, 1380):
            window.resize(width, 700)
            for _ in range(3):
                self.app.processEvents()
            plot = window._vector3d
            self.assertLessEqual(plot.view.geometry().bottom(), plot._slider.geometry().top(), width)
        window.close()

    def test_every_plot_saves_as_vectors(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        window._select_step(3)
        with tempfile.TemporaryDirectory() as directory:
            for plot in (window._zij._plot, window._vector3d.view, window._stereo, window._int_widget._plot):
                svg, pdf, png = (Path(directory) / f"figure.{kind}" for kind in ("svg", "pdf", "png"))
                for path in (svg, pdf, png):
                    save_figure(plot, path)
                drawing = svg.read_text(encoding="utf-8")
                name = plot.accessibleName()
                self.assertNotIn("<image", drawing, name)
                self.assertIn("<text", drawing, name)
                self.assertGreater(drawing.count("<path") + drawing.count("<circle") + drawing.count("<polyline"), 12, name)
                self.assertTrue(pdf.read_bytes().startswith(b"%PDF"), name)
                self.assertNotIn(b"/Subtype /Image", pdf.read_bytes(), name)
                self.assertEqual(figure_image(plot).width(), round(plot.width() * 600 / 96), name)
                self.assertIn(f'viewBox="0 0 {plot.width()} {plot.height()}"', drawing, name)
                self.assertGreater(png.stat().st_size, 1000, name)
            with self.assertRaises(ValueError):
                save_figure(window._stereo, Path(directory) / "figure.txt")

    def test_the_fit_can_start_and_end_at_a_step_under_the_pointer(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        self.app.processEvents()
        window._vector3d.view.grab()
        window._stereo.grab()
        where = (
            (window._vector3d.menu, window._vector3d.view._screen[2]),
            (window._stereo.menu, window._stereo._points[0]),
        )
        for menu, position in where:
            texts = [action.text() for action in menu.build(position).actions()]
            self.assertTrue(texts[0].startswith("Start the fit at"), texts)
            self.assertIn("Save figure…", texts)
        window._vector3d.menu.build(window._vector3d.view._screen[2]).actions()[0].trigger()
        self.assertEqual(window._fit_start.currentIndex(), 2)
        window._vector3d.menu.fit_edge.emit(7, "end")
        self.assertEqual(window._fit_end.currentIndex(), 7)
        self.assertEqual(window._vector3d.view.fit_range, range(2, 8))
        window.close()

    def test_hovering_marks_the_step_in_every_plot(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        window._stereo.step_hovered.emit(4)
        self.assertEqual([window._zij._hovered, window._vector3d.view._hovered, window._stereo._hovered,
                          window._int_widget._hovered], [4] * 4)
        window._zij.step_hovered.emit(None)
        self.assertIsNone(window._vector3d.view._hovered)

    def test_panels_move_hide_and_come_back_as_they_were_left(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = QtCore.QSettings(str(Path(directory) / "viewer.ini"), QtCore.QSettings.Format.IniFormat)

            def opened():
                window = ZijderveldWindow()
                self.addCleanup(window.deleteLater)
                window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
                window.restore_layout(settings)
                window.resize(1380, 860)
                window.show()
                self.app.processEvents()
                return window

            window = opened()
            self.assertGreater(len(window._docks_host.tabifiedDockWidgets(window._docks["zijderveld"])), 0)
            window._arrange("compare")
            self.app.processEvents()
            left, right = window._docks["zijderveld"].geometry(), window._docks["3d"].geometry()
            self.assertLess(left.right(), right.left())
            self.assertEqual(left.top(), right.top())
            window._docks["hint"].hide()
            window._docks["net"].setFloating(True)
            window.close()
            self.assertFalse(window._docks["net"].isVisible())  # a floating panel leaves with its window

            again = opened()
            self.assertTrue(again._docks["hint"].isHidden())
            self.assertTrue(again._docks["net"].isFloating() and again._docks["net"].isVisible())
            self.assertNotIn(again._docks["3d"], again._docks_host.tabifiedDockWidgets(again._docks["zijderveld"]))
            for name in ("standard", "plots", "stacked", "compare", "standard"):
                again._arrange(name)
                self.app.processEvents()
            self.assertFalse(again._docks["hint"].isHidden() or again._docks["net"].isFloating())
            self.assertTrue(again._docks["arai"].isHidden())  # no paleointensity data loaded
            again.close()

    def test_a_narrow_window_keeps_the_wide_layout_for_later(self) -> None:
        window = ZijderveldWindow()
        self.addCleanup(window.deleteLater)
        window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.resize(1380, 860)
        window.show()
        window._arrange("compare")
        for width in (600, 1380):
            window.resize(width, 860)
            for _ in range(3):
                self.app.processEvents()
        left, right = window._docks["zijderveld"].geometry(), window._docks["3d"].geometry()
        self.assertLess(left.right(), right.left())
        window.close()

    def test_the_view_credits_its_source(self) -> None:
        widget = self.widget(Vector3DWidget, steps_from("NRM"))
        text = " ".join(label.text() for label in widget.findChildren(QtWidgets.QLabel))
        self.assertIn("Ji-In Jung", text)
        self.assertIn(CREDIT_URL, text)


if __name__ == "__main__":
    unittest.main()
