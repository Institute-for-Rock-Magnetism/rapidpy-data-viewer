# RapidPy DataViewer

> Part of [RAPID](https://github.com/Institute-for-Rock-Magnetism/RAPID), the IRM 2G SQUID magnetometer software. This repository is pinned in RAPID at `RapidPy/data_viewer`; build, install and test it from a RAPID checkout ([module repositories](https://github.com/Institute-for-Rock-Magnetism/RAPID/blob/main/docs/MODULE_REPOS.md)). It has its own version and releases. License: GPL-3.0.

RapidPy DataViewer is intended to stay lightweight. The goal is not to recreate the full `pmag_gui.py` or `demag_gui.py` workflow, but to give operators and students a fast live-view module they can open during measurement runs to inspect current data, check whether a directional component is emerging cleanly, and get a practical hint about the next demagnetization step.

## Current Scope

This module now supports:

- opening an individual CIT specimen file or browsing the specimens listed in a CIT-format `.sam` index
- opening a MagIC project directory that contains `measurements.txt`
- fallback loading of the older `label,n,e,u` CSV format for quick ad hoc inspection
- opening a `.sam` index while only some of its specimens have been measured
- auto-detecting the experiment type for each specimen as `AF`, `Thermal`, `AF + thermal`, or `IZZI Thellier`
- a lightweight directional workspace with:
  - 2D Zijderveld diagram with the VB6 N–S and E–W projections: horizontal component in red circles, vertical in blue squares, the fitted line in teal on both with an arrow along the fitted direction
  - 3D Zijderveld diagram: the path stands in a box and casts the same red and blue plots on its floor and walls (see below)
  - equal-area stereonet with PmagPy's ticks, the fit window and the fitted direction marked
  - intensity decay as M/M₀ against AF field or temperature, or against step number when treatments are mixed
  - one selected step, ringed in every plot and in the table; click it anywhere
  - moment susceptibility from RMG sidecars in CIT, MagIC, and RAPID archives, with measurement-order, AF field, and temperature views where supported by the readings
  - Arai-style paleointensity tab for IZZI / Thellier-style labels
- a quick next-step hint panel that suggests the next AF field, thermal step, or IZZI temperature pair and explains why
- optional scaling of point size by measurement CSD so noisier points are visually obvious
- panels that can be moved, resized, tabbed, floated and hidden, and that stay as you left them
- figures saved as SVG, PDF or 600 dpi PNG
- automatic file watching with debounced reloads for `.sam`, specimen, RMG, CSV, or `measurements.txt` updates

## 3D View

Open the **3D view** tab beside **Zijderveld**.

| To | Do |
| --- | --- |
| Turn, zoom, move | Drag, scroll, right-drag. The arrow keys also turn the box. |
| Return to the starting angle | Double-click, press Home, or choose **3D** |
| See one 2D component | **From above** is the horizontal component. **Looking N** and **Looking W** are the vertical ones. |
| Walk through the steps | Use the slider under the plot, or the `,` and `.` keys |
| Read a step | Click or hover over it. Dashed lines join it to its shadows. |
| Change the colours | By step order, by moment left, by fit window, or by up and down |
| Show or hide parts | **Show**: shadows, fit line, best-fit plane, guide lines, wall grid |

The 3D view needs no graphics driver and works offline.

## Working With The Plots

- Click a step to ring it in every plot and in the table. Pointing at a step marks it in every plot too.
- Right-click a step, in a plot or in the table, to start or end the fit there.
- Scroll to zoom and drag to move the 2D plots and the net. Double-click the net to reset it.
- Right-click a plot to save it as SVG, PDF or 600 dpi PNG, or to copy it. **File → Save figure** does the same. SVG and PDF files hold lines and text, so they stay sharp at any size and can be edited.

The equal-area net carries PmagPy's ticks: every 10° of declination on the rim and every 10° of inclination along the axes.

## Panels

Every plot, list and table is its own panel.

| To | Do |
| --- | --- |
| Move a panel | Drag its title. Drop it beside another panel, or on top of it to make tabs. |
| Resize | Drag the gap between panels |
| Float or hide | Use the buttons in its title |
| Bring one back | **Layout → Show panels** |
| Start from a ready layout | **Layout → Standard**, **2D and 3D side by side**, **Plots only** or **Single column** |

The viewer opens with the panels as you left them. A narrow window stacks them in one column, and your own layout returns when you widen it.

## Credits

- The 3D view follows the idea of [Ji-In Jung's 3D Zijderveld plot](https://www.jiinjung.io/playground/apps/zjiderveldPlot.html). This is a separate implementation.
- The red, blue and teal plot styling follows the interactive figures in [PmagPy](https://github.com/PmagPy/PmagPy) (BSD-3-Clause, PmagPy contributors).
- Line and plane fits follow Kirschvink (1980).

## Lightweight Design Decision

The viewer should remain the "open it in the middle of a run" tool:

- no full interpretation editor
- no MagIC upload workflow
- no replacement for the heavier PmagPy GUIs
- fast specimen switching and quick read-only analysis first

That keeps this app useful at the instrument while still making it easier for students to answer questions like "what temperature should I do next?" without opening the larger PmagPy stack.

## Refined Plan

### Phase 1: Real data loading

Completed.

- Reuse local RAPID readers for CIT `.sam` and specimen files.
- Add a minimal MagIC `measurements.txt` reader for the columns needed by this viewer.
- Normalize all inputs into one common per-specimen model.

### Phase 2: Fast visualization surface

Completed in the lightweight sense.

- Add specimen browsing for multi-specimen CIT or MagIC datasets.
- Add a 2D component view that keeps the conventional open/closed projection feel.
- Add a 3D Zijderveld view with a PCA fit line and drag rotation.
- Add fit-range controls so the user can evaluate a chosen interval without launching the full interpretation GUI.

### Phase 3: Experiment-aware guidance

Completed as a first-pass rule-based system.

- Detect AF, thermal, AF+thermal, and IZZI-style sequences from step labels or MagIC treatment fields.
- Suggest a likely next step using remaining intensity, recent directional change, and experiment type.
- Show the reasoning next to the suggested step so the tool teaches, not just commands.

### Phase 4: Paleointensity quicklook

Partially completed.

- IZZI-style labels now produce an Arai-style quicklook tab and a simple linear trend summary.
- This is intentionally a rapid screening view, not a full paleointensity solution or alteration test workflow.

### Phase 5: Next increments

Still to do.

- Improve MagIC IZZI parsing when treatment metadata is richer than the measurement name.
- Add more `demag_gui`-style interpretation summaries such as anchored / unanchored line options, great-circle quicklook, and additional fit diagnostics.
- Add better paleointensity checks such as pTRM check highlighting and alteration warnings.

## Machine Learning Note

Historic group data could become useful later, but it should not be the first solution.

Why not first:

- students need transparent reasoning, not a black-box temperature suggestion
- historic demagnetization decisions are usually sparse, inconsistent, and only weakly labeled unless someone curates them carefully
- rule-based advice tied to intensity decay, curvature, directional stability, and protocol type is easier to trust and debug

When ML may help:

- after there is a curated training set that records specimen type, protocol, each chosen next step, and whether the final interpretation was considered good
- as a second opinion layered on top of the rule-based hints, not as the only recommendation

In short: start with explainable heuristics, then evaluate whether a trained model adds value beyond them.

## Running

From the repo root:

```powershell
python RapidPy/data_viewer/main.py
```

Or from the module folder:

```powershell
python main.py
```

## Assets

- App icon assets are generated by `RapidPy/data_viewer/tools/generate_icon.py`.
- The current icon uses a pale goldenrod tile and a centered orange selection ring over one plotted data point.

## Validation

The current implementation is covered by focused unit tests for:

- CIT `.sam` loading
- MagIC `measurements.txt` loading
- experiment-type detection
- IZZI paleointensity quicklook generation
- PCA fit calculation
- plot geometry, 3D views, step selection and unusual readings
- vector figure export, fit limits picked from a plot, and panel layouts
- rule-based next-step suggestions
