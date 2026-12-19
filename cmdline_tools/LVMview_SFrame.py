#!/usr/bin/env python3
"""
IFSview-style SFrame viewer.

Reads LVM SFrame-like FITS with extensions:
- WAVE (nwave,)
- FLUX (nfiber, nwave) or (nwave, nfiber)
- SLITMAP table (nfiber rows) with ra/dec (preferred) or x/y alternatives

Features (IFSview-like):
- Left control panels: W1/W2 slice window, Y1/Y2 FixY, Bright/Contrast + Invert, Colormap list
- Menubar: File / Spectral Representation / Spaxel Selection / Change Colormap / Slice
- Map: scatter colored by slice value; rectangle selection to define a fiber subset
- Spectrum: single fiber or mean/overlay of selected fibers
- Slice stepping (<< >>) and play/stop

Notes:
- "Spaxel" maps to "fiber" here.
- Bright/contrast adjusts map color scaling (not flux).
- RA/Dec maps use an axes aspect of 1/cos(Dec) of the field centre, so the field keeps its shape on the sky.
- Map markers are sized to the fiber (or aperture) spacing on screen, so single-fiber frames and binned frames
  (lvmSFrame-bin-EXPNUM, hexagonal apertures of BINNED fibers) both fill the field; sizes follow zoom and resize.

Usage: python LVMview_SFrame.py [SFRAME.fits]
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
from astropy.io import fits
from astropy.table import Table

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib import cm
from matplotlib.widgets import RectangleSelector


@dataclass(frozen=True)
class BrightContrast:
    bright: float  # 0..1
    contrast: float  # 0..1

    def clamp(self) -> "BrightContrast":
        b = float(np.clip(self.bright, 0.0, 1.0))
        c = float(np.clip(self.contrast, 0.0, 1.0))
        return BrightContrast(b, c)

    def to_scale(self) -> Tuple[float, float]:
        """
        Map UI values to scaling factors.
        - contrast: 0..1 -> 0.2..3.0
        - bright:   0..1 -> -0.6..+0.6 (shift in half-range units)
        """
        c_fac = 0.2 + 2.8 * float(self.contrast)
        b_shift = -0.6 + 1.2 * float(self.bright)
        return c_fac, b_shift


class IFSViewApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("IFSview (SFrame) - Cube Explorer")
        # Bigger window at start (wide + tall)
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()

#        w = max(1600, int(sw * 0.5))
#        h = max(400, int(sh * 0.3))

#        x = max(0, int((sw - w) / 5))
#        y = max(0, int((sh - h) / 20))

        w = 2300
        h = 620
        x = 0
        y = 0
#        self.geometry(f"{w}x{h}+{x}+{y}")
        self.geometry(f"{w}x{h}")

        # Try to start maximized as well (works on many Linux WMs; harmless if ignored)
        try:
            self.state("zoomed")
        except Exception:
            pass

#        self.geometry("1600x850")

        # ---- Data holders ----
        self.path: Optional[str] = None
        self.wave: Optional[np.ndarray] = None  # (nwave,)
        self.flux: Optional[np.ndarray] = None  # (nfiber, nwave)
        self.ivar: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.slitmap: Optional[Table] = None

        # Derived
        self.slice_vals: Optional[np.ndarray] = None  # (nfiber,)
        self.visible: Optional[np.ndarray] = None  # (nfiber,) boolean
        self.selected: Optional[np.ndarray] = None  # (nfiber,) boolean selection set
        self.selected_fiber: Optional[int] = None  # clicked index

        # ---- UI state ----
        self.var_w1 = tk.DoubleVar(value=6555.0)
        self.var_w2 = tk.DoubleVar(value=6570.0)

        self.var_fix_y = tk.BooleanVar(value=False)
        self.var_y1 = tk.DoubleVar(value=-1.0)
        self.var_y2 = tk.DoubleVar(value=1.0)

        self.var_only_science = tk.BooleanVar(value=True)

        self.var_bright = tk.DoubleVar(value=0.5)
        self.var_contrast = tk.DoubleVar(value=0.5)
        self.var_invert = tk.BooleanVar(value=False)

        self.var_spec_mode = tk.StringVar(value="single")  # single|mean|overlay
        self.var_enable_rectsel = tk.BooleanVar(value=False)

        self._colormaps = self._build_colormap_list()
        self._cmap_index = max(0, self._colormaps.index("Spectral") if "Spectral" in self._colormaps else 0)
        self.var_cmap = tk.StringVar(value=self._colormaps[self._cmap_index])

        # ---- Playback ----
        self._playing = False
        self._play_after_id: Optional[str] = None
        self._play_fps = 12.0

        # ---- Matplotlib artifacts ----
        self.fig_map: Optional[Figure] = None
        self.ax_map = None
        self._map_has_drawn = False
        self._map_default_xlim = None
        self._map_default_ylim = None
        self._map_scatter = None
        self._map_sel_scatter = None
        self._map_click_scatter = None



        self.canvas_map: Optional[FigureCanvasTkAgg] = None
        self._map_artist = None
        self._map_cbar = None
        self._rect_selector: Optional[RectangleSelector] = None

        self.fig_spec: Optional[Figure] = None
        self.ax_spec = None
        self.canvas_spec: Optional[FigureCanvasTkAgg] = None

        self.status: Optional[ttk.Label] = None

        self._spec_keep_view = False
        self._spec_user_xlim = None
        self._spec_user_ylim = None
        self._spec_programmatic_draw = False
        self._spec_user_has_zoomed = False

        self._ax_cbar = None

        self._onmove_active = False
        self._onmove_last_idx = None
        self._onmove_after_id = None
        self._onmove_min_interval_ms = 60  # tweak for responsiveness vs CPU

        # Map marker sizes (points^2)
        self.map_s_main = 18
        self.map_s_sel = 70
        self.map_s_click = 160



        self._build_ui()
        self._bind_traces()

    def _on_spec_limits_changed(self, _ax) -> None:
        """
        Persist user zoom/pan limits.

        Why: xlim/ylim_changed fires after toolbar zoom/pan actually applies limits.
        """
        if self.ax_spec is None:
            return
        if self._spec_programmatic_draw:
            return

        # Only store when real data is plotted (avoid storing 0..1 empty defaults).
        if len(self.ax_spec.lines) == 0:
            return

        x0, x1 = self.ax_spec.get_xlim()
        y0, y1 = self.ax_spec.get_ylim()

        # Ignore the default empty-axes limits (common when nothing plotted yet)
        if 0.0 <= x0 <= 0.01 and 0.99 <= x1 <= 1.01:
            return

        self._spec_user_xlim = (x0, x1)
        self._spec_user_ylim = (y0, y1)
        self._spec_user_has_zoomed = True
        self._spec_keep_view = True



    def _compute_map_limits(self, x: np.ndarray, y: np.ndarray, vis: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
        xv = x[vis]
        yv = y[vis]
        xmin, xmax = float(np.nanmin(xv)), float(np.nanmax(xv))
        ymin, ymax = float(np.nanmin(yv)), float(np.nanmax(yv))

        dx = max(xmax - xmin, 1e-12)
        dy = max(ymax - ymin, 1e-12)
        pad_x = 0.03 * dx
        pad_y = 0.03 * dy
        return (xmin - pad_x, xmax + pad_x), (ymin - pad_y, ymax + pad_y)

    def _marker_area(self, x: np.ndarray, y: np.ndarray, vis: np.ndarray) -> float:
        """Marker area (points^2) whose diameter is the median nearest-neighbour spacing on screen."""
        pts = np.column_stack([x[vis], y[vis]])
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 2:
            return float(self.map_s_main)
        self.ax_map.apply_aspect()
        pix = self.ax_map.transData.transform(pts)
        nn = np.empty(len(pix))
        for i0 in range(0, len(pix), 500):
            d = np.hypot(*(pix[i0:i0 + 500, None, :] - pix[None, :, :]).transpose(2, 0, 1))
            d[d == 0] = np.inf
            nn[i0:i0 + 500] = d.min(axis=1)
        diameter_pt = float(np.median(nn[np.isfinite(nn)])) * 72.0 / self.fig_map.dpi
        return max(diameter_pt, 2.0) ** 2

    def _apply_marker_sizes(self) -> None:
        if self._map_scatter is None or self.slitmap is None or self.visible is None:
            return
        try:
            x, y, _, _ = self._get_xy()
        except Exception:
            return
        area = self._marker_area(x, y, self.visible)
        self._map_scatter.set_sizes([area])
        if self._map_sel_scatter is not None:
            self._map_sel_scatter.set_sizes([area])
        if self._map_click_scatter is not None:
            self._map_click_scatter.set_sizes([1.4 * area])

    def _on_map_view_change(self, *_args) -> None:
        if getattr(self, "_marker_after_id", None) is not None:
            return

        def _do() -> None:
            self._marker_after_id = None
            self._apply_marker_sizes()
            if self.canvas_map is not None:
                self.canvas_map.draw_idle()

        self._marker_after_id = self.after_idle(_do)

    # ------------------------- UI -------------------------

    def _build_ui(self) -> None:
        self._build_menubar()

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=10)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(self, padding=6)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        # ---- Left controls (IFSview-like) ----
        ttk.Button(left, text="Open SFrame FITS…", command=self.open_file).pack(fill="x", pady=(0, 10))

        ttk.Checkbutton(
            left,
            text="Only science fibers (targettype=='science')",
            variable=self.var_only_science,
            command=self.refresh_all,
        ).pack(anchor="w", pady=(0, 10))

        # Plotting Range (W1/W2)
        rng = ttk.LabelFrame(left, text="Plotting Range", padding=10)
        rng.pack(fill="x", pady=(0, 10))

        row = ttk.Frame(rng)
        row.pack(fill="x")
        ttk.Label(row, text="W1=").pack(side="left")
        ttk.Entry(row, textvariable=self.var_w1, width=10).pack(side="left", padx=(4, 12))
        ttk.Label(row, text="W2=").pack(side="left")
        ttk.Entry(row, textvariable=self.var_w2, width=10).pack(side="left", padx=(4, 0))

        btns = ttk.Frame(rng)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="SET", command=self.refresh_all).pack(side="left", expand=True, fill="x", padx=(0, 6))
        ttk.Button(btns, text="<<", command=self.slice_prev).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text=">>", command=self.slice_next).pack(side="left")

        # Plotting Yrange
        yr = ttk.LabelFrame(left, text="Plotting Yrange", padding=10)
        yr.pack(fill="x", pady=(0, 10))

        rowy = ttk.Frame(yr)
        rowy.pack(fill="x")
        ttk.Label(rowy, text="Y1=").pack(side="left")
        ttk.Entry(rowy, textvariable=self.var_y1, width=10).pack(side="left", padx=(4, 12))
        ttk.Label(rowy, text="Y2=").pack(side="left")
        ttk.Entry(rowy, textvariable=self.var_y2, width=10).pack(side="left", padx=(4, 0))

        rowy2 = ttk.Frame(yr)
        rowy2.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(rowy2, text="Fix Y", variable=self.var_fix_y, command=self.draw_spectrum).pack(side="left")
        ttk.Button(rowy2, text="SET", command=self.draw_spectrum).pack(side="right")

        # Bright/Contrast
        bc = ttk.LabelFrame(left, text="Bright/Contrast", padding=10)
        bc.pack(fill="x", pady=(0, 10))

        ttk.Label(bc, text="Bright=").pack(anchor="w")
        ttk.Scale(bc, from_=0.0, to=1.0, variable=self.var_bright, command=lambda _v: self.draw_map()).pack(
            fill="x", pady=(0, 6)
        )
        ttk.Label(bc, text="Contrast=").pack(anchor="w")
        ttk.Scale(bc, from_=0.0, to=1.0, variable=self.var_contrast, command=lambda _v: self.draw_map()).pack(
            fill="x", pady=(0, 6)
        )

        rowbc = ttk.Frame(bc)
        rowbc.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(rowbc, text="Invert", variable=self.var_invert, command=self.draw_map).pack(side="left")
        ttk.Button(rowbc, text="SET", command=self.draw_map).pack(side="right")

        # Colormap list (like IFSview listbox)
        cmf = ttk.LabelFrame(left, text="Color Map", padding=10)
        cmf.pack(fill="x", expand=False, pady=(0, 4))

        self._cmap_listbox = tk.Listbox(cmf, height=4, exportselection=False)
        for name in self._colormaps:
            self._cmap_listbox.insert(tk.END, name)
        self._cmap_listbox.selection_set(self._cmap_index)
        self._cmap_listbox.see(self._cmap_index)
        self._cmap_listbox.pack(side="left", fill="x", expand=True)

        sb = ttk.Scrollbar(cmf, orient="vertical", command=self._cmap_listbox.yview)
        sb.pack(side="right", fill="y")
        self._cmap_listbox.configure(yscrollcommand=sb.set)
        self._cmap_listbox.bind("<<ListboxSelect>>", self._on_cmap_listbox_select)

        ttk.Separator(left).pack(fill="x", pady=10)
        self.status = ttk.Label(left, text="Open an SFrame to start.", wraplength=280, justify="left")
        self.status.pack(fill="x")

        # ---- Right plots ----
        # ---- Right plots (HORIZONTAL: map LEFT, spec RIGHT) ----
        panes = ttk.Panedwindow(right, orient=tk.HORIZONTAL)
        panes.grid(row=0, column=0, rowspan=2, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        map_frame = ttk.Frame(panes)
        spec_frame = ttk.Frame(panes)

        panes.add(map_frame, weight=1)   # square-ish
        panes.add(spec_frame, weight=3)  # wide

        # ---- MAP (left) ----
        map_frame.rowconfigure(0, weight=0)
        map_frame.rowconfigure(1, weight=1)
        map_frame.columnconfigure(0, weight=1)

        self.fig_map = Figure(figsize=(6, 6), dpi=100)   # square figure
        self.ax_map = self.fig_map.add_subplot(111)

        # Reserve a thin horizontal colorbar area above the map axes
        pos = self.ax_map.get_position().frozen()

        cbar_h = 0.030  # height of the colorbar axis (figure fraction)
        gap = 0.010     # gap between colorbar and map

        self.ax_map.set_position([pos.x0, pos.y0, pos.width, pos.height - (cbar_h + gap)])
        pos2 = self.ax_map.get_position().frozen()

        self._ax_cbar = self.fig_map.add_axes([pos2.x0, pos2.y0 + pos2.height + gap, pos2.width, cbar_h])
        self._ax_cbar.set_axis_off()  # hide until we create the colorbar
        # Cache original positions to keep layout stable
        self._map_ax_pos0 = self.ax_map.get_position().frozen()
        self._map_cax_pos0 = self._ax_cbar.get_position().frozen()



        self.ax_map.set_aspect("equal", adjustable="box")  # keep map square in data units

        # Cache original axes rectangle after ax exists (for your "no shrinking plot area" fix)
        #self._map_ax_pos0 = self.ax_map.get_position().frozen()

        self.canvas_map = FigureCanvasTkAgg(self.fig_map, master=map_frame)
        NavigationToolbar2Tk(self.canvas_map, map_frame).pack(side=tk.TOP, fill=tk.X)
        self.canvas_map.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ---- SPEC (right) ----
        spec_frame.rowconfigure(0, weight=0)
        spec_frame.rowconfigure(1, weight=1)
        spec_frame.columnconfigure(0, weight=1)

        self.fig_spec = Figure(figsize=(10, 4), dpi=100)  # wide figure
        self.ax_spec = self.fig_spec.add_subplot(111)
        #self.ax_spec.callbacks.connect("xlim_changed", self._on_spec_limits_changed)
        #self.ax_spec.callbacks.connect("ylim_changed", self._on_spec_limits_changed)

        self.canvas_spec = FigureCanvasTkAgg(self.fig_spec, master=spec_frame)
        self.canvas_spec.mpl_connect("button_release_event", self._on_spec_user_interaction)
        self.canvas_spec.mpl_connect("scroll_event", self._on_spec_user_interaction)

        #self.canvas_spec.mpl_connect("button_release_event", self._on_spec_view_change)
        #self.canvas_spec.mpl_connect("scroll_event", self._on_spec_view_change)
        #self.canvas_spec.mpl_connect("draw_event", self._on_spec_draw_event)

        #NavigationToolbar2Tk(self.canvas_spec, spec_frame).pack(side=tk.TOP, fill=tk.X)
        toolbar_spec = NavigationToolbar2Tk(self.canvas_spec, spec_frame)


        ttk.Button(toolbar_spec, text="Reset Zoom", command=self.reset_spec_zoom).pack(
            side=tk.TOP, anchor="e", padx=6, pady=(2, 0)
        )
        toolbar_spec.pack(side=tk.TOP, fill=tk.X)


        self.canvas_spec.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Interactions
        self.canvas_map.mpl_connect("button_press_event", self.on_map_click)
        self.canvas_map.mpl_connect("button_press_event", self._on_map_button_press)
        self.canvas_map.mpl_connect("button_release_event", self._on_map_button_release)
        self.canvas_map.mpl_connect("motion_notify_event", self._on_map_motion)
        self.canvas_map.mpl_connect("resize_event", self._on_map_view_change)
        self.ax_map.callbacks.connect("xlim_changed", self._on_map_view_change)
        self.ax_map.callbacks.connect("ylim_changed", self._on_map_view_change)





        # Optional: set initial sash after geometry is ready (keeps map closer to square)




        def _enforce_ratio(_evt=None):
            try:
                total = panes.winfo_width()
                if total <= 0:
                    return
                max_map = int(total * 0.25)  # map <= 25% => spec >= 75% (>=3x)
                cur = panes.sashpos(0)
                if cur > max_map:
                    panes.sashpos(0, max_map)
            except Exception:
                pass

        panes.bind("<Configure>", _enforce_ratio)

        def _init_sash():
            try:
                total = panes.winfo_width()
                # give map about 40% of width; tweak to taste
                panes.sashpos(0, int(total * 0.25))
            except Exception:
                pass

        self.after(200, _init_sash)

    def _toolbar_busy(self) -> bool:
        tb = getattr(self.canvas_map, "toolbar", None)
        mode = getattr(tb, "mode", "")
        return bool(mode)  # "", "pan/zoom", "zoom rect", etc.


    def _on_map_button_press(self, event) -> None:
        if event.inaxes != self.ax_map:
            return

        # Middle button starts OnMove
        if event.button == 2 and not self._toolbar_busy():
            self._onmove_active = True
            self._onmove_last_idx = None
            self._update_spectrum_from_motion(event)


    def _on_map_button_release(self, event) -> None:
        if event.button == 2:
            self._onmove_active = False


    def _on_map_motion(self, event) -> None:
        if not self._onmove_active:
            return
        if event.inaxes != self.ax_map:
            return
        if self._toolbar_busy():
            return
        self._update_spectrum_from_motion(event)

    def _update_spectrum_from_motion(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        if self.slitmap is None or self.visible is None:
            return

        # Throttle: coalesce multiple motion events
        if self._onmove_after_id is not None:
            return

        def _do() -> None:
            self._onmove_after_id = None
            if not self._onmove_active:
                return
            if event.xdata is None or event.ydata is None:
                return
            if self.slitmap is None or self.visible is None:
                return

            try:
                x, y, _, _ = self._get_xy()
            except Exception:
                return

            vis = self.visible
            if not np.any(vis):
                return

            dx = x[vis] - float(event.xdata)
            dy = y[vis] - float(event.ydata)
            j = int(np.argmin(dx * dx + dy * dy))
            idx_all = int(np.where(vis)[0][j])

            # Avoid redraw if we’re still on the same fiber
            if idx_all == self._onmove_last_idx:
                return

            self._onmove_last_idx = idx_all
            self.selected_fiber = idx_all

            # Update map marker + spectrum
            self.draw_map()
            self.draw_spectrum()

        self._onmove_after_id = self.after(self._onmove_min_interval_ms, _do)





    def _on_spec_user_interaction(self, event) -> None:
        if self.ax_spec is None or self.canvas_spec is None:
            return
        if self._spec_programmatic_draw:
            return
        if event.inaxes != self.ax_spec:
            return
        if len(self.ax_spec.lines) == 0:
            return

        # Store *after* the toolbar finishes applying the zoom/pan.
        def _store() -> None:
            if self.ax_spec is None or self._spec_programmatic_draw:
                return
            if len(self.ax_spec.lines) == 0:
                return
            x0, x1 = self.ax_spec.get_xlim()
            y0, y1 = self.ax_spec.get_ylim()

            # Ignore empty/default limits
            if 0.0 <= x0 <= 0.01 and 0.99 <= x1 <= 1.01:
                return

            self._spec_user_xlim = (x0, x1)
            self._spec_user_ylim = (y0, y1)
            self._spec_keep_view = True
            self._spec_user_has_zoomed = True

        self.after_idle(_store)



    def reset_spec_zoom(self) -> None:
        self._spec_keep_view = False
        self._spec_user_has_zoomed = False
        self._spec_user_xlim = None
        self._spec_user_ylim = None
        self.draw_spectrum()


    def _build_menubar(self) -> None:
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open…", command=self.open_file)
        file_menu.add_separator()
        file_menu.add_command(label="Save JPG…", command=self.save_jpg)
        file_menu.add_command(label="Save PDF…", command=self.save_pdf)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.destroy)
        menubar.add_cascade(label="File", menu=file_menu)

        spec_menu = tk.Menu(menubar, tearoff=0)
        spec_menu.add_radiobutton(label="Single", variable=self.var_spec_mode, value="single", command=self.draw_spectrum)
        spec_menu.add_radiobutton(label="Mean (selection)", variable=self.var_spec_mode, value="mean", command=self.draw_spectrum)
        spec_menu.add_radiobutton(label="Overlay (selection)", variable=self.var_spec_mode, value="overlay", command=self.draw_spectrum)
        menubar.add_cascade(label="Spectral Representation", menu=spec_menu)

        sel_menu = tk.Menu(menubar, tearoff=0)
        sel_menu.add_command(label="Clear", command=self.clear_selection)
        sel_menu.add_command(label="Select All", command=self.select_all)
        sel_menu.add_separator()
        sel_menu.add_checkbutton(
            label="Rectangle Select",
            variable=self.var_enable_rectsel,
            command=self._toggle_rectangle_selector,
        )
        menubar.add_cascade(label="Spaxel Selection", menu=sel_menu)

        cmap_menu = tk.Menu(menubar, tearoff=0)
        cmap_menu.add_command(label=">>", command=self.next_colormap)
        cmap_menu.add_command(label="<<", command=self.prev_colormap)
        cmap_menu.add_command(label="First", command=self.first_colormap)
        cmap_menu.add_command(label="Last", command=self.last_colormap)
        menubar.add_cascade(label="Change Colormap", menu=cmap_menu)

        slice_menu = tk.Menu(menubar, tearoff=0)
        slice_menu.add_command(label=">>", command=self.slice_next)
        slice_menu.add_command(label="<<", command=self.slice_prev)
        slice_menu.add_separator()
        slice_menu.add_command(label="Play/Stop", command=self.toggle_play)
        menubar.add_cascade(label="Slice", menu=slice_menu)

        self.config(menu=menubar)

    def _bind_traces(self) -> None:
        # Keep changes responsive without forcing "SET" everywhere.
        for var in (self.var_w1, self.var_w2):
            var.trace_add("write", lambda *_: self._debounced_refresh_all())

    # ------------------------- IO -------------------------

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select SFrame FITS",
            filetypes=[("FITS files", "*.fits *.fit *.fz"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.load_sframe(path)
            self._post_load_init()
            self.refresh_all()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def load_sframe(self, path: str) -> None:
        with fits.open(path, memmap=True) as hdul:
            primary_header = hdul[0].header.copy()
            wave = np.array(hdul["WAVE"].data, dtype=float)
            slitmap = Table(hdul["SLITMAP"].data)

            flux_hdu = hdul["FLUX"].data
            arr = np.array(flux_hdu, dtype=float)

            nf = len(slitmap)
            if arr.ndim != 2:
                raise ValueError(f"FLUX must be 2D, got shape={arr.shape}")

            if arr.shape[0] == nf:
                flux = arr
            elif arr.shape[1] == nf:
                flux = arr.T
            else:
                raise ValueError(f"Cannot match FLUX shape {arr.shape} to SLITMAP rows {nf}")

            ivar = None
            if "IVAR" in hdul:
                iv = np.array(hdul["IVAR"].data, dtype=float)
                ivar = iv if iv.shape == flux.shape else (iv.T if iv.T.shape == flux.shape else None)

            mask = None
            if "MASK" in hdul:
                mk = np.array(hdul["MASK"].data)
                mask = mk if mk.shape == flux.shape else (mk.T if mk.T.shape == flux.shape else None)

        self.path = path
        self.wave = wave
        self.flux = flux
        self.ivar = ivar
        self.mask = mask
        self.slitmap = slitmap
        self.binned = int(primary_header.get("BINNED", 1) or 1)

    def _post_load_init(self) -> None:
        assert self.wave is not None and self.slitmap is not None
        wmin, wmax = float(np.nanmin(self.wave)), float(np.nanmax(self.wave))
        w1 = float(np.clip(self.var_w1.get(), wmin, wmax))
        w2 = float(np.clip(self.var_w2.get(), wmin, wmax))
        if w2 <= w1:
            w2 = min(wmax, w1 + 10.0)
        self.var_w1.set(w1)
        self.var_w2.set(w2)

        nf = len(self.slitmap)
        self.visible = np.ones(nf, dtype=bool)
        self.selected = np.zeros(nf, dtype=bool)
        self.selected_fiber = None

        if self.status is not None:
            kind = (f"Apertures: {nf} ({self.binned}-fiber hexagons)" if getattr(self, "binned", 1) > 1
                    else f"Fibers: {nf}")
            self.status.config(text=f"Loaded: {os.path.basename(self.path or '')}\n{kind}  Wave: {len(self.wave)}")
        try:
            x, y, _, _ = self._get_xy()
            xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
            ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
            dx = max(xmax - xmin, 1e-12)
            dy = max(ymax - ymin, 1e-12)
            pad_x = 0.03 * dx
            pad_y = 0.03 * dy
            self._map_default_xlim = (xmin - pad_x, xmax + pad_x)
            self._map_default_ylim = (ymin - pad_y, ymax + pad_y)
        except Exception:
            self._map_default_xlim = None
            self._map_default_ylim = None
        self._map_has_drawn = False


    # ------------------------- Selection / slicing -------------------------

    def compute_visible(self) -> np.ndarray:
        assert self.slitmap is not None
        vis = np.ones(len(self.slitmap), dtype=bool)
        if self.var_only_science.get() and "targettype" in self.slitmap.colnames:
            tt = np.array(self.slitmap["targettype"])
            if tt.dtype.kind in ("S", "O"):
                tt = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in tt])
            vis &= (tt == "science")
        return vis

    def compute_slice_vals(self) -> np.ndarray:
        assert self.wave is not None and self.flux is not None

        w1 = float(self.var_w1.get())
        w2 = float(self.var_w2.get())
        if w2 <= w1:
            raise ValueError("W2 must be > W1")

        idx = (self.wave >= w1) & (self.wave <= w2)
        if not np.any(idx):
            raise ValueError("No wavelengths inside [W1, W2].")

        if self.mask is None:
            return np.nanmean(self.flux[:, idx], axis=1)

        m = self.mask[:, idx]
        good = (m == 0)
        with np.errstate(invalid="ignore"):
            num = np.nansum(self.flux[:, idx] * good, axis=1)
            den = np.sum(good, axis=1)
            den = np.where(den == 0, np.nan, den)
            return num / den

    def refresh_all(self) -> None:
        if self.slitmap is None:
            return
        try:
            self.visible = self.compute_visible()
            self.slice_vals = self.compute_slice_vals()
        except Exception as e:
            messagebox.showerror("Slice error", str(e))
            return

        if self.selected is None or len(self.selected) != len(self.visible):
            self.selected = np.zeros_like(self.visible, dtype=bool)

        self.draw_map()
        self.draw_spectrum()

    # ------------------------- Map rendering -------------------------

    def _get_xy(self) -> Tuple[np.ndarray, np.ndarray, str, str]:
        assert self.slitmap is not None
        cols = set(self.slitmap.colnames)

        if {"ra", "dec"} <= cols:
            x = np.array(self.slitmap["ra"], dtype=float)
            y = np.array(self.slitmap["dec"], dtype=float)
            return x, y, "RA (deg)", "Dec (deg)"

        if {"x", "y"} <= cols:
            x = np.array(self.slitmap["x"], dtype=float)
            y = np.array(self.slitmap["y"], dtype=float)
            return x, y, "x", "y"

        raise ValueError("SLITMAP missing ra/dec (preferred) or x/y columns.")

    def _current_cmap(self):
        name = self.var_cmap.get()
        cmap = matplotlib.colormaps[name]
        if self.var_invert.get():
            cmap = cmap.reversed()
        return cmap

    def _map_limits_from_bc(self, vals: np.ndarray) -> Tuple[float, float]:
        bc = BrightContrast(self.var_bright.get(), self.var_contrast.get()).clamp()
        c_fac, b_shift = bc.to_scale()

        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            return 0.0, 1.0

        lo, hi = np.percentile(finite, [5.0, 95.0])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
            if hi <= lo:
                return lo - 1.0, hi + 1.0

        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        half = max(half, 1e-12)

        half2 = half / c_fac
        center2 = center + (b_shift * half)

        vmin = center2 - half2
        vmax = center2 + half2
        if vmax <= vmin:
            vmax = vmin + 1e-6
        return float(vmin), float(vmax)

    def draw_map(self) -> None:
        if self.ax_map is None or self.canvas_map is None or self.fig_map is None:
            return

        if self.slitmap is None or self.slice_vals is None or self.visible is None:
            self.ax_map.clear()
            self.ax_map.set_position(self._map_ax_pos0)  # keep layout stable
            self.ax_map.text(
                0.5, 0.5, "Open an SFrame FITS…",
                ha="center", va="center", transform=self.ax_map.transAxes
            )
            if self._map_cbar is not None:
                self._map_cbar = None
            self._map_scatter = None
            self.canvas_map.draw()
            return

        try:
            x, y, xl, yl = self._get_xy()
        except Exception as e:
            self.ax_map.clear()
            self.ax_map.set_position(self._map_ax_pos0)
            self.ax_map.text(0.5, 0.5, str(e), ha="center", va="center", transform=self.ax_map.transAxes)
            self.canvas_map.draw()
            return

        vis = self.visible
        vals = self.slice_vals

        # RA/Dec: one degree of RA spans cos(Dec) degrees on the sky; scale the axes so the field keeps its shape.
        aspect = 1.0
        if xl.startswith("RA") and np.any(np.isfinite(y[vis])):
            aspect = 1.0 / max(np.cos(np.radians(float(np.nanmedian(y[vis])))), 1e-3)
        self.ax_map.set_aspect(aspect, adjustable="box")

        cmap = self._current_cmap()
        vmin, vmax = self._map_limits_from_bc(vals[vis])
        (xlim0, xlim1), (ylim0, ylim1) = self._compute_map_limits(x, y, vis)

        # Ensure axes area stays constant (colorbar updates can move it)
        self.ax_map.set_position(self._map_ax_pos0)
        self.ax_map.set_autoscale_on(False)

        # --- Create scatter once, then update ---
        if self._map_scatter is None:
            self.ax_map.clear()
            self.ax_map.set_position(self._map_ax_pos0)

            self._map_scatter = self.ax_map.scatter(
                x[vis], y[vis],
                c=vals[vis],
                s=self.map_s_main,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )

            # Create colorbar ONCE
            if self._map_cbar is not None:
                self._map_cbar = None

            # Create TOP colorbar ONCE (horizontal)
            self._ax_cbar.set_axis_on()
            self._ax_cbar.set_position(self._map_cax_pos0)

            self._map_cbar = self.fig_map.colorbar(
                self._map_scatter,
                cax=self._ax_cbar,
                orientation="horizontal",
            )

            # label + ticks on top
            self._map_cbar.set_label("Slice value", labelpad=6)
            self._map_cbar.ax.xaxis.set_ticks_position("top")
            self._map_cbar.ax.xaxis.set_label_position("top")
            self._map_cbar.ax.tick_params(
                top=True,
                bottom=False,
                labeltop=True,
                labelbottom=False
            )
#            self._ax_cbar.xaxis.set_ticks_position("top")
#            self._ax_cbar.xaxis.set_label_position("top")


            self.ax_map.set_xlabel(xl)
            self.ax_map.set_ylabel(yl)

        else:
            # Update existing artists (no clear, no new colorbar)
            self._map_scatter.set_offsets(np.column_stack([x[vis], y[vis]]))
            self._map_scatter.set_array(vals[vis])
            self._map_scatter.set_cmap(cmap)
            self._map_scatter.set_clim(vmin, vmax)

            if self._map_cbar is not None:
                self._map_cbar.update_normal(self._map_scatter)
                self._map_cbar.set_label("Slice value", labelpad=6)
                self._map_cbar.ax.xaxis.set_ticks_position("top")
                self._map_cbar.ax.xaxis.set_label_position("top")
                self._map_cbar.ax.tick_params(
                    top=True,
                    bottom=False,
                    labeltop=True,
                    labelbottom=False
                )

        # Selection overlay (update/create)
        if self.selected is not None:
            sel = self.selected & vis
            if np.any(sel):
                if self._map_sel_scatter is None:
                    self._map_sel_scatter = self.ax_map.scatter(
                        x[sel], y[sel],
                        s=self.map_s_sel,
                        facecolors="none",
                        edgecolors="k",
                        linewidths=1.0,
                    )
                else:
                    self._map_sel_scatter.set_offsets(np.column_stack([x[sel], y[sel]]))
            else:
                if self._map_sel_scatter is not None:
                    self._map_sel_scatter.remove()
                    self._map_sel_scatter = None

        # Click marker overlay (update/create)
        if self.selected_fiber is not None and 0 <= self.selected_fiber < len(x) and vis[self.selected_fiber]:
            cx, cy = float(x[self.selected_fiber]), float(y[self.selected_fiber])
            if self._map_click_scatter is None:
                self._map_click_scatter = self.ax_map.scatter(
                    [cx], [cy],
                    s=self.map_s_click,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.6,
                )
            else:
                self._map_click_scatter.set_offsets([[cx, cy]])
        else:
            if self._map_click_scatter is not None:
                self._map_click_scatter.remove()
                self._map_click_scatter = None

        self.ax_map.set_xlim(xlim0, xlim1)
        self.ax_map.set_ylim(ylim0, ylim1)
        self.ax_map.set_title(f"Slice [{self.var_w1.get():.2f}, {self.var_w2.get():.2f}]")
        self._apply_marker_sizes()

        self.canvas_map.draw()
        self._ensure_rectangle_selector()






    def _selected_indices(self) -> np.ndarray:
        if self.selected is None or self.visible is None:
            return np.array([], dtype=int)
        idx = np.where(self.selected & self.visible)[0]
        return idx.astype(int)

    def draw_spectrum(self) -> None:
        if self.ax_spec is None or self.canvas_spec is None:
            return

        prev_xlim = prev_ylim = None
        if getattr(self, "_spec_keep_view", False):
            prev_xlim = getattr(self, "_spec_user_xlim", None)
            prev_ylim = getattr(self, "_spec_user_ylim", None)

        self._spec_programmatic_draw = True
        try:
            self.ax_spec.clear()

            if self.wave is None or self.flux is None:
                self.ax_spec.text(
                    0.5, 0.5, "Open an SFrame FITS…",
                    ha="center", va="center", transform=self.ax_spec.transAxes
                )
                self.canvas_spec.draw()
                return

            mode = self.var_spec_mode.get()
            sel_idx = self._selected_indices()

            if mode == "single":
                if self.selected_fiber is None:
                    self.ax_spec.text(
                        0.5, 0.5, "Click a point to show spectrum",
                        ha="center", va="center", transform=self.ax_spec.transAxes
                    )
                    self.canvas_spec.draw()
                    return
                y = self.flux[int(self.selected_fiber), :]
                self.ax_spec.plot(self.wave, y, linewidth=1.2)
                self.ax_spec.set_title(f"Spectrum (fiber {self.selected_fiber})")

            elif mode == "mean":
                if sel_idx.size == 0:
                    self.ax_spec.text(
                        0.5, 0.5, "Select fibers (rectangle) to show mean spectrum",
                        ha="center", va="center", transform=self.ax_spec.transAxes
                    )
                    self.canvas_spec.draw()
                    return
                y = np.nanmean(self.flux[sel_idx, :], axis=0)
                self.ax_spec.plot(self.wave, y, linewidth=1.4)
                self.ax_spec.set_title(f"Mean spectrum (N={sel_idx.size})")

            elif mode == "overlay":
                if sel_idx.size == 0:
                    self.ax_spec.text(
                        0.5, 0.5, "Select fibers (rectangle) to overlay spectra",
                        ha="center", va="center", transform=self.ax_spec.transAxes
                    )
                    self.canvas_spec.draw()
                    return
                max_lines = 40
                for fi in sel_idx[:max_lines]:
                    self.ax_spec.plot(self.wave, self.flux[int(fi), :], linewidth=0.8, alpha=0.5)
                self.ax_spec.set_title(f"Overlay spectra (showing {min(sel_idx.size, max_lines)}/{sel_idx.size})")
            else:
                self.ax_spec.text(
                    0.5, 0.5, f"Unknown mode: {mode}",
                    ha="center", va="center", transform=self.ax_spec.transAxes
                )
                self.canvas_spec.draw()
                return

            w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
            if w2 > w1:
                self.ax_spec.axvspan(w1, w2, alpha=0.15)

            self.ax_spec.set_xlabel("Wavelength")
            self.ax_spec.set_ylabel("Flux")

            if self._spec_user_has_zoomed and prev_xlim is not None:
                self.ax_spec.set_xlim(prev_xlim)

            if self.var_fix_y.get():
                y1, y2 = float(self.var_y1.get()), float(self.var_y2.get())
                if y2 <= y1:
                    y2 = y1 + 1e-6
                self.ax_spec.set_ylim(y1, y2)
            else:
                if self._spec_user_has_zoomed and prev_ylim is not None:
                    self.ax_spec.set_ylim(prev_ylim)


            self.canvas_spec.draw()

        finally:
            self._spec_programmatic_draw = False



    def draw_spectrum_old(self) -> None:
        if self.ax_spec is None or self.canvas_spec is None:
            return

        # ---- preserve current user view (zoom/pan) if enabled ----
        prev_xlim = prev_ylim = None
        if getattr(self, "_spec_keep_view", False):
            prev_xlim = getattr(self, "_spec_user_xlim", None)
            prev_ylim = getattr(self, "_spec_user_ylim", None)

        self.ax_spec.clear()

        if self.wave is None or self.flux is None:
            self.ax_spec.text(
                0.5, 0.5, "Open an SFrame FITS…",
                ha="center", va="center", transform=self.ax_spec.transAxes
            )
            self.canvas_spec.draw()
            return

        mode = self.var_spec_mode.get()
        sel_idx = self._selected_indices()

        if mode == "single":
            if self.selected_fiber is None:
                self.ax_spec.text(
                    0.5, 0.5, "Click a point to show spectrum",
                    ha="center", va="center", transform=self.ax_spec.transAxes
                )
                self.canvas_spec.draw()
                return

            y = self.flux[int(self.selected_fiber), :]
            self.ax_spec.plot(self.wave, y, linewidth=1.2)
            self.ax_spec.set_title(f"Spectrum (fiber {self.selected_fiber})")

        elif mode == "mean":
            if sel_idx.size == 0:
                self.ax_spec.text(
                    0.5, 0.5, "Select fibers (rectangle) to show mean spectrum",
                    ha="center", va="center", transform=self.ax_spec.transAxes
                )
                self.canvas_spec.draw()
                return

            y = np.nanmean(self.flux[sel_idx, :], axis=0)
            self.ax_spec.plot(self.wave, y, linewidth=1.4)
            self.ax_spec.set_title(f"Mean spectrum (N={sel_idx.size})")

        elif mode == "overlay":
            if sel_idx.size == 0:
                self.ax_spec.text(
                    0.5, 0.5, "Select fibers (rectangle) to overlay spectra",
                    ha="center", va="center", transform=self.ax_spec.transAxes
                )
                self.canvas_spec.draw()
                return

            max_lines = 40
            for fi in sel_idx[:max_lines]:
                self.ax_spec.plot(self.wave, self.flux[int(fi), :], linewidth=0.8, alpha=0.5)
            self.ax_spec.set_title(f"Overlay spectra (showing {min(sel_idx.size, max_lines)}/{sel_idx.size})")

        else:
            self.ax_spec.text(
                0.5, 0.5, f"Unknown mode: {mode}",
                ha="center", va="center", transform=self.ax_spec.transAxes
            )
            self.canvas_spec.draw()
            return

        # Highlight W1/W2 region
        w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
        if w2 > w1:
            self.ax_spec.axvspan(w1, w2, alpha=0.15)

        self.ax_spec.set_xlabel("Wavelength")
        self.ax_spec.set_ylabel("Flux")

        # ---- Apply Y limits: Fix Y overrides any remembered Y zoom ----

        # Restore user zoom/pan only after user actually zoomed
        if self._spec_user_has_zoomed and prev_xlim is not None:
            self.ax_spec.set_xlim(prev_xlim)

        if self.var_fix_y.get():
            y1, y2 = float(self.var_y1.get()), float(self.var_y2.get())
            if y2 <= y1:
                y2 = y1 + 1e-6
            self.ax_spec.set_ylim(y1, y2)
        else:
            if self._spec_user_has_zoomed and prev_ylim is not None:
                self.ax_spec.set_ylim(prev_ylim)





#        if self.var_fix_y.get():
#            y1, y2 = float(self.var_y1.get()), float(self.var_y2.get())
#            if y2 <= y1:
#                y2 = y1 + 1e-6
#            self.ax_spec.set_ylim(y1, y2)
#        else:
#            # If user zoomed before, restore Y
#            if getattr(self, "_spec_keep_view", False) and prev_ylim is not None:
#                self.ax_spec.set_ylim(prev_ylim)
#
#        # ---- Restore X zoom if user zoomed before ----
#        if getattr(self, "_spec_keep_view", False) and prev_xlim is not None:
#            self.ax_spec.set_xlim(prev_xlim)

        self.canvas_spec.draw()



    def draw_spectrum_old(self) -> None:
        if self.ax_spec is None or self.canvas_spec is None:
            return
        prev_xlim = prev_ylim = None
        if self._spec_keep_view and self.ax_spec is not None:
            prev_xlim = self._spec_user_xlim
            prev_ylim = self._spec_user_ylim

        self.ax_spec.clear()




        if self.wave is None or self.flux is None:
            self.ax_spec.text(0.5, 0.5, "Open an SFrame FITS…", ha="center", va="center", transform=self.ax_spec.transAxes)
            self.canvas_spec.draw()
            return

        mode = self.var_spec_mode.get()
        sel_idx = self._selected_indices()

        if mode == "single":
            if self.selected_fiber is None:
                self.ax_spec.text(0.5, 0.5, "Click a point to show spectrum", ha="center", va="center", transform=self.ax_spec.transAxes)
                self.canvas_spec.draw()
                return
            y = self.flux[int(self.selected_fiber), :]
            self.ax_spec.plot(self.wave, y, linewidth=1.2)
            self.ax_spec.set_title(f"Spectrum (fiber {self.selected_fiber})")

        elif mode == "mean":
            if sel_idx.size == 0:
                self.ax_spec.text(0.5, 0.5, "Select fibers (rectangle) to show mean spectrum", ha="center", va="center", transform=self.ax_spec.transAxes)
                self.canvas_spec.draw()
                return
            y = np.nanmean(self.flux[sel_idx, :], axis=0)
            self.ax_spec.plot(self.wave, y, linewidth=1.4)
            self.ax_spec.set_title(f"Mean spectrum (N={sel_idx.size})")

        elif mode == "overlay":
            if sel_idx.size == 0:
                self.ax_spec.text(0.5, 0.5, "Select fibers (rectangle) to overlay spectra", ha="center", va="center", transform=self.ax_spec.transAxes)
                self.canvas_spec.draw()
                return
            max_lines = 40
            for i, fi in enumerate(sel_idx[:max_lines]):
                self.ax_spec.plot(self.wave, self.flux[fi, :], linewidth=0.8, alpha=0.5)
            self.ax_spec.set_title(f"Overlay spectra (showing {min(sel_idx.size, max_lines)}/{sel_idx.size})")

        else:
            self.ax_spec.text(0.5, 0.5, f"Unknown mode: {mode}", ha="center", va="center", transform=self.ax_spec.transAxes)

        # Highlight W1/W2 region
        w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
        if w2 > w1:
            self.ax_spec.axvspan(w1, w2, alpha=0.15)

        self.ax_spec.set_xlabel("Wavelength")
        self.ax_spec.set_ylabel("Flux")

        # Y limits
        if self.var_fix_y.get():
            y1, y2 = float(self.var_y1.get()), float(self.var_y2.get())
            if y2 <= y1:
                y2 = y1 + 1e-6
            self.ax_spec.set_ylim(y1, y2)

        # Keep user zoom/pan unless Fix Y is enabled
        if self._spec_keep_view and prev_xlim is not None:
            self.ax_spec.set_xlim(prev_xlim)

        if not self.var_fix_y.get():
            if self._spec_keep_view and prev_ylim is not None:
                self.ax_spec.set_ylim(prev_ylim)
        else:
            # your existing Fix Y logic should run (and override y-limits)
            pass


        self.canvas_spec.draw()

    # ------------------------- Interactions -------------------------

    def on_map_click(self, event) -> None:
        if self.slitmap is None or self.visible is None:
            return
        if event.inaxes != self.ax_map or event.xdata is None or event.ydata is None:
            return

        try:
            x, y, _, _ = self._get_xy()
        except Exception:
            return

        vis = self.visible
        dx = x[vis] - float(event.xdata)
        dy = y[vis] - float(event.ydata)
        j = int(np.argmin(dx * dx + dy * dy))
        idx_all = int(np.where(vis)[0][j])

        self.selected_fiber = idx_all
        self.draw_map()
        self.draw_spectrum()

    def _toggle_rectangle_selector(self) -> None:
        self._ensure_rectangle_selector(force=True)

    def _ensure_rectangle_selector(self, force: bool = False) -> None:
        if self.canvas_map is None or self.ax_map is None:
            return

        enable = bool(self.var_enable_rectsel.get())

        if self._rect_selector is not None and (force or not enable):
            try:
                self._rect_selector.set_active(False)
            except Exception:
                pass
            self._rect_selector = None

        if not enable:
            self.canvas_map.draw_idle()
            return

        if self._rect_selector is None:
            self._rect_selector = RectangleSelector(
                self.ax_map,
                onselect=self._on_rectangle_select,
                useblit=False,
                button=[1],
                interactive=True,
                spancoords="data",
                drag_from_anywhere=True,
            )
        self._rect_selector.set_active(True)
        self.canvas_map.draw_idle()

    def _on_rectangle_select(self, eclick, erelease) -> None:
        if self.slitmap is None or self.visible is None:
            return
        if eclick.xdata is None or eclick.ydata is None or erelease.xdata is None or erelease.ydata is None:
            return

        try:
            x, y, _, _ = self._get_xy()
        except Exception:
            return

        x0, x1 = sorted([float(eclick.xdata), float(erelease.xdata)])
        y0, y1 = sorted([float(eclick.ydata), float(erelease.ydata)])

        vis = self.visible
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & vis

        if self.selected is None or len(self.selected) != len(inside):
            self.selected = np.zeros_like(inside, dtype=bool)

        # Shift adds, plain replaces
        if self._is_shift_pressed():
            self.selected |= inside
        else:
            self.selected = inside

        self.draw_map()
        if self.var_spec_mode.get() in ("mean", "overlay"):
            self.draw_spectrum()

    def _is_shift_pressed(self) -> bool:
        # Tk doesn't expose modifier state reliably across backends; keep it simple.
        return False

    # ------------------------- Menubar actions -------------------------

    def clear_selection(self) -> None:
        if self.selected is not None:
            self.selected[:] = False
        self.draw_map()
        if self.var_spec_mode.get() in ("mean", "overlay"):
            self.draw_spectrum()

    def select_all(self) -> None:
        if self.visible is None:
            return
        self.selected = self.visible.copy()
        self.draw_map()
        if self.var_spec_mode.get() in ("mean", "overlay"):
            self.draw_spectrum()
    def _build_colormap_list(self) -> list[str]:
        """
        Robust colormap name discovery across Matplotlib versions.

        Why: Matplotlib >= 3.8 removed/changed some legacy registries (e.g. cm.cmap_d).
        """
        names: list[str] = []

        # New API (preferred)
        try:
            import matplotlib as mpl

            # mpl.colormaps is a ColormapRegistry in modern Matplotlib
            if hasattr(mpl, "colormaps"):
                names = list(mpl.colormaps)
        except Exception:
            names = []

        # Fallback: pyplot helper
        if not names:
            try:
                import matplotlib.pyplot as plt

                if hasattr(plt, "colormaps"):
                    names = list(plt.colormaps())
            except Exception:
                names = []

        # Fallback: older internal dict
        if not names:
            try:
                from matplotlib import cm

                if hasattr(cm, "datad"):
                    names = list(cm.datad.keys())
            except Exception:
                names = []

        if not names:
            # Last-resort minimal set
            names = ["viridis", "plasma", "inferno", "magma", "Spectral", "RdYlGn", "gray"]

        # De-dupe, sort, and filter
        names = sorted(set(str(n) for n in names))
        deny = {"flag", "prism", "nipy_spectral"}  # noisy defaults
        names = [n for n in names if n not in deny and not n.endswith("_r")]

        # Prefer some common maps near the top
        preferred = ["Spectral", "RdYlGn", "viridis", "plasma", "inferno", "magma", "gray"]
        for p in reversed(preferred):
            if p in names:
                names.remove(p)
                names.insert(0, p)

        return names

    def _build_colormap_list_junk(self) -> list[str]:
        names = sorted({*cm.cmap_d.keys(), *cm._colormaps.keys()}) if hasattr(cm, "_colormaps") else sorted(cm.cmap_d.keys())
        # Keep only common, user-friendly ones (but still broad)
        deny = {"flag", "prism", "nipy_spectral"}  # noisy defaults
        out = [n for n in names if n not in deny and not n.endswith("_r")]
        # Ensure some classics exist
        for must in ["viridis", "plasma", "inferno", "magma", "Spectral", "RdYlGn"]:
            if must in out:
                out.remove(must)
                out.insert(0, must)
        return out

    def _sync_cmap_listbox(self) -> None:
        name = self.var_cmap.get()
        if name in self._colormaps:
            self._cmap_index = self._colormaps.index(name)
            self._cmap_listbox.selection_clear(0, tk.END)
            self._cmap_listbox.selection_set(self._cmap_index)
            self._cmap_listbox.see(self._cmap_index)

    def _on_cmap_listbox_select(self, _evt=None) -> None:
        sel = self._cmap_listbox.curselection()
        if not sel:
            return
        self._cmap_index = int(sel[0])
        self.var_cmap.set(self._colormaps[self._cmap_index])
        self.draw_map()

    def next_colormap(self) -> None:
        self._cmap_index = (self._cmap_index + 1) % len(self._colormaps)
        self.var_cmap.set(self._colormaps[self._cmap_index])
        self._sync_cmap_listbox()
        self.draw_map()

    def prev_colormap(self) -> None:
        self._cmap_index = (self._cmap_index - 1) % len(self._colormaps)
        self.var_cmap.set(self._colormaps[self._cmap_index])
        self._sync_cmap_listbox()
        self.draw_map()

    def first_colormap(self) -> None:
        self._cmap_index = 0
        self.var_cmap.set(self._colormaps[self._cmap_index])
        self._sync_cmap_listbox()
        self.draw_map()

    def last_colormap(self) -> None:
        self._cmap_index = len(self._colormaps) - 1
        self.var_cmap.set(self._colormaps[self._cmap_index])
        self._sync_cmap_listbox()
        self.draw_map()

    def slice_next(self) -> None:
        if self.wave is None:
            return
        w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
        step = max(w2 - w1, 1e-6)
        wmax = float(np.nanmax(self.wave))
        nw1 = min(wmax - 1e-6, w1 + step)
        nw2 = min(wmax, w2 + step)
        if nw2 <= nw1:
            return
        self.var_w1.set(nw1)
        self.var_w2.set(nw2)
        self.refresh_all()

    def slice_prev(self) -> None:
        if self.wave is None:
            return
        w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
        step = max(w2 - w1, 1e-6)
        wmin = float(np.nanmin(self.wave))
        nw1 = max(wmin, w1 - step)
        nw2 = max(wmin + 1e-6, w2 - step)
        if nw2 <= nw1:
            return
        self.var_w1.set(nw1)
        self.var_w2.set(nw2)
        self.refresh_all()

    def toggle_play(self) -> None:
        self._playing = not self._playing
        if self._playing:
            self._play_loop()
        else:
            if self._play_after_id is not None:
                try:
                    self.after_cancel(self._play_after_id)
                except Exception:
                    pass
            self._play_after_id = None

    def _play_loop(self) -> None:
        if not self._playing:
            return
        self.slice_next()
        delay_ms = int(1000.0 / max(self._play_fps, 1.0))
        self._play_after_id = self.after(delay_ms, self._play_loop)

    # ------------------------- Save figures -------------------------

    def save_jpg(self) -> None:
        if self.fig_map is None or self.fig_spec is None:
            return
        base = os.path.splitext(os.path.basename(self.path or "IFSview"))[0]
        path = filedialog.asksaveasfilename(
            title="Save JPG (map+spec)",
            defaultextension=".jpg",
            initialfile=f"{base}_IFSview.jpg",
            filetypes=[("JPG", "*.jpg"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._save_combined(path, fmt="jpg")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    def save_pdf(self) -> None:
        if self.fig_map is None or self.fig_spec is None:
            return
        base = os.path.splitext(os.path.basename(self.path or "IFSview"))[0]
        path = filedialog.asksaveasfilename(
            title="Save PDF (map+spec)",
            defaultextension=".pdf",
            initialfile=f"{base}_IFSview.pdf",
            filetypes=[("PDF", "*.pdf"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self._save_combined(path, fmt="pdf")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    def _save_combined(self, path: str, fmt: str) -> None:
        """
        Save both panels into a single file by rendering them side-by-side into a temporary Figure.
        """
        assert self.fig_map is not None and self.fig_spec is not None

        combo = Figure(figsize=(12, 5), dpi=150)
        ax1 = combo.add_subplot(1, 2, 1)
        ax2 = combo.add_subplot(1, 2, 2)

        # Re-draw by copying artists is fragile; simplest: re-render from data/state.
        # Map
        if self.slitmap is not None and self.slice_vals is not None and self.visible is not None:
            x, y, xl, yl = self._get_xy()
            vis = self.visible
            vals = self.slice_vals
            cmap = self._current_cmap()
            vmin, vmax = self._map_limits_from_bc(vals[vis])
            sc = ax1.scatter(x[vis], y[vis], c=vals[vis], s=8, cmap=cmap, vmin=vmin, vmax=vmax)
            ax1.set_xlabel(xl)
            ax1.set_ylabel(yl)
            ax1.set_title(f"Slice [{self.var_w1.get():.2f}, {self.var_w2.get():.2f}]")
            combo.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04, label="Slice value")
            if self.selected is not None:
                sel = self.selected & vis
                if np.any(sel):
                    ax1.scatter(x[sel], y[sel], s=35, facecolors="none", edgecolors="k", linewidths=1.0)

        # Spectrum
        if self.wave is not None and self.flux is not None:
            mode = self.var_spec_mode.get()
            sel_idx = self._selected_indices()

            if mode == "single" and self.selected_fiber is not None:
                ax2.plot(self.wave, self.flux[int(self.selected_fiber), :], linewidth=1.1)
                ax2.set_title(f"Spectrum (fiber {self.selected_fiber})")
            elif mode == "mean" and sel_idx.size > 0:
                ax2.plot(self.wave, np.nanmean(self.flux[sel_idx, :], axis=0), linewidth=1.2)
                ax2.set_title(f"Mean spectrum (N={sel_idx.size})")
            elif mode == "overlay" and sel_idx.size > 0:
                for fi in sel_idx[:40]:
                    ax2.plot(self.wave, self.flux[int(fi), :], linewidth=0.7, alpha=0.5)
                ax2.set_title(f"Overlay spectra (N={sel_idx.size})")
            else:
                ax2.text(0.5, 0.5, "No spectrum to show", ha="center", va="center", transform=ax2.transAxes)

            w1, w2 = float(self.var_w1.get()), float(self.var_w2.get())
            if w2 > w1:
                ax2.axvspan(w1, w2, alpha=0.15)

            ax2.set_xlabel("Wavelength")
            ax2.set_ylabel("Flux")
            if self.var_fix_y.get():
                y1, y2 = float(self.var_y1.get()), float(self.var_y2.get())
                if y2 <= y1:
                    y2 = y1 + 1e-6
                ax2.set_ylim(y1, y2)

        combo.tight_layout()
        combo.savefig(path, format=fmt)

        if self.status is not None:
            self.status.config(text=(self.status.cget("text") + f"\nSaved: {path}"))

    # ------------------------- Misc -------------------------

    def _debounced_refresh_all(self) -> None:
        # Avoid too many redraws when user types quickly.
        if hasattr(self, "_refresh_after_id") and self._refresh_after_id is not None:
            try:
                self.after_cancel(self._refresh_after_id)
            except Exception:
                pass
        self._refresh_after_id = self.after(250, self.refresh_all)


def main() -> None:
    import sys
    app = IFSViewApp()
    if len(sys.argv) > 1:
        def _open() -> None:
            try:
                app.load_sframe(sys.argv[1])
                app._post_load_init()
                app.refresh_all()
            except Exception as e:
                messagebox.showerror("Load error", str(e))
        app.after(100, _open)
    app.mainloop()


if __name__ == "__main__":
    main()
