"""
Houdini 20.5 NodeForge Shelf Tool — Quick Studio Render (PBR Software Renderer).
Renders the selected SOP, selected OBJ(s), or entire visible scene straight from the
active Viewport camera (or auto-framed 3/4 orbit) to a crisp denoised/SSAA PNG image
without needing Karma/Mantra licenses!
"""

import os
import sys
import time
import math
import datetime
import hou

try:
    from hutil.Qt import QtWidgets, QtCore
except ImportError:
    from PySide2 import QtWidgets, QtCore

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import studio_render


def _get_active_viewport_camera():
    """Extract exact (cam_pos, cam_target, cam_up, fov_deg) from Houdini's active SceneViewer."""
    if not hou.isUIAvailable():
        return None
    try:
        viewer = hou.ui.paneTabOfType(hou.paneTabType.SceneViewer)
        if viewer is None:
            return None
        vp = viewer.curViewport()
        if vp is None:
            return None
        xform = vp.viewTransform()
        # Camera position in world space
        eye = hou.Vector3(0.0, 0.0, 0.0) * xform
        # Camera looks along -Z in local camera space; +Y is up
        fwd = (hou.Vector3(0.0, 0.0, -1.0) * xform) - eye
        up = (hou.Vector3(0.0, 1.0, 0.0) * xform) - eye
        if fwd.length() < 1e-6:
            return None
        fwd = fwd.normalized()
        up = up.normalized() if up.length() > 1e-6 else hou.Vector3(0.0, 1.0, 0.0)

        # Estimate look-at distance (use pivot if available, else 10.0)
        dist = 10.0
        try:
            piv = vp.viewPivot()
            d = (piv - eye).dot(fwd)
            if d > 0.1:
                dist = d
        except Exception:
            pass
        target = eye + fwd * dist

        # Exact vertical FOV from attached camera OR Houdini's viewport defaultCamera()
        fov_deg = 29.5  # True Houdini default 50mm/41.42mm vertical FOV at 16:9
        try:
            res_vp = vp.resolutionInPixels()
            aspect = float(res_vp[0]) / max(1.0, float(res_vp[1]))
            cam = vp.camera()
            if cam is not None and cam.parm("focal") and cam.parm("aperture"):
                focal = float(cam.parm("focal").eval())
                aper = float(cam.parm("aperture").eval())
                vert_aper = aper / max(0.1, aspect)
                fov_deg = math.degrees(2.0 * math.atan(vert_aper / max(0.1, 2.0 * focal)))
            else:
                dcam = vp.defaultCamera()
                if dcam is not None:
                    focal = float(dcam.focalLength())
                    aper = float(dcam.aperture())
                    vert_aper = aper / max(0.1, aspect)
                    fov_deg = math.degrees(2.0 * math.atan(vert_aper / max(0.1, 2.0 * focal)))
        except Exception:
            pass

        return (
            (eye.x(), eye.y(), eye.z()),
            (target.x(), target.y(), target.z()),
            (up.x(), up.y(), up.z()),
            max(15.0, min(95.0, fov_deg)),
        )
    except Exception:
        return None


def _gather_visible_obj_geos(container=None):
    """Recursively collect all visible geometry-bearing OBJ nodes under `/obj` (including inside subnets)."""
    if container is None:
        container = hou.node("/obj")
    if container is None:
        return []
    found = []
    for n in container.children():
        if n.name().startswith("tmp_studio_render") or n.name().startswith("tmp_render_prep"):
            continue
        try:
            if not n.isDisplayFlagSet():
                continue
        except Exception:
            continue
        tname = n.type().name()
        if tname == "subnet":
            found.extend(_gather_visible_obj_geos(n))
            continue
        try:
            disp = n.renderNode() if hasattr(n, "renderNode") and n.renderNode() is not None else (
                n.displayNode() if hasattr(n, "displayNode") else None
            )
        except Exception:
            disp = None
        if disp is not None:
            found.append(n)
    return found


def _collect_render_target(scope="visible"):
    """
    Determine which geometry to render based on `scope`:
      - "visible": if inside a SOP network -> current SOP display node;
                   at /obj -> ALL visible geometry objects in the scene!
      - "selected": only currently selected SOP or OBJ node(s) (falls back to visible if nothing selected).
    """
    sel = list(hou.selectedNodes())
    pane = hou.ui.paneTabOfType(hou.paneTabType.NetworkEditor) if hou.isUIAvailable() else None
    pwd = pane.pwd() if pane is not None else hou.node("/obj")

    if scope == "selected" and sel:
        first = sel[0]
        if first.type().category() == hou.sopNodeTypeCategory():
            return first, None, first.name()
        obj_geos = []
        for n in sel:
            if n.type().category() != hou.objNodeTypeCategory():
                continue
            if n.type().name() == "subnet":
                obj_geos.extend(_gather_visible_obj_geos(n))
            elif hasattr(n, "displayNode") and n.displayNode() is not None:
                obj_geos.append(n)
        if obj_geos:
            lbl = obj_geos[0].name() if len(obj_geos) == 1 else f"selected_{len(obj_geos)}_objs"
            return _make_temp_merge(obj_geos), None, lbl

    # Inside a SOP network -> render selected SOP (if scope=="selected") or display SOP
    if pwd is not None and pwd.childTypeCategory() == hou.sopNodeTypeCategory():
        disp = pwd.displayNode()
        if disp is not None:
            return disp, None, pwd.name()

    # All visible geometry objects in /obj
    vis_geos = _gather_visible_obj_geos(hou.node("/obj"))
    if vis_geos:
        lbl = vis_geos[0].name() if len(vis_geos) == 1 else f"scene_{len(vis_geos)}_objs"
        return _make_temp_merge(vis_geos), None, lbl
    return None, None, ""


def _make_temp_merge(obj_nodes):
    """Create a temporary /obj geo container merging all given OBJ nodes in world space."""
    obj = hou.node("/obj")
    tmp = obj.createNode("geo", "tmp_studio_render_merge")
    merge = tmp.createNode("merge", "merge_all")
    in_idx = 0
    for onode in obj_nodes:
        disp = None
        try:
            disp = onode.displayNode()
        except Exception:
            disp = None
        if disp is None:
            continue
        om = tmp.createNode("object_merge", f"in_{in_idx}")
        om.parm("objpath1").set(disp.path())
        om.parm("xformtype").set(1)  # Into This Object (world coordinates!)
        merge.setInput(in_idx, om)
        in_idx += 1
    return merge


def _default_output_path(label="render"):
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (label or "render"))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hip_path = hou.hipFile.path()
    if hip_path and not hip_path.endswith("untitled.hip"):
        base_dir = os.path.dirname(hip_path)
    else:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        od_desktop = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
        base_dir = od_desktop if os.path.exists(od_desktop) else desktop
    return os.path.join(base_dir, f"studio_{safe}_{stamp}.png")


_DIALOG_REF = None


class StudioRenderDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        if parent is None and hou.isUIAvailable():
            parent = hou.qt.mainWindow()
        super(StudioRenderDialog, self).__init__(parent)
        self.setWindowTitle("NodeForge — Quick Studio Render (PBR)")
        self.setMinimumWidth(460)
        self.setWindowFlags(self.windowFlags() | QtCore.Qt.Window)
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        info = QtWidgets.QLabel(
            "Рендерит выделенную SOP/OBJ ноду (или всю видимую сцену) в студийный PNG\n"
            "с тенями, SSAO и PBR-материалами прямо из Houdini (без лицензии Karma/Mantra)."
        )
        info.setStyleSheet("color: #b8c2d0; font-size: 12px;")
        layout.addWidget(info)

        # GPU Hardware Status Badge
        gpu_info = studio_render.get_gpu_info()
        if gpu_info.get("available"):
            gpu_txt = f"⚡ GPU ускорение доступно: {gpu_info['renderer']} (OpenGL {gpu_info['version'].split()[0]})"
            gpu_style = "color: #7ee787; font-size: 11px; font-weight: bold; padding: 4px 8px; background: #192b1e; border-radius: 4px;"
        else:
            gpu_txt = f"CPU режим (GPU недоступен: {gpu_info.get('error', 'no OpenGL 3.3')})"
            gpu_style = "color: #d29922; font-size: 11px; padding: 4px 8px; background: #2b2416; border-radius: 4px;"
        gpu_lbl = QtWidgets.QLabel(gpu_txt)
        gpu_lbl.setStyleSheet(gpu_style)
        layout.addWidget(gpu_lbl)

        # Native Houdini Scene Lights Status Badge
        sl_info = studio_render.extract_scene_lights()
        if sl_info["total_count"] > 0:
            lt_txt = f"💡 Родной свет сцены (/obj): {sl_info['total_count']} ({sl_info['summary']})"
            lt_style = "color: #ffd670; font-size: 11px; font-weight: bold; padding: 4px 8px; background: #2b2514; border-radius: 4px;"
        else:
            lt_txt = "💡 Родных источников света в /obj нет — используется встроенный 3-точечный свет"
            lt_style = "color: #9fb0c8; font-size: 11px; padding: 4px 8px; background: #1d232d; border-radius: 4px;"
        lt_lbl = QtWidgets.QLabel(lt_txt)
        lt_lbl.setStyleSheet(lt_style)
        layout.addWidget(lt_lbl)

        form = QtWidgets.QFormLayout()
        form.setSpacing(8)

        # Render scope (All visible scene vs Selected only — with live object counts!)
        n_vis = len(_gather_visible_obj_geos(hou.node("/obj")))
        sel_nodes = list(hou.selectedNodes())
        n_sel = len(sel_nodes)
        self.scope_combo = QtWidgets.QComboBox()
        self.scope_combo.addItems([
            f"Вся видимая сцена ({n_vis} объ.)",
            f"Только выделенное ({n_sel} нод)",
        ])
        # Default to Selected ONLY if user is inside a SOP network with a SOP selected;
        # at /obj default to ALL visible objects so nothing on screen is silently skipped!
        if sel_nodes and sel_nodes[0].type().category() == hou.sopNodeTypeCategory():
            self.scope_combo.setCurrentIndex(1)
        else:
            self.scope_combo.setCurrentIndex(0)
        form.addRow("Объекты:", self.scope_combo)

        # Render backend
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.addItems([
            "Авто (GPU OpenGL → CPU)",
            "Только GPU (OpenGL 3.3)",
            "Только CPU (NumPy)",
        ])
        form.addRow("Движок (Backend):", self.backend_combo)

        # Lighting mode
        self.light_combo = QtWidgets.QComboBox()
        self.light_combo.addItems([
            "Авто (Родной свет /obj → Студия)",
            "Только родной свет сцены (/obj)",
            "Свет сцены + студийная подсветка (Hybrid)",
            "Встроенный студийный свет (3-Point)",
        ])
        form.addRow("Освещение:", self.light_combo)

        # Camera mode
        self.cam_combo = QtWidgets.QComboBox()
        self.cam_combo.addItems([
            "Текущий Viewport (как на экране)",
            "Авто-орбита 3/4 (вокруг объекта)",
            "Авто-орбита сверху-сбоку (40°)",
        ])
        form.addRow("Камера:", self.cam_combo)

        # Material preset
        self.mat_combo = QtWidgets.QComboBox()
        self.mat_combo.addItems([
            "Матовый / Архитектура (cd_matte)",
            "Глянцевый пластик / LEGO (cd_plastic)",
            "Металл / Шестерёнки (gear_metal)",
            "Custom PBR (Cd + pbr_rough/pbr_metal)",
        ])
        form.addRow("Материал:", self.mat_combo)

        # Resolution presets (up to 4K UHD / 4K DCI + square & vertical formats)
        self._res_presets = [
            ("1280 × 720 (HD 16:9)", (1280, 720)),
            ("1000 × 660 (README)", (1000, 660)),
            ("1600 × 900 (HD+ 16:9)", (1600, 900)),
            ("1920 × 1080 (Full HD 16:9)", (1920, 1080)),
            ("2560 × 1440 (2K QHD 16:9)", (2560, 1440)),
            ("3840 × 2160 (4K UHD 16:9)", (3840, 2160)),
            ("4096 × 2160 (4K DCI)", (4096, 2160)),
            ("800 × 800 (Квадрат 1:1)", (800, 800)),
            ("1080 × 1080 (Instagram 1:1)", (1080, 1080)),
            ("2048 × 2048 (2K Квадрат 1:1)", (2048, 2048)),
            ("1080 × 1920 (Вертикальный 9:16)", (1080, 1920)),
        ]
        self.res_combo = QtWidgets.QComboBox()
        self.res_combo.addItems([label for label, _ in self._res_presets])
        form.addRow("Разрешение:", self.res_combo)

        # SSAA quality
        self.ssaa_combo = QtWidgets.QComboBox()
        self.ssaa_combo.addItems([
            "2× SSAA (Высокое качество)",
            "1× (Быстрое превью)",
        ])
        form.addRow("Сглаживание:", self.ssaa_combo)

        # Wire radius
        self.wire_spin = QtWidgets.QDoubleSpinBox()
        self.wire_spin.setRange(0.0, 1.0)
        self.wire_spin.setSingleStep(0.02)
        self.wire_spin.setDecimals(3)
        self.wire_spin.setValue(0.0)
        self.wire_spin.setToolTip("0 = только полигоны; > 0 = превращает линии/кривые в 3D-трубки указанного радиуса")
        form.addRow("Толщина линий (Wire):", self.wire_spin)

        # Particle rendering mode & scale (POPs / FLIP / Points)
        self.part_combo = QtWidgets.QComboBox()
        self.part_combo.addItems([
            "3D PBR-сферы (тени + свет)",
            "Светящиеся искры (Glow + растяжка по v)",
            "Скрыть частицы",
        ])
        self.part_combo.setToolTip("Рендер точек/частиц Houdini (POPs, FLIP, Scatter) с чтением pscale, Cd, Alpha и v.")
        form.addRow("Частицы (POPs):", self.part_combo)

        self.part_scale_spin = QtWidgets.QDoubleSpinBox()
        self.part_scale_spin.setRange(0.05, 20.0)
        self.part_scale_spin.setSingleStep(0.25)
        self.part_scale_spin.setDecimals(2)
        self.part_scale_spin.setValue(1.0)
        self.part_scale_spin.setToolTip("Множитель размера частиц (pscale или авто-радиус).")
        form.addRow("Масштаб частиц:", self.part_scale_spin)

        # Volume / Pyro / OpenVDB rendering mode
        self.vol_combo = QtWidgets.QComboBox()
        self.vol_combo.addItems([
            "Авто (дым + огонь Pyro/VDB)",
            "Плотный тёмный дым",
            "Яркий огонь / взрыв",
            "Лёгкий туман / облака",
            "Скрыть объёмы",
        ])
        self.vol_combo.setToolTip("GPU Volumetric Raymarching для Houdini Volume / OpenVDB полей density, flame, heat и temperature.")
        form.addRow("Объёмы (Pyro/VDB):", self.vol_combo)

        layout.addLayout(form)

        # Checkboxes
        self.chk_floor = QtWidgets.QCheckBox("Студийный пол с сеткой и тенями (Floor Grid)")
        self.chk_floor.setChecked(True)
        layout.addWidget(self.chk_floor)

        self.chk_double = QtWidgets.QCheckBox("Двусторонние полигоны (Double-Sided)")
        self.chk_double.setChecked(True)
        layout.addWidget(self.chk_double)

        self.chk_hud = QtWidgets.QCheckBox("Показывать инфо на рендере (файл, полигоны, время)")
        self.chk_hud.setChecked(True)
        self.chk_hud.setToolTip("Добавляет аккуратную плашку внизу кадра: название файла, количество полигонов/треугольников и время рендера.")
        layout.addWidget(self.chk_hud)

        self.chk_open = QtWidgets.QCheckBox("Открыть готовый PNG сразу после рендера")
        self.chk_open.setChecked(True)
        layout.addWidget(self.chk_open)

        # Output path row
        path_row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit(_default_output_path("preview"))
        browse_btn = QtWidgets.QPushButton("Обзор...")
        browse_btn.clicked.connect(self._browse_output)
        path_row.addWidget(self.path_edit)
        path_row.addWidget(browse_btn)
        layout.addWidget(QtWidgets.QLabel("Сохранить PNG в:"))
        layout.addLayout(path_row)

        # Render button
        self.render_btn = QtWidgets.QPushButton("✨ Отрендерить Studio PNG")
        self.render_btn.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 13px; padding: 10px; "
            "background-color: #e27227; color: white; border-radius: 5px; } "
            "QPushButton:hover { background-color: #ff8533; }"
        )
        self.render_btn.clicked.connect(self._do_render)
        layout.addWidget(self.render_btn)

        self.status_lbl = QtWidgets.QLabel("")
        self.status_lbl.setStyleSheet("color: #8fd19e; font-size: 12px;")
        layout.addWidget(self.status_lbl)

    def _browse_output(self):
        fname, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Сохранить Studio Render PNG", self.path_edit.text(), "PNG Image (*.png)"
        )
        if fname:
            if not fname.lower().endswith(".png"):
                fname += ".png"
            self.path_edit.setText(fname)

    def _do_render(self):
        scope = "visible" if self.scope_combo.currentIndex() == 0 else "selected"
        target_sop, _, label = _collect_render_target(scope=scope)
        if target_sop is None:
            hou.ui.displayMessage(
                "Не найдена геометрия для рендера.\nВыделите SOP/OBJ ноду или включите отображение геометрии в сцене.",
                severity=hou.severityType.Warning,
            )
            return

        tmp_parent = target_sop.parent() if target_sop.parent().name().startswith("tmp_studio_render") else None

        mat_map = ["cd_matte", "cd_plastic", "gear_metal", "custom_pbr"]
        backend_map = ["auto", "gpu", "cpu"]
        light_map = ["auto", "scene", "hybrid", "studio"]
        part_map = ["sphere", "glow", "off"]
        vol_map = ["auto", "thick_smoke", "fire", "light_mist", "off"]
        res = self._res_presets[self.res_combo.currentIndex()][1]
        mat_mode = mat_map[self.mat_combo.currentIndex()]
        backend_choice = backend_map[self.backend_combo.currentIndex()]
        light_choice = light_map[self.light_combo.currentIndex()]
        part_choice = part_map[self.part_combo.currentIndex()]
        part_scale = float(self.part_scale_spin.value())
        vol_choice = vol_map[self.vol_combo.currentIndex()]
        ssaa = 2 if self.ssaa_combo.currentIndex() == 0 else 1
        out_png = self.path_edit.text().strip() or _default_output_path(label)

        cam_pos = cam_target = cam_up = None
        fov_deg = 38.0
        cam_angles = (34.0, 24.0)
        if self.cam_combo.currentIndex() == 0:
            vp_cam = _get_active_viewport_camera()
            if vp_cam is not None:
                cam_pos, cam_target, cam_up, fov_deg = vp_cam
        elif self.cam_combo.currentIndex() == 2:
            cam_angles = (36.0, 40.0)

        self.render_btn.setEnabled(False)
        self.status_lbl.setText("Рендеринг...")
        QtWidgets.QApplication.processEvents()

        t0 = time.time()
        try:
            studio_render.render_sop_studio(
                target_sop,
                out_png=out_png,
                res=res,
                ssaa=ssaa,
                cam_angles=cam_angles,
                cam_dist_mult=1.60,
                fov_deg=fov_deg,
                cam_pos=cam_pos,
                cam_target=cam_target,
                cam_up=cam_up,
                material_mode=mat_mode,
                double_sided=self.chk_double.isChecked(),
                wire_radius=float(self.wire_spin.value()),
                frame=int(hou.frame()),
                add_floor=self.chk_floor.isChecked(),
                floor_grid=self.chk_floor.isChecked(),
                backend=backend_choice,
                lighting_mode=light_choice,
                show_hud=self.chk_hud.isChecked(),
                hud_filename=os.path.basename(out_png),
                particle_style=part_choice,
                particle_scale=part_scale,
                volume_mode=vol_choice,
            )
            dt = time.time() - t0
            used_be = studio_render.get_last_backend().upper()
            used_lt = studio_render.get_last_lighting()
            st = studio_render.get_last_stats()
            poly_txt = f"{st.get('polygons', 0):,}".replace(",", " ")
            part_cnt = st.get("particles", 0)
            part_txt = f" | {part_cnt:,} част.".replace(",", " ") if part_cnt > 0 else ""
            vres = st.get("volume_res")
            vol_txt = f" | VDB {vres[0]}×{vres[1]}×{vres[2]}" if vres else ""
            res_txt = f"{res[0]}×{res[1]}"
            self.status_lbl.setText(
                f"Готово за {dt:.2f} с | {poly_txt} полиг.{part_txt}{vol_txt} | {res_txt} [{used_be} | {used_lt}] → {out_png}"
            )
            hou.ui.setStatusMessage(
                f"Studio Render [{used_be} | {used_lt}] {res_txt} ({poly_txt} полиг.{part_txt}{vol_txt}) готов за {dt:.2f} с: {out_png}"
            )
            # Refresh next default filename so consecutive renders don't overwrite each other
            self.path_edit.setText(_default_output_path(label))
            if self.chk_open.isChecked() and os.path.exists(out_png):
                try:
                    os.startfile(out_png)
                except Exception:
                    pass
        except Exception as exc:
            self.status_lbl.setText("")
            hou.ui.displayMessage(f"Ошибка рендера:\n{exc}", severity=hou.severityType.Error)
        finally:
            self.render_btn.setEnabled(True)
            if tmp_parent is not None:
                try:
                    tmp_parent.destroy()
                except Exception:
                    pass


def run_shelf_tool():
    global _DIALOG_REF
    if not hou.isUIAvailable():
        print("[Studio Render] UI недоступен — используйте studio_render.render_sop_studio() напрямую.")
        return
    if _DIALOG_REF is not None:
        try:
            _DIALOG_REF.close()
        except Exception:
            pass
    _DIALOG_REF = StudioRenderDialog()
    _DIALOG_REF.show()
    _DIALOG_REF.raise_()
    _DIALOG_REF.activateWindow()


if __name__ == "__main__":
    run_shelf_tool()
