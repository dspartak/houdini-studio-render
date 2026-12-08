"""
High-Quality GPU (OpenGL 3.3 Core) + Vectorized CPU (NumPy + PIL) 3D PBR Studio Renderer
for SideFX Houdini 20.5.
Features:
  - Hardware-accelerated OpenGL 3.3 Core GPU backend (Quadro / GeForce / Radeon / Intel)
    using Houdini's built-in PySide2 + PyOpenGL (zero external pip dependencies) with
    automatic transparent fallback to the NumPy CPU backend
  - Extracts real triangulated geometry directly from Houdini SOPs (supports Packed Prims, Cd, gear_id, etc.)
  - Exact perspective Z-buffered rasterization (zero sorting artifacts)
  - Orthographic Key-Light Shadow Map with 3x3 PCF soft shadows (self-shadowing + studio floor shadows)
  - Deferred PBR Shading (metallic & dielectric specular, plastic clearcoat, 3-point lighting)
  - Screen-Space Ambient Occlusion (SSAO) for crisp crevice depth
  - Infinite studio floor plane with soft horizon fade & grid
  - ACES Filmic tone mapping + 2x Supersampled Anti-Aliasing (SSAA)
  - Crisp Cyrillic/Latin PIL banner & comparison-grid composer (Segoe UI)
"""

import math
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import hou

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import studio_render_gpu as _gpu_mod
except Exception:
    _gpu_mod = None

_LAST_BACKEND = "cpu"


def get_gpu_info():
    """Return dict describing GPU availability and OpenGL renderer details."""
    if _gpu_mod is None:
        return {"available": False, "vendor": "", "renderer": "", "version": "", "error": "studio_render_gpu missing"}
    return _gpu_mod.get_gpu_info()


def get_last_backend():
    """Return the backend ('gpu' or 'cpu') used by the most recent render_sop_studio() call."""
    return _LAST_BACKEND


_LAST_LIGHTING = "studio"
_LAST_STATS = {
    "polygons": 0,
    "triangles": 0,
    "particles": 0,
    "volume_res": None,
    "render_time": 0.0,
    "res": (0, 0),
    "backend": "cpu",
    "lighting": "studio",
}


def get_last_lighting():
    """Return the lighting rig ('scene', 'hybrid', or 'studio') used by the most recent render."""
    return _LAST_LIGHTING


def get_last_stats():
    """Return dict with polygon count, triangle count, render_time, resolution, backend, lighting."""
    return dict(_LAST_STATS)


def _eval_parm_safe(node, name, default=None):
    p = node.parm(name)
    if p is not None:
        try:
            return p.eval()
        except Exception:
            return default
    pt = node.parmTuple(name)
    if pt is not None:
        try:
            return tuple(pt.eval())
        except Exception:
            return default
    return default


def extract_scene_lights(container=None, max_lights=16):
    """
    Recursively collect enabled, visible native Houdini lights under `/obj`:
      - `hlight` / `hlight::2.0` / `sunlight` (Point, Spot, Distant, Sun, Grid, Disk, Sphere, Line, Tube)
      - `envlight` (Environment / Skylight)
      - `ambient` (Ambient light)
    Returns a dict with `lights` (up to `max_lights`), `env_color`, `amb_color`, and `summary`.
    """
    if container is None:
        container = hou.node("/obj")
    lights = []
    env_color = np.zeros(3, dtype=np.float32)
    amb_color = np.zeros(3, dtype=np.float32)
    has_env = False
    has_amb = False
    type_counts = {}

    def _walk(parent):
        nonlocal env_color, amb_color, has_env, has_amb
        if parent is None:
            return
        for n in parent.children():
            try:
                if not n.isDisplayFlagSet():
                    continue
            except Exception:
                continue
            tname = n.type().name().lower()
            if tname == "subnet":
                _walk(n)
                continue

            # Check light enable flag
            en = _eval_parm_safe(n, "light_enable", 1)
            if en == 0:
                continue

            if "envlight" in tname or "indirectlight" in tname:
                col = np.array(_eval_parm_safe(n, "light_color", (1.0, 1.0, 1.0))[:3], dtype=np.float32)
                col = np.power(np.clip(col, 0.0, 10.0), 1.95)
                inten = float(_eval_parm_safe(n, "light_intensity", 1.0))
                exp = float(_eval_parm_safe(n, "light_exposure", 0.0))
                env_color += col * (inten * (2.0 ** exp))
                has_env = True
                type_counts["Env"] = type_counts.get("Env", 0) + 1
                continue

            if tname == "ambient":
                col = np.array(_eval_parm_safe(n, "light_color", (0.1, 0.1, 0.1))[:3], dtype=np.float32)
                col = np.power(np.clip(col, 0.0, 10.0), 1.95)
                inten = float(_eval_parm_safe(n, "light_intensity", 1.0))
                amb_color += col * inten
                has_amb = True
                type_counts["Ambient"] = type_counts.get("Ambient", 0) + 1
                continue

            if not (tname.startswith("hlight") or "sunlight" in tname or "rslight" in tname or tname == "light"):
                continue

            xf = n.worldTransform()
            pos_v = hou.Vector3(0.0, 0.0, 0.0) * xf
            fwd_v = (hou.Vector3(0.0, 0.0, -1.0) * xf) - pos_v
            if fwd_v.length() > 1e-6:
                fwd_v = fwd_v.normalized()
            else:
                fwd_v = hou.Vector3(0.0, -1.0, 0.0)

            pos = np.array([pos_v.x(), pos_v.y(), pos_v.z()], dtype=np.float32)
            emit_dir = np.array([fwd_v.x(), fwd_v.y(), fwd_v.z()], dtype=np.float32)

            col = np.array(_eval_parm_safe(n, "light_color", (1.0, 1.0, 1.0))[:3], dtype=np.float32)
            col = np.power(np.clip(col, 0.0, 10.0), 1.95)
            inten = float(_eval_parm_safe(n, "light_intensity", 1.0))
            exp = float(_eval_parm_safe(n, "light_exposure", 0.0))
            gain = max(0.0, inten * (2.0 ** exp))

            # Determine Houdini light_type (can be int index or string token)
            lt_raw = _eval_parm_safe(n, "light_type", 0)
            lt_str = ""
            if isinstance(lt_raw, str):
                lt_str = lt_raw.lower()
            else:
                lt_map = {
                    0: "point", 1: "line", 2: "grid", 3: "disk",
                    4: "sphere", 5: "tube", 6: "geo", 7: "distant", 8: "sun",
                }
                lt_str = lt_map.get(int(lt_raw), "point")
            if "sunlight" in tname:
                lt_str = "sun"

            cone_on = int(_eval_parm_safe(n, "coneenable", 0)) != 0
            atten_raw = _eval_parm_safe(n, "atten_type", 2)
            if isinstance(atten_raw, str):
                atten_type = {"none": 0, "half": 1, "physical": 2}.get(atten_raw.lower(), 2)
            else:
                atten_type = int(atten_raw) if int(atten_raw) in (0, 1, 2) else 2

            atten_start = float(_eval_parm_safe(n, "atten_start", 0.0))
            areasize = _eval_parm_safe(n, "areasize", (1.0, 1.0))
            if isinstance(areasize, (tuple, list)) and len(areasize) >= 2:
                area_r = max(0.25, 0.5 * max(float(areasize[0]), float(areasize[1])))
                area_flux = max(0.25, float(areasize[0]) * float(areasize[1]))
            else:
                area_r = 0.5
                area_flux = 1.0

            sh_raw = _eval_parm_safe(n, "shadow_type", 1)
            casts_shadow = (str(sh_raw).lower() != "off") and (sh_raw != 0)

            cos_inner = 1.0
            cos_outer = -2.0
            atten_radius = max(0.35, atten_start)

            if lt_str in ("distant", "sun"):
                kind = 0
                ldir = -emit_dir  # Direction TOWARD the light source!
                # Houdini Distant light default intensity 1.0 -> match pleasant studio exposure (~2.2)
                radiance = col * (gain * 2.2)
                label_k = "Distant" if lt_str == "distant" else "Sun"
                power_score = float(np.mean(radiance)) * 100.0
            elif cone_on:
                kind = 2
                ldir = emit_dir  # Emission axis (-Z)
                c_ang = max(1.0, min(175.0, float(_eval_parm_safe(n, "coneangle", 45.0))))
                c_del = max(0.5, float(_eval_parm_safe(n, "conedelta", 10.0)))
                half_in = math.radians(max(0.5, c_ang * 0.5 - c_del * 0.5))
                half_out = math.radians(min(89.5, c_ang * 0.5 + c_del * 0.5))
                cos_inner = math.cos(half_in)
                cos_outer = math.cos(half_out)
                atten_radius = max(0.5, atten_start, area_r)
                # Scale slightly so default Houdini spot/point at typical 3-10m reads clearly
                radiance = col * (gain * (8.0 if atten_type == 2 else 2.2))
                label_k = "Spot"
                power_score = float(np.mean(radiance)) * 10.0
            elif lt_str in ("grid", "disk"):
                kind = 2
                ldir = emit_dir  # One-sided softbox along -Z
                cos_inner = math.cos(math.radians(65.0))
                cos_outer = math.cos(math.radians(89.0))
                atten_radius = max(area_r, atten_start, 0.5)
                norm_area = int(_eval_parm_safe(n, "normalizearea", 0))
                flux_mul = 1.0 if norm_area else min(area_flux, 16.0)
                radiance = col * (gain * flux_mul * (6.0 if atten_type == 2 else 2.0))
                label_k = "Area"
                power_score = float(np.mean(radiance)) * 8.0
            else:
                kind = 1
                ldir = emit_dir
                atten_radius = max(0.5, atten_start, area_r if lt_str in ("sphere", "tube", "line") else 0.5)
                radiance = col * (gain * (8.0 if atten_type == 2 else 2.2))
                label_k = "Point" if lt_str == "point" else "Area"
                power_score = float(np.mean(radiance)) * 6.0

            type_counts[label_k] = type_counts.get(label_k, 0) + 1
            lights.append({
                "name": n.name(),
                "kind": kind,
                "pos": pos,
                "dir": ldir,
                "color": radiance.astype(np.float32),
                "atten_type": atten_type,
                "atten_radius": float(atten_radius),
                "cos_inner": float(cos_inner),
                "cos_outer": float(cos_outer),
                "casts_shadow": bool(casts_shadow),
                "is_shadow_caster": False,
                "power_score": float(power_score),
            })

    _walk(container)
    # Sort brightest / distant lights first if more than max_lights exist
    lights.sort(key=lambda d: d["power_score"], reverse=True)
    lights = lights[:max_lights]
    total_count = sum(type_counts.values())
    summary = ", ".join(f"{v} {k}" for k, v in type_counts.items()) if type_counts else "нет"
    return {
        "lights": lights,
        "env_color": env_color,
        "has_env": has_env,
        "amb_color": amb_color,
        "has_amb": has_amb,
        "total_count": total_count,
        "summary": summary,
    }


def _eval_light_cpu(lt, wpos):
    """Vectorized NumPy light evaluation matching GLSL `eval_light()` in `studio_render_gpu.py`."""
    kind = lt["kind"]
    atten_type = lt["atten_type"]
    soft_r = max(float(lt["atten_radius"]), 0.05)
    col = lt["color"][None, :]

    if kind == 0:
        ldir = lt["dir"] / max(float(np.linalg.norm(lt["dir"])), 1e-8)
        L = np.broadcast_to(ldir[None, :], wpos.shape)
        rad = np.broadcast_to(col, wpos.shape)
        return L, rad

    to_l = lt["pos"][None, :] - wpos
    d = np.linalg.norm(to_l, axis=1, keepdims=True)
    L = to_l / np.maximum(d, 1e-5)

    if atten_type == 1:
        atten = 1.0 / (1.0 + d / max(soft_r, 0.25))
    elif atten_type == 2:
        atten = 1.0 / (d * d + soft_r * soft_r)
    else:
        atten = np.ones_like(d)

    cone_mul = 1.0
    if kind == 2:
        edir = lt["dir"] / max(float(np.linalg.norm(lt["dir"])), 1e-8)
        cos_ang = np.sum((-L) * edir[None, :], axis=1, keepdims=True)
        c_in = float(lt["cos_inner"])
        c_out = float(lt["cos_outer"])
        t = np.clip((cos_ang - c_out) / max(c_in - c_out, 1e-5), 0.0, 1.0)
        cone_mul = t * t * (3.0 - 2.0 * t)

    rad = col * (atten * cone_mul)
    return L, rad


def _extract_volume_data(prep, unpack_node, max_dim=160):
    """Extract Houdini Volume / OpenVDB density + fire/flame emission grids into a GPU-ready 3D RG array."""
    unpack_node.cook(force=True)
    ugeo = unpack_node.geometry()
    vol_prims = []
    has_name = ugeo.findPrimAttrib("name") is not None
    has_vdb = False
    for idx, pr in enumerate(ugeo.prims()):
        if isinstance(pr, (hou.VDB, hou.Volume)):
            pname = str(pr.attribValue("name")).strip().lower() if has_name else ""
            if isinstance(pr, hou.VDB):
                has_vdb = True
            vol_prims.append((idx, pname, pr))
    if not vol_prims:
        return None

    # Convert OpenVDB grids to dense Houdini Volumes if needed
    if has_vdb:
        only_vol = prep.createNode("blast", "only_volumes")
        only_vol.setInput(0, unpack_node)
        only_vol.parm("group").set(" ".join(str(i) for i, _, _ in vol_prims))
        only_vol.parm("grouptype").set(4)  # Primitives
        only_vol.parm("negate").set(1)     # Delete non-selected
        conv = prep.createNode("convertvdb", "vdb_to_dense_vol")
        conv.setInput(0, only_vol)
        conv.parm("conversion").set("volume")
        conv.cook(force=True)
        vgeo = conv.geometry()
    else:
        vgeo = ugeo

    v_has_name = vgeo.findPrimAttrib("name") is not None
    dense_vols = []
    for pr in vgeo.prims():
        if isinstance(pr, hou.Volume):
            pname = str(pr.attribValue("name")).strip().lower() if v_has_name else ""
            # Skip vector components (e.g. vel.x) unless no scalar density exists
            if pname.startswith("vel") or pname.startswith("rest") or pname.startswith("collision"):
                continue
            dense_vols.append((pname, pr))
    if not dense_vols:
        return None

    emit_priority = ("flame", "fire", "heat", "burn", "temperature", "emit", "emission")
    dens_priority = ("density", "fog", "smoke", "cloud")

    dens_pr = None
    emit_pr = None
    for target in dens_priority:
        for pname, pr in dense_vols:
            if pname == target:
                dens_pr = pr
                break
        if dens_pr is not None:
            break
    for target in emit_priority:
        for pname, pr in dense_vols:
            if pname == target:
                emit_pr = pr
                break
        if emit_pr is not None:
            break
    if dens_pr is None and emit_pr is None:
        # Fallback: first scalar volume is treated as density
        dens_pr = dense_vols[0][1]

    master_pr = dens_pr if dens_pr is not None else emit_pr
    rx, ry, rz = [int(v) for v in master_pr.resolution()]
    if rx <= 0 or ry <= 0 or rz <= 0:
        return None

    bb = master_pr.boundingBox()
    bmin = np.array([bb.minvec()[0], bb.minvec()[1], bb.minvec()[2]], dtype=np.float32)
    bmax = np.array([bb.maxvec()[0], bb.maxvec()[1], bb.maxvec()[2]], dtype=np.float32)

    def _read_vol(pr_obj):
        vx, vy, vz = [int(v) for v in pr_obj.resolution()]
        arr = np.frombuffer(pr_obj.allVoxelsAsString(), dtype=np.float32).reshape(vz, vy, vx).copy()
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if dens_pr is not None:
        dens_arr = np.maximum(_read_vol(dens_pr), 0.0)
    else:
        dens_arr = np.zeros((rz, ry, rx), dtype=np.float32)

    if emit_pr is not None:
        e_raw = np.maximum(_read_vol(emit_pr), 0.0)
        erx, ery, erz = [int(v) for v in emit_pr.resolution()]
        ebb = emit_pr.boundingBox()
        ebmin = np.array([ebb.minvec()[0], ebb.minvec()[1], ebb.minvec()[2]], dtype=np.float32)
        ebmax = np.array([ebb.maxvec()[0], ebb.maxvec()[1], ebb.maxvec()[2]], dtype=np.float32)
        if (erx, ery, erz) == (rx, ry, rz) and np.allclose(ebmin, bmin, atol=1e-3) and np.allclose(ebmax, bmax, atol=1e-3):
            emit_arr = e_raw
        else:
            # Align emission volume into master density grid world coordinates
            xs = bmin[0] + (np.arange(rx, dtype=np.float32) + 0.5) / rx * (bmax[0] - bmin[0])
            ys = bmin[1] + (np.arange(ry, dtype=np.float32) + 0.5) / ry * (bmax[1] - bmin[1])
            zs = bmin[2] + (np.arange(rz, dtype=np.float32) + 0.5) / rz * (bmax[2] - bmin[2])
            ix = np.floor((xs - ebmin[0]) / max(float(ebmax[0] - ebmin[0]), 1e-6) * erx).astype(np.int32)
            iy = np.floor((ys - ebmin[1]) / max(float(ebmax[1] - ebmin[1]), 1e-6) * ery).astype(np.int32)
            iz = np.floor((zs - ebmin[2]) / max(float(ebmax[2] - ebmin[2]), 1e-6) * erz).astype(np.int32)
            vx_ok = (ix >= 0) & (ix < erx)
            vy_ok = (iy >= 0) & (iy < ery)
            vz_ok = (iz >= 0) & (iz < erz)
            ix_c = np.clip(ix, 0, erx - 1)
            iy_c = np.clip(iy, 0, ery - 1)
            iz_c = np.clip(iz, 0, erz - 1)
            emit_arr = e_raw[np.ix_(iz_c, iy_c, ix_c)]
            mask = vz_ok[:, None, None] & vy_ok[None, :, None] & vx_ok[None, None, :]
            emit_arr = np.where(mask, emit_arr, 0.0).astype(np.float32)
    else:
        emit_arr = np.zeros((rz, ry, rx), dtype=np.float32)

    # Downsample cleanly if volume exceeds max_dim on any axis
    m = max(rx, ry, rz)
    if m > max_dim:
        stride = int(math.ceil(float(m) / float(max_dim)))
        dens_arr = dens_arr[::stride, ::stride, ::stride]
        emit_arr = emit_arr[::stride, ::stride, ::stride]
        rz, ry, rx = [int(v) for v in dens_arr.shape]

    data_rg = np.ascontiguousarray(np.stack([dens_arr, emit_arr], axis=-1), dtype=np.float32)
    return {
        "data_rg": data_rg,
        "bmin": bmin,
        "bmax": bmax,
        "res": (rx, ry, rz),
        "has_emission": bool(emit_pr is not None),
    }


def _extract_sop_mesh(
    sop_node,
    frame=1,
    material_mode="cd_matte",
    double_sided=False,
    wire_radius=0.0,
    particle_scale=1.0,
    particle_style="sphere",
    enable_volumes=True,
):
    """Cook a SOP node at `frame`, unpack & triangulate polygons AND extract loose POP/FLIP particles + Volumes."""
    hou.setFrame(frame)
    sop_node.cook(force=True)

    obj = hou.node("/obj")
    prep = obj.createNode("geo", "tmp_render_prep")
    try:
        om = prep.createNode("object_merge", "in_geo")
        om.parm("objpath1").set(sop_node.path())
        om.parm("xformtype").set(1)

        unpack = prep.createNode("unpack", "unpack_all")
        unpack.setInput(0, om)
        unpack.parm("transfer_attributes").set("Cd N uv pscale Alpha v gear_id gear_layer pbr_rough pbr_metal pbr_coat")

        # Extract Pyro / OpenVDB Volumes (density + flame/heat/temperature)
        volume = _extract_volume_data(prep, unpack) if enable_volumes else None

        # Extract loose/POP/FLIP/scatter particles (points not part of any polygon or curve)
        particles = None
        if (particle_style or "sphere").strip().lower() != "off":
            part_wr = prep.createNode("attribwrangle", "keep_particles")
            part_wr.setInput(0, unpack)
            part_wr.parm("class").set(2)  # Points
            part_wr.parm("snippet").set(
                'int prs[] = pointprims(0, @ptnum);\n'
                'int is_mesh_pt = 0;\n'
                'foreach (int pr; prs) {\n'
                '    string tname = primintrinsic(0, "typename", pr);\n'
                '    if (primvertexcount(0, pr) >= 2 || tname == "Volume" || tname == "VDB" || tname == "PackedGeometry" || tname == "PackedFragment") {\n'
                '        is_mesh_pt = 1;\n'
                '        break;\n'
                '    }\n'
                '}\n'
                'if (is_mesh_pt) removepoint(0, @ptnum);\n'
            )
            part_wr.cook(force=True)
            pgeo = part_wr.geometry()
            n_parts = len(pgeo.points())
            if n_parts > 0:
                p_pos = np.nan_to_num(
                    np.frombuffer(pgeo.pointFloatAttribValuesAsString("P"), dtype=np.float32).reshape(-1, 3).copy(),
                    nan=0.0, posinf=0.0, neginf=0.0,
                )
                if pgeo.findPointAttrib("pscale") is not None:
                    p_rad = np.nan_to_num(
                        np.frombuffer(pgeo.pointFloatAttribValuesAsString("pscale"), dtype=np.float32).copy(),
                        nan=0.02, posinf=0.5, neginf=0.002,
                    )
                    p_rad = np.maximum(p_rad, 1e-4)
                else:
                    p_diag = float(np.linalg.norm(p_pos.max(axis=0) - p_pos.min(axis=0))) if n_parts > 1 else 2.0
                    auto_r = max(0.012, min(0.15, p_diag * 0.009))
                    p_rad = np.full(n_parts, auto_r, dtype=np.float32)
                p_rad = (p_rad * max(0.01, float(particle_scale))).astype(np.float32)

                if pgeo.findPointAttrib("Cd") is not None:
                    p_cd = np.nan_to_num(
                        np.frombuffer(pgeo.pointFloatAttribValuesAsString("Cd"), dtype=np.float32).reshape(-1, 3).copy(),
                        nan=0.8, posinf=1.0, neginf=0.0,
                    )
                else:
                    def_col = (1.0, 0.58, 0.18) if (particle_style or "").lower() in ("glow", "sparks") else (0.28, 0.68, 0.96)
                    p_cd = np.tile(np.array(def_col, dtype=np.float32), (n_parts, 1))
                p_cd = np.power(np.clip(p_cd, 0.0, 1.0), 1.95).astype(np.float32)

                if pgeo.findPointAttrib("Alpha") is not None:
                    p_alpha = np.clip(np.nan_to_num(
                        np.frombuffer(pgeo.pointFloatAttribValuesAsString("Alpha"), dtype=np.float32).copy(),
                        nan=1.0, posinf=1.0, neginf=0.0,
                    ), 0.0, 1.0).astype(np.float32)
                else:
                    p_alpha = np.ones(n_parts, dtype=np.float32)

                if pgeo.findPointAttrib("v") is not None:
                    p_vel = np.nan_to_num(
                        np.frombuffer(pgeo.pointFloatAttribValuesAsString("v"), dtype=np.float32).reshape(-1, 3).copy(),
                        nan=0.0, posinf=0.0, neginf=0.0,
                    )
                else:
                    p_vel = np.zeros((n_parts, 3), dtype=np.float32)

                if material_mode == "gear_metal":
                    p_rough_v, p_metal_v, p_coat_v = 0.24, 0.88, 0.0
                elif material_mode == "cd_plastic":
                    p_rough_v, p_metal_v, p_coat_v = 0.22, 0.03, 0.65
                else:
                    p_rough_v, p_metal_v, p_coat_v = 0.35, 0.06, 0.25
                p_rough = np.full(n_parts, p_rough_v, dtype=np.float32)
                particles = {
                    "pos": p_pos,
                    "rad": p_rad,
                    "cd": p_cd,
                    "alpha": p_alpha,
                    "vel": p_vel,
                    "rough": p_rough,
                    "metal": p_metal_v,
                    "coat": p_coat_v,
                }

        clean = prep.createNode("attribwrangle", "keep_polys")
        clean.setInput(0, unpack)
        clean.parm("class").set(1)
        clean.parm("snippet").set(
            'if (primvertexcount(0, @primnum) < 3) removeprim(0, @primnum, 1);\n'
        )

        if wire_radius > 0.0:
            only_wires = prep.createNode("attribwrangle", "keep_wires")
            only_wires.setInput(0, unpack)
            only_wires.parm("class").set(1)
            only_wires.parm("snippet").set(
                'if (primvertexcount(0, @primnum) != 2) removeprim(0, @primnum, 1);\n'
            )
            pw = prep.createNode("polywire", "wire_to_tubes")
            pw.setInput(0, only_wires)
            pw.parm("radius").set(wire_radius)
            pw.parm("div").set(5)
            pw.parm("segs").set(1)
            merge_pw = prep.createNode("merge", "merge_polys_and_wires")
            merge_pw.setInput(0, clean)
            merge_pw.setInput(1, pw)
            pre_div = merge_pw
        else:
            pre_div = clean

        pre_div.cook(force=True)
        n_source_polys = len(pre_div.geometry().prims())

        div = prep.createNode("divide", "triangulate")
        div.setInput(0, pre_div)
        if div.parm("convex"):
            div.parm("convex").set(1)
        if div.parm("numsides"):
            div.parm("numsides").set(3)

        mat_wr = prep.createNode("attribwrangle", "prep_mat")
        mat_wr.setInput(0, div)
        mat_wr.parm("class").set(1)

        if material_mode == "gear_metal":
            mat_wr.parm("snippet").set(
                'int gid = hasprimattrib(0, "gear_id") ? i@gear_id : 0;\n'
                'int gl  = hasprimattrib(0, "gear_layer") ? i@gear_layer : 0;\n'
                'if (gid == -100) {\n'
                '    v@render_cd = set(0.18, 0.21, 0.27);\n'
                '    f@rough = 0.40; f@metal = 0.72; f@coat = 0.0;\n'
                '} else if (gid == -101) {\n'
                '    v@render_cd = set(0.82, 0.85, 0.90);\n'
                '    f@rough = 0.20; f@metal = 0.92; f@coat = 0.0;\n'
                '} else if (gid < 0) {\n'
                '    v@render_cd = set(0.74, 0.78, 0.85);\n'
                '    f@rough = 0.24; f@metal = 0.90; f@coat = 0.0;\n'
                '} else if (inprimgroup(0, "compound_collars", @primnum)) {\n'
                '    v@render_cd = set(0.82, 0.50, 0.20);\n'
                '    f@rough = 0.28; f@metal = 0.88; f@coat = 0.0;\n'
                '} else if (gl % 2 == 1) {\n'
                '    v@render_cd = set(0.88, 0.60, 0.22);\n'
                '    f@rough = 0.26; f@metal = 0.88; f@coat = 0.0;\n'
                '} else {\n'
                '    v@render_cd = set(0.95, 0.74, 0.28);\n'
                '    f@rough = 0.24; f@metal = 0.90; f@coat = 0.0;\n'
                '}\n'
            )
        elif material_mode == "cd_plastic":
            mat_wr.parm("snippet").set(
                'vector c = set(0.22, 0.62, 0.92);\n'
                'if (hasprimattrib(0, "Cd")) {\n'
                '    c = prim(0, "Cd", @primnum);\n'
                '} else if (haspointattrib(0, "Cd")) {\n'
                '    int pts[] = primpoints(0, @primnum);\n'
                '    vector acc = {0,0,0};\n'
                '    foreach (int p; pts) acc += point(0, "Cd", p);\n'
                '    c = acc / max(1, len(pts));\n'
                '} else if (hasvertexattrib(0, "Cd")) {\n'
                '    int vs[] = primvertices(0, @primnum);\n'
                '    vector acc = {0,0,0};\n'
                '    foreach (int v; vs) acc += vertex(0, "Cd", v);\n'
                '    c = acc / max(1, len(vs));\n'
                '}\n'
                'v@render_cd = clamp(c, set(0.02,0.02,0.02), set(1,1,1));\n'
                'f@rough = 0.22; f@metal = 0.02; f@coat = 0.45;\n'
            )
        elif material_mode == "custom_pbr":
            mat_wr.parm("snippet").set(
                'vector c = hasprimattrib(0, "Cd") ? prim(0, "Cd", @primnum) : set(0.5, 0.5, 0.5);\n'
                'v@render_cd = clamp(c, set(0.02,0.02,0.02), set(1,1,1));\n'
                'f@rough = hasprimattrib(0, "pbr_rough") ? prim(0, "pbr_rough", @primnum) : 0.60;\n'
                'f@metal = hasprimattrib(0, "pbr_metal") ? prim(0, "pbr_metal", @primnum) : 0.0;\n'
                'f@coat  = hasprimattrib(0, "pbr_coat")  ? prim(0, "pbr_coat",  @primnum) : 0.0;\n'
            )
        else:
            mat_wr.parm("snippet").set(
                'vector c = set(0.70, 0.72, 0.75);\n'
                'if (hasprimattrib(0, "Cd")) {\n'
                '    c = prim(0, "Cd", @primnum);\n'
                '} else if (haspointattrib(0, "Cd")) {\n'
                '    int pts[] = primpoints(0, @primnum);\n'
                '    vector acc = {0,0,0};\n'
                '    foreach (int p; pts) acc += point(0, "Cd", p);\n'
                '    c = acc / max(1, len(pts));\n'
                '} else if (hasvertexattrib(0, "Cd")) {\n'
                '    int vs[] = primvertices(0, @primnum);\n'
                '    vector acc = {0,0,0};\n'
                '    foreach (int v; vs) acc += vertex(0, "Cd", v);\n'
                '    c = acc / max(1, len(vs));\n'
                '}\n'
                'v@render_cd = clamp(c, set(0.02,0.02,0.02), set(1,1,1));\n'
                'f@rough = 0.72; f@metal = 0.0; f@coat = 0.0;\n'
            )

        # Append C++-speed triangle vertex index export so Python never loops over prims
        idx_snippet = (
            '\nint _tpts[] = primpoints(0, @primnum);\n'
            'if (len(_tpts) >= 3) { i@_ti0 = _tpts[0]; i@_ti1 = _tpts[1]; i@_ti2 = _tpts[2]; }\n'
            'else { i@_ti0 = 0; i@_ti1 = 0; i@_ti2 = 0; }\n'
        )
        mat_wr.parm("snippet").set(mat_wr.parm("snippet").eval() + idx_snippet)

        mat_wr.cook(force=True)
        geo = mat_wr.geometry()
        n_pts = len(geo.points())
        n_prims = len(geo.prims())
        if n_pts == 0 or n_prims == 0:
            if particles is None and volume is None:
                return None
            return {
                "P": np.zeros((0, 3), dtype=np.float32),
                "tris": np.zeros((0, 3), dtype=np.int32),
                "Cd": np.zeros((0, 3), dtype=np.float32),
                "rough": np.zeros((0,), dtype=np.float32),
                "metal": np.zeros((0,), dtype=np.float32),
                "coat": np.zeros((0,), dtype=np.float32),
                "fn": np.zeros((0, 3), dtype=np.float32),
                "double_sided": double_sided,
                "n_polys": 0,
                "n_tris": 0,
                "particles": particles,
                "n_particles": int(particles["pos"].shape[0]) if particles is not None else 0,
                "volume": volume,
            }

        P = np.nan_to_num(
            np.frombuffer(geo.pointFloatAttribValuesAsString("P"), dtype=np.float32).reshape(-1, 3).copy(),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        Cd = np.nan_to_num(
            np.frombuffer(geo.primFloatAttribValuesAsString("render_cd"), dtype=np.float32).reshape(-1, 3).copy(),
            nan=0.5, posinf=1.0, neginf=0.0,
        )
        Cd = np.power(np.clip(Cd, 0.0, 1.0), 1.95)
        rough = np.clip(np.nan_to_num(
            np.frombuffer(geo.primFloatAttribValuesAsString("rough"), dtype=np.float32).copy(),
            nan=0.6, posinf=1.0, neginf=0.04,
        ), 0.04, 1.0)
        metal = np.clip(np.nan_to_num(
            np.frombuffer(geo.primFloatAttribValuesAsString("metal"), dtype=np.float32).copy(),
            nan=0.0, posinf=1.0, neginf=0.0,
        ), 0.0, 1.0)
        coat = np.clip(np.nan_to_num(
            np.frombuffer(geo.primFloatAttribValuesAsString("coat"), dtype=np.float32).copy(),
            nan=0.0, posinf=1.0, neginf=0.0,
        ), 0.0, 1.0)

        try:
            ti0 = np.frombuffer(geo.primIntAttribValuesAsString("_ti0"), dtype=np.int32)
            ti1 = np.frombuffer(geo.primIntAttribValuesAsString("_ti1"), dtype=np.int32)
            ti2 = np.frombuffer(geo.primIntAttribValuesAsString("_ti2"), dtype=np.int32)
            tris = np.stack((ti0, ti1, ti2), axis=1).astype(np.int32, copy=True)
        except Exception:
            tris = np.empty((n_prims, 3), dtype=np.int32)
            for i, pr in enumerate(geo.prims()):
                vs = pr.vertices()
                if len(vs) >= 3:
                    tris[i, 0] = vs[0].point().number()
                    tris[i, 1] = vs[1].point().number()
                    tris[i, 2] = vs[2].point().number()

        v0 = P[tris[:, 0]]
        v1 = P[tris[:, 1]]
        v2 = P[tris[:, 2]]
        fn = -np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        valid = fn_len[:, 0] > 1e-10
        fn = np.where(fn_len > 1e-10, fn / np.maximum(fn_len, 1e-10), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))

        valid_tris = tris[valid]
        return {
            "P": P,
            "tris": valid_tris,
            "Cd": Cd[valid],
            "rough": rough[valid],
            "metal": metal[valid],
            "coat": coat[valid],
            "fn": fn[valid],
            "double_sided": double_sided,
            "n_polys": int(n_source_polys),
            "n_tris": int(len(valid_tris)),
            "particles": particles,
            "n_particles": int(particles["pos"].shape[0]) if particles is not None else 0,
            "volume": volume,
        }
    finally:
        prep.destroy()


def _look_at(eye, target, up=np.array([0.0, 1.0, 0.0], dtype=np.float32)):
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r_n = np.linalg.norm(r)
    if r_n < 1e-6:
        r = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        r = r / r_n
    u = np.cross(r, f)
    return r, u, f


def _rasterize_shadow_map(v0, v1, v2, light_dir, center, radius, sm_size=768):
    """Orthographic depth buffer from key light for soft PCF shadows."""
    ld = light_dir / np.linalg.norm(light_dir)
    eye = center + ld * (radius * 4.0)
    r, u, f = _look_at(eye, center)

    extent = radius * 1.45
    inv_ext = 1.0 / max(extent, 1e-4)

    def proj_ortho(pts):
        d = pts - eye
        lx = (d @ r) * inv_ext
        ly = (d @ u) * inv_ext
        lz = d @ f
        sx = (lx * 0.5 + 0.5) * sm_size
        sy = (0.5 - ly * 0.5) * sm_size
        return sx, sy, lz

    x0, y0, z0 = proj_ortho(v0)
    x1, y1, z1 = proj_ortho(v1)
    x2, y2, z2 = proj_ortho(v2)

    zbuf = np.full((sm_size, sm_size), 1e9, dtype=np.float32)

    minx = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    maxx = np.minimum(sm_size - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    miny = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    maxy = np.minimum(sm_size - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    valid = (np.abs(area) > 1e-4) & (minx <= maxx) & (miny <= maxy)
    idxs = np.nonzero(valid)[0]

    for i in idxs:
        ix0, ix1, iy0, iy1 = minx[i], maxx[i], miny[i], maxy[i]
        ax, ay, az = x0[i], y0[i], z0[i]
        bx, by, bz = x1[i], y1[i], z1[i]
        cx, cy, cz = x2[i], y2[i], z2[i]
        inv_a = 1.0 / area[i]

        xs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
        px = xs[None, :]
        py = ys[:, None]

        w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) * inv_a
        w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) * inv_a
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not mask.any():
            continue
        z = w0 * az + w1 * bz + w2 * cz
        sub = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = mask & (z < sub)
        if upd.any():
            sub[upd] = z[upd]

    return zbuf, eye, r, u, f, inv_ext, sm_size


def _sample_shadow_pcf(world_pos, sm_data, bias=0.015):
    zbuf, eye, r, u, f, inv_ext, sm_size = sm_data
    d = world_pos - eye
    lx = (d @ r) * inv_ext
    ly = (d @ u) * inv_ext
    lz = d @ f
    sx = (lx * 0.5 + 0.5) * sm_size
    sy = (0.5 - ly * 0.5) * sm_size

    in_b = (sx >= 1.5) & (sx < sm_size - 2.5) & (sy >= 1.5) & (sy < sm_size - 2.5)
    ix = np.clip(np.round(sx).astype(np.int32), 1, sm_size - 2)
    iy = np.clip(np.round(sy).astype(np.int32), 1, sm_size - 2)

    lit = np.zeros_like(lz, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            lit += (lz - bias <= zbuf[iy + dy, ix + dx]).astype(np.float32)
    lit *= (1.0 / 9.0)
    return np.where(in_b, lit, 1.0)


def _compute_ssao(depth, valid_mask, radius_px=8, strength=0.45, d_scale_override=None):
    """Fast vectorized 12-tap Screen-Space Ambient Occlusion on camera depth buffer."""
    H, W = depth.shape
    occ = np.zeros((H, W), dtype=np.float32)
    if d_scale_override is not None:
        d_scale = float(d_scale_override)
    else:
        d_scale = np.percentile(depth[valid_mask], 50) if valid_mask.any() else 1.0
    rng = max(d_scale * 0.045, 0.015)

    offsets = [
        (radius_px, 0), (-radius_px, 0), (0, radius_px), (0, -radius_px),
        (int(radius_px * 0.7), int(radius_px * 0.7)), (-int(radius_px * 0.7), int(radius_px * 0.7)),
        (int(radius_px * 0.7), -int(radius_px * 0.7)), (-int(radius_px * 0.7), -int(radius_px * 0.7)),
        (radius_px * 2, 0), (-radius_px * 2, 0), (0, radius_px * 2), (0, -radius_px * 2),
    ]
    for dx, dy in offsets:
        shifted = np.roll(np.roll(depth, dy, axis=0), dx, axis=1)
        diff = depth - shifted
        contrib = np.clip((diff - rng * 0.04) / rng, 0.0, 1.0) * (diff < rng * 2.5)
        occ += contrib

    occ = occ / float(len(offsets))
    return np.clip(1.0 - occ * strength * 1.85, 0.30, 1.0)


def _aces_tonemap(rgb):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = np.maximum(rgb, 0.0)
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0)


def render_sop_studio(
    sop_node,
    out_png,
    res=(1000, 660),
    ssaa=2,
    cam_angles=(34.0, 26.0),
    cam_dist_mult=1.65,
    fov_deg=36.0,
    look_offset=(0.0, 0.0, 0.0),
    cam_pos=None,
    cam_target=None,
    cam_up=None,
    material_mode="cd_matte",
    double_sided=False,
    wire_radius=0.0,
    frame=1,
    add_floor=True,
    floor_y=None,
    bg_top=(0.06, 0.075, 0.105),
    bg_bot=(0.10, 0.12, 0.16),
    floor_color=(0.085, 0.095, 0.125),
    floor_grid=False,
    key_intensity=2.35,
    fill_intensity=0.62,
    rim_intensity=1.05,
    ambient_intensity=0.28,
    exposure=1.05,
    backend="auto",
    shadow_res=None,
    lighting_mode="auto",
    tile_region=None,
    tile_pad=24,
    show_hud=False,
    hud_filename=None,
    particle_style="sphere",
    particle_scale=1.0,
    particle_motion_stretch=0.04,
    volume_mode="auto",
    volume_density=1.0,
    volume_emission=1.2,
    volume_smoke_color=(0.80, 0.83, 0.88),
    volume_steps=96,
):
    """Render a Houdini SOP node into a studio-lit PBR PNG image.

    `backend`:
      - "auto" (default): uses OpenGL 3.3 Core GPU when available, else falls back to CPU NumPy.
      - "gpu": forces OpenGL 3.3 Core GPU (raises RuntimeError if unavailable).
      - "cpu": forces vectorized CPU NumPy software renderer.
    `lighting_mode`:
      - "auto" (default): uses native Houdini `/obj` lights if any exist, else 3-point studio rig.
      - "scene": strictly uses native Houdini `/obj` lights (Point/Spot/Distant/Sun/Area/Env/Ambient).
      - "hybrid": native Houdini `/obj` lights + gentle studio ambient/rim fill.
      - "studio": always uses built-in 3-point studio lighting.
    """
    with np.errstate(all="ignore"):
        return _render_sop_studio_impl(
            sop_node,
            out_png=out_png,
            res=res,
            ssaa=ssaa,
            cam_angles=cam_angles,
            cam_dist_mult=cam_dist_mult,
            fov_deg=fov_deg,
            look_offset=look_offset,
            cam_pos=cam_pos,
            cam_target=cam_target,
            cam_up=cam_up,
            material_mode=material_mode,
            double_sided=double_sided,
            wire_radius=wire_radius,
            frame=frame,
            add_floor=add_floor,
            floor_y=floor_y,
            bg_top=bg_top,
            bg_bot=bg_bot,
            floor_color=floor_color,
            floor_grid=floor_grid,
            key_intensity=key_intensity,
            fill_intensity=fill_intensity,
            rim_intensity=rim_intensity,
            ambient_intensity=ambient_intensity,
            exposure=exposure,
            backend=backend,
            shadow_res=shadow_res,
            lighting_mode=lighting_mode,
            tile_region=tile_region,
            tile_pad=tile_pad,
            show_hud=show_hud,
            hud_filename=hud_filename,
            particle_style=particle_style,
            particle_scale=particle_scale,
            particle_motion_stretch=particle_motion_stretch,
            volume_mode=volume_mode,
            volume_density=volume_density,
            volume_emission=volume_emission,
            volume_smoke_color=volume_smoke_color,
            volume_steps=volume_steps,
        )


def _format_int_ru(val):
    return f"{int(val):,}".replace(",", " ")


def _draw_render_hud(
    pil_img,
    filename,
    n_polys,
    n_tris,
    render_sec,
    res,
    backend_name,
    lighting_name,
    scene_name=None,
    n_particles=0,
    volume_res=None,
):
    """Draw a sleek translucent render-info HUD badge (filename, polygons/particles/volume, render time) onto pil_img."""
    w, h = pil_img.size
    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    scale_dim = min(w, h)
    f_main_sz = max(13, int(round(scale_dim * 0.020)))
    f_sub_sz = max(11, int(round(scale_dim * 0.017)))
    f_main = _load_font(f_main_sz, bold=True)
    f_sub = _load_font(f_sub_sz, bold=False)

    disp_file = os.path.basename(filename) if filename else "render.png"
    be_tag = (backend_name or "cpu").upper()
    is_ttf = hasattr(f_main, "path") or isinstance(f_main, getattr(ImageFont, "FreeTypeFont", tuple()))

    poly_str = _format_int_ru(n_polys)
    tri_str = _format_int_ru(n_tris)
    part_str = _format_int_ru(n_particles)

    if is_ttf:
        res_tag = f"{res[0]}×{res[1]}"
        line1 = f"{disp_file}   •   {res_tag} [{be_tag}]"
        parts2 = []
        if n_polys > 0 or (n_particles == 0 and volume_res is None):
            if n_tris != n_polys:
                parts2.append(f"Полигоны: {poly_str} ({tri_str} тр.)")
            else:
                parts2.append(f"Полигоны: {poly_str}")
        if n_particles > 0:
            parts2.append(f"Частицы: {part_str}")
        if volume_res is not None:
            parts2.append(f"Объём: {volume_res[0]}×{volume_res[1]}×{volume_res[2]}")
        parts2.append(f"Время: {render_sec:.2f} с")
        if scene_name:
            parts2.append(f"Сцена: {scene_name}")
        line2 = "   •   ".join(parts2)
    else:
        # Pillow bitmap fallback font only supports latin-1 characters
        res_tag = f"{res[0]}x{res[1]}"
        line1 = f"{disp_file}  |  {res_tag} [{be_tag}]"
        parts2 = []
        if n_polys > 0 or (n_particles == 0 and volume_res is None):
            if n_tris != n_polys:
                parts2.append(f"Polys: {poly_str} ({tri_str} tris)")
            else:
                parts2.append(f"Polys: {poly_str}")
        if n_particles > 0:
            parts2.append(f"Particles: {part_str}")
        if volume_res is not None:
            parts2.append(f"Vol: {volume_res[0]}x{volume_res[1]}x{volume_res[2]}")
        parts2.append(f"Time: {render_sec:.2f}s")
        if scene_name:
            parts2.append(f"Scene: {scene_name}")
        line2 = "  |  ".join(parts2)
        line1 = line1.encode("latin-1", "replace").decode("latin-1")
        line2 = line2.encode("latin-1", "replace").decode("latin-1")

    def _safe_bbox(txt, fnt):
        try:
            return draw.textbbox((0, 0), txt, font=fnt)
        except Exception:
            if hasattr(draw, "textsize"):
                w_t, h_t = draw.textsize(txt, font=fnt)
                return (0, 0, w_t, h_t)
            if hasattr(fnt, "getsize"):
                w_t, h_t = fnt.getsize(txt)
                return (0, 0, w_t, h_t)
            return (0, 0, len(txt) * 8, 14)

    bb1 = _safe_bbox(line1, f_main)
    bb2 = _safe_bbox(line2, f_sub)
    tw = max(bb1[2] - bb1[0], bb2[2] - bb2[0])
    th1 = bb1[3] - bb1[1]
    th2 = bb2[3] - bb2[1]

    pad_x = max(12, int(round(f_main_sz * 0.85)))
    pad_y = max(8, int(round(f_main_sz * 0.55)))
    line_gap = max(4, int(round(f_main_sz * 0.35)))
    accent_w = max(3, int(round(f_main_sz * 0.24)))
    accent_gap = max(8, int(round(f_main_sz * 0.55)))
    margin = max(14, int(round(scale_dim * 0.022)))
    radius = max(6, int(round(f_main_sz * 0.45)))

    box_w = min(w - margin * 2, pad_x * 2 + accent_w + accent_gap + tw)
    box_h = pad_y * 2 + th1 + line_gap + th2

    x0 = margin
    y1 = h - margin
    y0 = max(margin, y1 - box_h)
    x1 = x0 + box_w

    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=(14, 18, 26, 202),
        outline=(84, 102, 132, 165),
        width=max(1, int(round(scale_dim / 1000.0))),
    )

    ax0 = x0 + pad_x
    ay0 = y0 + pad_y
    ay1 = y1 - pad_y
    draw.rounded_rectangle(
        [ax0, ay0, ax0 + accent_w, ay1],
        radius=max(1, accent_w // 2),
        fill=(226, 114, 39, 255),
    )

    tx = ax0 + accent_w + accent_gap
    ty1 = y0 + pad_y - bb1[1]
    ty2 = y0 + pad_y + th1 + line_gap - bb2[1]
    draw.text((tx, ty1), line1, fill=(242, 246, 252, 255), font=f_main)
    draw.text((tx, ty2), line2, fill=(176, 190, 212, 255), font=f_sub)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _render_sop_studio_impl(
    sop_node,
    out_png,
    res=(1000, 660),
    ssaa=2,
    cam_angles=(34.0, 26.0),
    cam_dist_mult=1.65,
    fov_deg=36.0,
    look_offset=(0.0, 0.0, 0.0),
    cam_pos=None,
    cam_target=None,
    cam_up=None,
    material_mode="cd_matte",
    double_sided=False,
    wire_radius=0.0,
    frame=1,
    add_floor=True,
    floor_y=None,
    bg_top=(0.06, 0.075, 0.105),
    bg_bot=(0.10, 0.12, 0.16),
    floor_color=(0.085, 0.095, 0.125),
    floor_grid=False,
    key_intensity=2.35,
    fill_intensity=0.62,
    rim_intensity=1.05,
    ambient_intensity=0.28,
    exposure=1.05,
    backend="auto",
    shadow_res=None,
    lighting_mode="auto",
    tile_region=None,
    tile_pad=24,
    show_hud=False,
    hud_filename=None,
    particle_style="sphere",
    particle_scale=1.0,
    particle_motion_stretch=0.04,
    volume_mode="auto",
    volume_density=1.0,
    volume_emission=1.2,
    volume_smoke_color=(0.80, 0.83, 0.88),
    volume_steps=96,
):
    global _LAST_BACKEND, _LAST_LIGHTING, _LAST_STATS
    t_render_start = time.perf_counter()
    vmode = (volume_mode or "auto").strip().lower()
    enable_vol = vmode != "off"
    if vmode == "thick_smoke":
        volume_density = volume_density * 2.2
        volume_smoke_color = (0.34, 0.36, 0.40)
    elif vmode == "fire":
        volume_density = volume_density * 1.45
        volume_emission = volume_emission * 1.85
        volume_smoke_color = (0.26, 0.27, 0.30)
    elif vmode == "light_mist":
        volume_density = volume_density * 0.45
        volume_smoke_color = (0.90, 0.93, 0.98)

    mesh = _extract_sop_mesh(
        sop_node, frame=frame, material_mode=material_mode,
        double_sided=double_sided, wire_radius=wire_radius,
        particle_scale=particle_scale, particle_style=particle_style,
        enable_volumes=enable_vol,
    )
    if mesh is None:
        raise RuntimeError(f"Пустая геометрия на ноде {sop_node.path()} (кадр {frame})")

    P = mesh["P"]
    tris = mesh["tris"]
    Cd = mesh["Cd"]
    rough_t = mesh["rough"]
    metal_t = mesh["metal"]
    coat_t = mesh["coat"]
    fn = mesh["fn"]
    n_polys = mesh.get("n_polys", len(tris))
    n_tris = mesh.get("n_tris", len(tris))
    particles = mesh.get("particles")
    n_particles = mesh.get("n_particles", 0)
    volume = mesh.get("volume")
    vol_res = volume["res"] if volume is not None else None

    bmins = []
    bmaxs = []
    if len(P) > 0:
        bmins.append(P.min(axis=0))
        bmaxs.append(P.max(axis=0))
    if particles is not None and n_particles > 0:
        pp = particles["pos"]
        pr = particles["rad"][:, None]
        bmins.append((pp - pr).min(axis=0))
        bmaxs.append((pp + pr).max(axis=0))
    if volume is not None:
        bmins.append(volume["bmin"])
        bmaxs.append(volume["bmax"])
    bmin = np.min(np.stack(bmins, axis=0), axis=0)
    bmax = np.max(np.stack(bmaxs, axis=0), axis=0)
    center = 0.5 * (bmin + bmax) + np.array(look_offset, dtype=np.float32)
    size = bmax - bmin
    radius = float(max(np.linalg.norm(size) * 0.5, 0.15))

    if floor_y is None:
        floor_y = float(bmin[1]) - 0.002

    up_vec = np.array(cam_up, dtype=np.float32) if cam_up is not None else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    if cam_pos is not None and cam_target is not None:
        eye = np.array(cam_pos, dtype=np.float32)
        target_pt = np.array(cam_target, dtype=np.float32)
        dist = float(max(np.linalg.norm(target_pt - eye), 0.5))
        cam_r, cam_u, cam_f = _look_at(eye, target_pt, up=up_vec)
    else:
        az = math.radians(cam_angles[0])
        el = math.radians(cam_angles[1])
        dist = radius * cam_dist_mult / math.tan(math.radians(fov_deg * 0.5)) * 0.52
        eye = center + np.array([
            dist * math.cos(el) * math.sin(az),
            dist * math.sin(el),
            dist * math.cos(el) * math.cos(az),
        ], dtype=np.float32)
        cam_r, cam_u, cam_f = _look_at(eye, center, up=up_vec)

    res_w, res_h = int(res[0]), int(res[1])
    W_full = res_w * ssaa
    H_full = res_h * ssaa
    tan_half_y = math.tan(math.radians(fov_deg * 0.5))
    aspect = float(W_full) / float(H_full)
    tan_half_x = tan_half_y * aspect
    near = max(0.02, min(dist * 0.005, 0.4))

    # Optional distributed tile sub-region (x0, y0, x1, y1) in final output pixel coordinates
    if tile_region is not None:
        tx0 = max(0, min(res_w - 1, int(tile_region[0])))
        ty0 = max(0, min(res_h - 1, int(tile_region[1])))
        tx1 = max(tx0 + 1, min(res_w, int(tile_region[2])))
        ty1 = max(ty0 + 1, min(res_h, int(tile_region[3])))
        pad_px = max(0, int(tile_pad))
        px0 = max(0, tx0 - pad_px)
        py0 = max(0, ty0 - pad_px)
        px1 = min(res_w, tx1 + pad_px)
        py1 = min(res_h, ty1 + pad_px)
        sx_min = px0 * ssaa
        sy_min = py0 * ssaa
        sx_max = px1 * ssaa
        sy_max = py1 * ssaa
        W = sx_max - sx_min
        H = sy_max - sy_min
        u_min = (float(sx_min) / float(W_full)) * 2.0 - 1.0
        u_max = (float(sx_max) / float(W_full)) * 2.0 - 1.0
        v_max = 1.0 - (float(sy_min) / float(H_full)) * 2.0
        v_min = 1.0 - (float(sy_max) / float(H_full)) * 2.0
        ndc_bounds = (u_min, u_max, v_min, v_max)
        padded_out_res = (px1 - px0, py1 - py0)
        crop_box = (tx0 - px0, ty0 - py0, tx1 - px0, ty1 - py0)
    else:
        sx_min = 0
        sy_min = 0
        W = W_full
        H = H_full
        ndc_bounds = (-1.0, 1.0, -1.0, 1.0)
        padded_out_res = (res_w, res_h)
        crop_box = None

    # -----------------------------------------------------------------
    # Resolve Lighting Rig: Native Houdini /obj Lights vs 3-Point Studio
    # -----------------------------------------------------------------
    cam_yaw_deg = math.degrees(math.atan2(float(-cam_f[0]), float(-cam_f[2])))
    light_base = cam_yaw_deg if cam_pos is not None else cam_angles[0]
    key_az = math.radians(light_base + 42.0)
    key_el = math.radians(52.0)
    key_dir = np.array([
        math.cos(key_el) * math.sin(key_az),
        math.sin(key_el),
        math.cos(key_el) * math.cos(key_az),
    ], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)

    fill_az = math.radians(light_base - 62.0)
    fill_el = math.radians(24.0)
    fill_dir = np.array([
        math.cos(fill_el) * math.sin(fill_az),
        math.sin(fill_el),
        math.cos(fill_el) * math.cos(fill_az),
    ], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    rim_az = math.radians(light_base + 158.0)
    rim_el = math.radians(36.0)
    rim_dir = np.array([
        math.cos(rim_el) * math.sin(rim_az),
        math.sin(rim_el),
        math.cos(rim_el) * math.cos(rim_az),
    ], dtype=np.float32)
    rim_dir /= np.linalg.norm(rim_dir)

    lmode = (lighting_mode or "auto").strip().lower()
    scene_info = extract_scene_lights() if lmode in ("auto", "scene", "hybrid") else {"total_count": 0, "lights": [], "has_env": False, "has_amb": False}
    use_scene = (lmode in ("scene", "hybrid")) or (lmode == "auto" and scene_info["total_count"] > 0)

    if use_scene:
        lights_list = [dict(lt) for lt in scene_info["lights"]]
        _LAST_LIGHTING = "hybrid" if lmode == "hybrid" else "scene"

        # Environment & ambient from native envlight / ambient nodes
        if scene_info["has_env"]:
            env_sky_col = (scene_info["env_color"] * 0.34).astype(np.float32)
            env_gnd_col = (scene_info["env_color"] * 0.09).astype(np.float32)
        else:
            # Subtle night/interior floor so unlit faces aren't pure flat 0 when hybrid/auto
            base_a = 0.10 if lmode == "hybrid" else 0.03
            env_sky_col = np.array([0.74, 0.82, 0.98], dtype=np.float32) * base_a
            env_gnd_col = np.array([0.18, 0.17, 0.21], dtype=np.float32) * base_a
        flat_amb_col = scene_info["amb_color"].astype(np.float32)

        if lmode == "hybrid":
            # Add gentle studio rim fill so silhouette reads cleanly alongside native scene lights
            if len(lights_list) < 16:
                lights_list.append({
                    "name": "_studio_rim",
                    "kind": 0,
                    "pos": np.zeros(3, dtype=np.float32),
                    "dir": rim_dir,
                    "color": np.array([0.95, 0.98, 1.0], dtype=np.float32) * (rim_intensity * 0.28),
                    "atten_type": 0,
                    "atten_radius": 1.0,
                    "cos_inner": 1.0,
                    "cos_outer": -2.0,
                    "casts_shadow": False,
                    "is_shadow_caster": False,
                    "power_score": 0.0,
                })

        # Select primary shadow-casting light (prefer Distant/Sun, else brightest Spot/Point)
        has_shadow = False
        shadow_dir = key_dir
        best_sc_idx = -1
        for idx, lt in enumerate(lights_list):
            if lt.get("casts_shadow"):
                best_sc_idx = idx
                break
        if best_sc_idx >= 0:
            has_shadow = True
            lights_list[best_sc_idx]["is_shadow_caster"] = True
            sc_lt = lights_list[best_sc_idx]
            if sc_lt["kind"] == 0:
                shadow_dir = sc_lt["dir"]
            else:
                v_to_l = sc_lt["pos"] - center
                vlen = float(np.linalg.norm(v_to_l))
                shadow_dir = (v_to_l / vlen).astype(np.float32) if vlen > 1e-4 else key_dir
    else:
        _LAST_LIGHTING = "studio"
        has_shadow = True
        shadow_dir = key_dir
        env_sky_col = np.array([0.74, 0.82, 0.98], dtype=np.float32) * ambient_intensity
        env_gnd_col = np.array([0.18, 0.17, 0.21], dtype=np.float32) * ambient_intensity
        flat_amb_col = np.zeros(3, dtype=np.float32)
        lights_list = [
            {
                "name": "_studio_key", "kind": 0, "pos": np.zeros(3, dtype=np.float32), "dir": key_dir,
                "color": np.array([1.0, 0.96, 0.90], dtype=np.float32) * key_intensity,
                "atten_type": 0, "atten_radius": 1.0, "cos_inner": 1.0, "cos_outer": -2.0,
                "casts_shadow": True, "is_shadow_caster": True,
            },
            {
                "name": "_studio_fill", "kind": 0, "pos": np.zeros(3, dtype=np.float32), "dir": fill_dir,
                "color": np.array([0.76, 0.88, 1.0], dtype=np.float32) * fill_intensity,
                "atten_type": 0, "atten_radius": 1.0, "cos_inner": 1.0, "cos_outer": -2.0,
                "casts_shadow": False, "is_shadow_caster": False,
            },
            {
                "name": "_studio_rim", "kind": 0, "pos": np.zeros(3, dtype=np.float32), "dir": rim_dir,
                "color": np.array([0.95, 0.98, 1.0], dtype=np.float32) * rim_intensity,
                "atten_type": 0, "atten_radius": 1.0, "cos_inner": 1.0, "cos_outer": -2.0,
                "casts_shadow": False, "is_shadow_caster": False,
            },
        ]

    def _finalize_and_save(pil_img, used_be):
        global _LAST_STATS
        elapsed = time.perf_counter() - t_render_start
        _LAST_STATS = {
            "polygons": int(n_polys),
            "triangles": int(n_tris),
            "particles": int(n_particles),
            "volume_res": vol_res,
            "render_time": float(elapsed),
            "res": (res_w, res_h),
            "backend": used_be,
            "lighting": _LAST_LIGHTING,
        }
        if show_hud and tile_region is None:
            hip_p = ""
            try:
                hp = hou.hipFile.path()
                if hp and not hp.lower().endswith("untitled.hip"):
                    hip_p = os.path.basename(hp)
            except Exception:
                pass
            pil_img = _draw_render_hud(
                pil_img,
                filename=hud_filename or os.path.basename(out_png),
                n_polys=n_polys,
                n_tris=n_tris,
                render_sec=elapsed,
                res=(res_w, res_h),
                backend_name=used_be,
                lighting_name=_LAST_LIGHTING,
                scene_name=hip_p or None,
                n_particles=n_particles,
                volume_res=vol_res,
            )
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        pil_img.save(out_png, "PNG", optimize=True)
        return out_png

    # -----------------------------------------------------------------
    # Fast Path: Hardware-Accelerated OpenGL 3.3 Core GPU Renderer
    # -----------------------------------------------------------------
    req_backend = (backend or "auto").strip().lower()
    if req_backend in ("auto", "gpu"):
        gpu_ctx = _gpu_mod.get_gpu_context() if _gpu_mod is not None else None
        if gpu_ctx is not None:
            try:
                max_tex = int(getattr(gpu_ctx, "max_tex_size", 8192) or 8192)
                gpu_W, gpu_H, gpu_ssaa = W, H, ssaa
                if (gpu_W > max_tex or gpu_H > max_tex) and gpu_ssaa > 1:
                    gpu_ssaa = 1
                    gpu_W = padded_out_res[0]
                    gpu_H = padded_out_res[1]
                u8 = gpu_ctx.render_mesh(
                    P=P, tris=tris, Cd=Cd, rough_t=rough_t, metal_t=metal_t, coat_t=coat_t, fn=fn,
                    W=gpu_W, H=gpu_H, ssaa=gpu_ssaa,
                    eye=eye, cam_r=cam_r, cam_u=cam_u, cam_f=cam_f,
                    tan_half_x=tan_half_x, tan_half_y=tan_half_y, near=near, dist=dist,
                    center=center, radius=radius,
                    lights_list=lights_list, shadow_dir=shadow_dir, has_shadow=has_shadow,
                    env_sky_col=env_sky_col, env_gnd_col=env_gnd_col, flat_amb_col=flat_amb_col,
                    double_sided=double_sided, add_floor=add_floor, floor_y=floor_y,
                    bg_top=bg_top, bg_bot=bg_bot, floor_color=floor_color, floor_grid=floor_grid,
                    exposure=exposure,
                    sm_size=int(shadow_res) if shadow_res is not None else (2048 if max(res_w, res_h) >= 2560 else 1536),
                    ndc_bounds=ndc_bounds,
                    particles=particles,
                    particle_style=particle_style,
                    particle_motion_stretch=particle_motion_stretch,
                    volume=volume,
                    volume_density=volume_density,
                    volume_emission=volume_emission,
                    volume_smoke_color=volume_smoke_color,
                    volume_steps=volume_steps,
                )
                _LAST_BACKEND = "gpu"
                pil_img = Image.fromarray(u8, mode="RGB")
                if gpu_ssaa > 1:
                    lanczos = getattr(Image, "Resampling", Image).LANCZOS
                    pil_img = pil_img.resize(padded_out_res, lanczos)
                if crop_box is not None:
                    pil_img = pil_img.crop(crop_box)
                return _finalize_and_save(pil_img, "gpu")
            except Exception as gpu_err:
                if req_backend == "gpu":
                    raise RuntimeError(f"GPU Studio Render failed: {gpu_err}") from gpu_err
                # Auto mode: fall back cleanly to CPU NumPy renderer
        elif req_backend == "gpu":
            info = get_gpu_info()
            raise RuntimeError(f"GPU Studio Render unavailable: {info.get('error', 'No OpenGL 3.3+ GPU')}")

    # -----------------------------------------------------------------
    # Fallback / Explicit Path: Vectorized CPU NumPy Software Renderer
    # -----------------------------------------------------------------
    _LAST_BACKEND = "cpu"
    # If particles exist in CPU mode, convert them into compact 8-tri octahedra
    if particles is not None and n_particles > 0 and (particle_style or "sphere").lower() != "off":
        max_cpu_p = min(n_particles, 15000)
        pp = particles["pos"][:max_cpu_p]
        pr = particles["rad"][:max_cpu_p]
        pc = particles["cd"][:max_cpu_p]
        pro = particles["rough"][:max_cpu_p]
        oct_v = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]
        ], dtype=np.float32)
        oct_f = np.array([
            [0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
            [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5],
        ], dtype=np.int32)
        base_v = len(P)
        p_verts = (pp[:, None, :] + oct_v[None, :, :] * pr[:, None, None]).reshape(-1, 3)
        offs = (np.arange(max_cpu_p, dtype=np.int32) * 6 + base_v)[:, None, None]
        p_tris = (oct_f[None, :, :] + offs).reshape(-1, 3)
        pv0, pv1, pv2 = p_verts[p_tris[:, 0] - base_v], p_verts[p_tris[:, 1] - base_v], p_verts[p_tris[:, 2] - base_v]
        p_fn = np.cross(pv1 - pv0, pv2 - pv0)
        p_fn /= np.maximum(np.linalg.norm(p_fn, axis=1, keepdims=True), 1e-8)
        p_cd_t = np.repeat(pc, 8, axis=0)
        p_r_t = np.repeat(pro, 8)
        p_m_t = np.full(max_cpu_p * 8, float(particles.get("metal", 0.05)), dtype=np.float32)
        p_c_t = np.full(max_cpu_p * 8, float(particles.get("coat", 0.35)), dtype=np.float32)
        if len(P) > 0:
            P = np.concatenate([P, p_verts], axis=0)
            tris = np.concatenate([tris, p_tris], axis=0)
            Cd = np.concatenate([Cd, p_cd_t], axis=0)
            rough_t = np.concatenate([rough_t, p_r_t], axis=0)
            metal_t = np.concatenate([metal_t, p_m_t], axis=0)
            coat_t = np.concatenate([coat_t, p_c_t], axis=0)
            fn = np.concatenate([fn, p_fn], axis=0)
        else:
            P, tris, Cd, rough_t, metal_t, coat_t, fn = p_verts, p_tris, p_cd_t, p_r_t, p_m_t, p_c_t, p_fn

    rel = P - eye
    cx_p = rel @ cam_r
    cy_p = rel @ cam_u
    cz_p = rel @ cam_f

    v0 = P[tris[:, 0]]
    v1 = P[tris[:, 1]]
    v2 = P[tris[:, 2]]

    z0 = cz_p[tris[:, 0]]
    z1 = cz_p[tris[:, 1]]
    z2 = cz_p[tris[:, 2]]

    vis = (z0 > near) & (z1 > near) & (z2 > near)

    tri_cent = (v0 + v1 + v2) * (1.0 / 3.0)
    view_dir_t = eye - tri_cent
    ndotv = np.sum(fn * view_dir_t, axis=1)
    if double_sided:
        flip = ndotv < 0.0
        fn = np.where(flip[:, None], -fn, fn)
    else:
        vis &= (ndotv > -1e-5)

    inv_z0 = 1.0 / np.maximum(z0, near)
    inv_z1 = 1.0 / np.maximum(z1, near)
    inv_z2 = 1.0 / np.maximum(z2, near)

    sx0 = (cx_p[tris[:, 0]] * inv_z0 / tan_half_x * 0.5 + 0.5) * W_full - sx_min
    sy0 = (0.5 - cy_p[tris[:, 0]] * inv_z0 / tan_half_y * 0.5) * H_full - sy_min
    sx1 = (cx_p[tris[:, 1]] * inv_z1 / tan_half_x * 0.5 + 0.5) * W_full - sx_min
    sy1 = (0.5 - cy_p[tris[:, 1]] * inv_z1 / tan_half_y * 0.5) * H_full - sy_min
    sx2 = (cx_p[tris[:, 2]] * inv_z2 / tan_half_x * 0.5 + 0.5) * W_full - sx_min
    sy2 = (0.5 - cy_p[tris[:, 2]] * inv_z2 / tan_half_y * 0.5) * H_full - sy_min

    sm_data = (
        _rasterize_shadow_map(
            v0, v1, v2, shadow_dir, center, radius,
            sm_size=int(shadow_res) if shadow_res is not None else 768,
        )
        if has_shadow
        else None
    )

    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    tri_id = np.full((H, W), -1, dtype=np.int32)

    minx = np.maximum(0, np.floor(np.minimum(np.minimum(sx0, sx1), sx2)).astype(np.int32))
    maxx = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(sx0, sx1), sx2)).astype(np.int32))
    miny = np.maximum(0, np.floor(np.minimum(np.minimum(sy0, sy1), sy2)).astype(np.int32))
    maxy = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(sy0, sy1), sy2)).astype(np.int32))

    area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0)
    vis &= (np.abs(area) > 1e-4) & (minx <= maxx) & (miny <= maxy)
    idxs = np.nonzero(vis)[0]

    for i in idxs:
        ix0, ix1, iy0, iy1 = minx[i], maxx[i], miny[i], maxy[i]
        ax, ay, iz_a = sx0[i], sy0[i], inv_z0[i]
        bx, by, iz_b = sx1[i], sy1[i], inv_z1[i]
        cx_i, cy_i, iz_c = sx2[i], sy2[i], inv_z2[i]
        inv_a = 1.0 / area[i]

        xs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
        px = xs[None, :]
        py = ys[:, None]

        w0 = ((bx - px) * (cy_i - py) - (by - py) * (cx_i - px)) * inv_a
        w1 = ((cx_i - px) * (ay - py) - (cy_i - py) * (ax - px)) * inv_a
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not mask.any():
            continue

        inv_z = w0 * iz_a + w1 * iz_b + w2 * iz_c
        z = 1.0 / np.maximum(inv_z, 1e-8)

        sub_z = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = mask & (z < sub_z)
        if upd.any():
            sub_z[upd] = z[upd]
            tri_id[iy0:iy1 + 1, ix0:ix1 + 1][upd] = i

    u_ndc = (np.arange(W, dtype=np.float32) + sx_min + 0.5) / float(W_full) * 2.0 - 1.0
    v_ndc = 1.0 - (np.arange(H, dtype=np.float32) + sy_min + 0.5) / float(H_full) * 2.0
    ug, vg = np.meshgrid(u_ndc, v_ndc)

    ray_cam_x = ug * tan_half_x
    ray_cam_y = vg * tan_half_y
    ray_step = (
        ray_cam_x[:, :, None] * cam_r[None, None, :]
        + ray_cam_y[:, :, None] * cam_u[None, None, :]
        + cam_f[None, None, :]
    )
    ray_norm = np.linalg.norm(ray_step, axis=2, keepdims=True)
    ray_dir = ray_step / np.maximum(ray_norm, 1e-8)

    t_bg = np.clip((vg + 1.0) * 0.5, 0.0, 1.0)[:, :, None]
    bg_t = np.array(bg_top, dtype=np.float32)[None, None, :]
    bg_b = np.array(bg_bot, dtype=np.float32)[None, None, :]
    rad_vig = np.clip(1.0 - 0.24 * (ug ** 2 + vg ** 2), 0.65, 1.0)[:, :, None]
    img = (bg_b * (1.0 - t_bg) + bg_t * t_bg) * rad_vig

    hit_mesh = tri_id >= 0
    if add_floor:
        denom = ray_step[:, :, 1]
        t_fl = np.where(denom < -1e-5, (floor_y - eye[1]) / np.minimum(denom, -1e-5), 1e9)
        hit_fl = (~hit_mesh) & (t_fl > near) & (t_fl < radius * 16.0)
        if hit_fl.any():
            fl_pos = eye[None, :] + t_fl[hit_fl, None] * ray_step[hit_fl]
            fl_dist = np.linalg.norm(fl_pos[:, [0, 2]] - center[[0, 2]], axis=1)
            fade = np.exp(-((fl_dist / (radius * 4.8)) ** 2))

            fl_sh = _sample_shadow_pcf(fl_pos, sm_data, bias=radius * 0.012) if sm_data is not None else np.ones(len(fl_pos), dtype=np.float32)
            fl_ao = 0.55 + 0.45 * np.clip(fl_dist / max(radius * 1.15, 0.1), 0.0, 1.0)

            fl_albedo = np.array(floor_color, dtype=np.float32)[None, :]
            if floor_grid:
                g_step = max(0.25, round(radius * 0.35, 2))
                gx = np.abs(((fl_pos[:, 0] / g_step) + 0.5) % 1.0 - 0.5)
                gz = np.abs(((fl_pos[:, 2] / g_step) + 0.5) % 1.0 - 0.5)
                line = ((gx < 0.015) | (gz < 0.015)).astype(np.float32)[:, None]
                fl_albedo = fl_albedo * (1.0 - 0.25 * line) + np.array([[0.30, 0.33, 0.40]], dtype=np.float32) * (0.25 * line)

            fl_lit = (env_sky_col[None, :] * 1.25 + flat_amb_col[None, :]) * fl_ao[:, None]
            for lt in lights_list:
                L_fl, rad_fl = _eval_light_cpu(lt, fl_pos)
                ndotl_fl = np.maximum(0.0, L_fl[:, 1:2])
                lsh_fl = (0.35 + 0.65 * fl_sh[:, None]) if lt.get("is_shadow_caster") else 1.0
                fl_lit = fl_lit + rad_fl * (0.36 * ndotl_fl * lsh_fl)
            fl_col = fl_albedo * fl_lit
            img[hit_fl] = img[hit_fl] * (1.0 - fade[:, None]) + fl_col * fade[:, None]

    if hit_mesh.any():
        ssao = _compute_ssao(
            zbuf,
            hit_mesh,
            radius_px=max(4, int(5 * ssaa)),
            strength=0.48,
            d_scale_override=dist if tile_region is not None else None,
        )
        tid = tri_id[hit_mesh]
        z_m = zbuf[hit_mesh]
        wpos = eye[None, :] + z_m[:, None] * ray_step[hit_mesh]
        N = fn[tid]
        V = -ray_dir[hit_mesh]
        albedo = Cd[tid]
        rough = rough_t[tid][:, None]
        metal = metal_t[tid][:, None]
        coat = coat_t[tid][:, None]
        ao = ssao[hit_mesh][:, None]

        sh = (
            _sample_shadow_pcf(wpos, sm_data, bias=radius * 0.014)[:, None]
            if sm_data is not None
            else np.ones((len(wpos), 1), dtype=np.float32)
        )

        ndotv = np.clip(np.sum(N * V, axis=1, keepdims=True), 0.001, 1.0)
        F0 = 0.04 * (1.0 - metal) + albedo * metal
        fresnel = F0 + (1.0 - F0) * ((1.0 - ndotv) ** 5)

        hemi = np.clip(N[:, 1:2] * 0.5 + 0.5, 0.0, 1.0)
        sky_c = env_sky_col[None, :]
        gnd_c = env_gnd_col[None, :]
        env_amb = (gnd_c * (1.0 - hemi) + sky_c * hemi) + flat_amb_col[None, :]

        R = 2.0 * ndotv * N - V
        r_y = R[:, 1:2]
        sb_band = np.exp(-((r_y - 0.58) / (0.16 + rough * 0.40)) ** 2)
        sb_horz = np.exp(-((r_y + 0.08) / (0.12 + rough * 0.30)) ** 2) * 0.22
        env_spec = (sky_c * (0.64 + 4.82 * sb_band) + gnd_c * (1.0 + 3.57 * sb_horz)) * (1.0 - rough * 0.55)

        col = (albedo * (1.0 - metal) * env_amb + fresnel * env_spec * (0.32 + 0.58 * metal)) * ao

        spec_pow = np.clip(2.0 / np.maximum(rough ** 2, 0.015) - 2.0, 4.0, 220.0)
        spec_norm = (spec_pow + 8.0) / (8.0 * math.pi)
        for lt in lights_list:
            Ldir, Lrad = _eval_light_cpu(lt, wpos)
            ndotl = np.clip(np.sum(N * Ldir, axis=1, keepdims=True), 0.0, 1.0)
            Hvec = V + Ldir
            Hvec = Hvec / np.maximum(np.linalg.norm(Hvec, axis=1, keepdims=True), 1e-8)
            ndoth = np.clip(np.sum(N * Hvec, axis=1, keepdims=True), 0.0, 1.0)

            diff = albedo * (1.0 - metal) / math.pi
            spec = fresnel * spec_norm * (ndoth ** spec_pow) * 0.65
            if float(coat.max()) > 0.01:
                cc_spec = coat * 0.14 * ((1.0 - ndotv) ** 3 + 0.25) * (ndoth ** 96.0) * 14.0
                spec = spec + cc_spec

            Lsh = sh if lt.get("is_shadow_caster") else 1.0
            col += (diff + spec) * Lrad * ndotl * Lsh

        img[hit_mesh] = col

    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    img = _aces_tonemap(img * exposure)
    img = np.power(np.clip(img, 0.0, 1.0), 1.0 / 2.2)
    u8 = (img * 255.0 + 0.5).astype(np.uint8)

    pil_img = Image.fromarray(u8, mode="RGB")
    if ssaa > 1:
        lanczos = getattr(Image, "Resampling", Image).LANCZOS
        pil_img = pil_img.resize(padded_out_res, lanczos)
    if crop_box is not None:
        pil_img = pil_img.crop(crop_box)

    return _finalize_and_save(pil_img, "cpu")


def _load_font(size, bold=False):
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Verdana.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Geneva.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                if path.lower().endswith(".ttc"):
                    return ImageFont.truetype(path, size, index=0)
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def compose_showcase_grid(
    panels,
    out_png,
    title=None,
    subtitle=None,
    cols=None,
    bg_color=(16, 19, 25),
    card_bg=(24, 28, 36),
    border_color=(46, 54, 68),
    accent_color=(98, 178, 255),
    pad=24,
    gap=18,
):
    """Compose 1..N rendered PNG panels into a sleek dark-studio showcase sheet with crisp titles."""
    imgs = [Image.open(p["path"]).convert("RGB") for p in panels]
    pw, ph = imgs[0].size
    n = len(panels)
    if cols is None:
        cols = n if n <= 3 else 2
    rows = int(math.ceil(n / float(cols)))

    header_h = 0
    if title:
        header_h = 74 if subtitle else 50
    label_h = 56 if any(p.get("sub") for p in panels) else 38

    total_w = pad * 2 + cols * pw + (cols - 1) * gap
    total_h = pad * 2 + header_h + rows * (ph + label_h) + (rows - 1) * gap

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(15, bold=False)
    f_lbl = _load_font(17, bold=True)
    f_lbl_sub = _load_font(13, bold=False)

    if title:
        draw.rectangle([pad, pad + 4, pad + 5, pad + (52 if subtitle else 30)], fill=accent_color)
        draw.text((pad + 16, pad + 2), title, fill=(242, 246, 252), font=f_title)
        if subtitle:
            draw.text((pad + 16, pad + 36), subtitle, fill=(156, 168, 188), font=f_sub)

    for idx, (p, im) in enumerate(zip(panels, imgs)):
        r = idx // cols
        c = idx % cols
        row_items = min(cols, n - r * cols)
        row_offset_x = ((cols - row_items) * (pw + gap)) // 2

        x = pad + row_offset_x + c * (pw + gap)
        y = pad + header_h + r * (ph + label_h + gap)

        draw.rounded_rectangle(
            [x - 1, y - 1, x + pw + 1, y + ph + label_h + 1],
            radius=10, fill=card_bg, outline=border_color, width=1
        )
        canvas.paste(im, (x, y))

        draw.line([x, y + ph, x + pw, y + ph], fill=border_color, width=1)
        draw.text((x + 14, y + ph + 9), p["label"], fill=(238, 242, 248), font=f_lbl)
        if p.get("sub"):
            draw.text((x + 14, y + ph + 32), p["sub"], fill=(150, 164, 186), font=f_lbl_sub)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, "PNG", optimize=True)
    return out_png
