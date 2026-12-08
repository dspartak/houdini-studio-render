"""
OpenGL 3.3 Core GPU Backend for Houdini Studio Render (`studio_render_gpu.py`).

Uses only libraries shipped natively with SideFX Houdini 20.5 (`hutil.Qt` / `PySide2` + `OpenGL.GL` + `numpy`):
  - Zero third-party pip dependencies
  - Works in both headless `hython` scripts and live Houdini UI (saves/restores active Qt OpenGL context)
  - 3-Pass Hardware-Accelerated Deferred PBR Pipeline matching CPU `studio_render.py`:
      Pass 1: Orthographic Key-Light Shadow Map (`GL_DEPTH_COMPONENT32F`, default 1536x1536)
      Pass 2: Perspective MRT G-Buffer (`Albedo+Rough`, `Normal+Metal`, `LinearDepth+Coat+Hit`)
      Pass 3: Fullscreen Deferred PBR + 3x3 PCF Soft Shadows + 12-tap SSAO + Studio Floor Grid + ACES Filmic
"""

import ctypes
import math
import sys
import numpy as np


_SHADOW_VERT = r"""
#version 330 core
layout(location = 0) in vec3 in_pos;

uniform vec3 u_sm_eye;
uniform vec3 u_sm_r;
uniform vec3 u_sm_u;
uniform vec3 u_sm_f;
uniform float u_sm_inv_ext;
uniform float u_sm_zfar;

void main() {
    vec3 d = in_pos - u_sm_eye;
    float lx = dot(d, u_sm_r) * u_sm_inv_ext;
    float ly = dot(d, u_sm_u) * u_sm_inv_ext;
    float lz = dot(d, u_sm_f);
    // Map linear depth [0, u_sm_zfar] -> NDC z [-1, 1] -> depth texture [0, 1]
    float ndc_z = (lz / u_sm_zfar) * 2.0 - 1.0;
    gl_Position = vec4(lx, ly, ndc_z, 1.0);
}
"""

_SHADOW_FRAG = r"""
#version 330 core
void main() {
    // Hardware writes gl_FragCoord.z into GL_DEPTH_COMPONENT32F automatically
}
"""


_GBUF_VERT = r"""
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec3 in_albedo;
layout(location = 3) in vec3 in_pbr; // x=rough, y=metal, z=coat

uniform vec3 u_eye;
uniform vec3 u_cam_r;
uniform vec3 u_cam_u;
uniform vec3 u_cam_f;
uniform float u_tan_x;
uniform float u_tan_y;
uniform float u_near;
uniform float u_far;
uniform vec4 u_tile_xform; // (u_scale, u_bias, v_scale, v_bias)

out vec3 v_wpos;
out vec3 v_nrm;
out vec3 v_albedo;
out vec3 v_pbr;
out float v_lin_z;

void main() {
    vec3 rel = in_pos - u_eye;
    float cx = dot(rel, u_cam_r);
    float cy = dot(rel, u_cam_u);
    float cz = dot(rel, u_cam_f);

    float A = (u_far + u_near) / (u_far - u_near);
    float B = (-2.0 * u_far * u_near) / (u_far - u_near);

    v_wpos = in_pos;
    v_nrm = in_nrm;
    v_albedo = in_albedo;
    v_pbr = in_pbr;
    v_lin_z = cz;

    float clip_x = (cx / u_tan_x) * u_tile_xform.x + cz * u_tile_xform.y;
    float clip_y = (cy / u_tan_y) * u_tile_xform.z + cz * u_tile_xform.w;
    gl_Position = vec4(clip_x, clip_y, A * cz + B, cz);
}
"""

_GBUF_FRAG = r"""
#version 330 core
in vec3 v_wpos;
in vec3 v_nrm;
in vec3 v_albedo;
in vec3 v_pbr;
in float v_lin_z;

uniform vec3 u_eye;
uniform int u_double_sided;

layout(location = 0) out vec4 out_albedo_rough;
layout(location = 1) out vec4 out_nrm_metal;
layout(location = 2) out vec4 out_depth_coat_hit;

void main() {
    vec3 N = normalize(v_nrm);
    vec3 V = u_eye - v_wpos;
    float ndv = dot(N, V);
    if (u_double_sided != 0) {
        if (ndv < 0.0) N = -N;
    } else {
        if (ndv <= -1e-5) discard;
    }
    out_albedo_rough = vec4(v_albedo, v_pbr.x);
    out_nrm_metal    = vec4(N, v_pbr.y);
    out_depth_coat_hit = vec4(v_lin_z, v_pbr.z, 1.0, 1.0);
}
"""


_DEFERRED_VERT = r"""
#version 330 core
out vec2 v_uv;
void main() {
    // Fullscreen triangle covering [-1, 1]^2
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
"""

_DEFERRED_FRAG = r"""
#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_tex_albedo_rough;
uniform sampler2D u_tex_nrm_metal;
uniform sampler2D u_tex_depth_coat_hit;
uniform sampler2D u_tex_shadow;

uniform vec2 u_res;
uniform vec4 u_ndc_bounds; // (u_min, u_max, v_min, v_max)
uniform vec3 u_eye;
uniform vec3 u_cam_r;
uniform vec3 u_cam_u;
uniform vec3 u_cam_f;
uniform float u_tan_x;
uniform float u_tan_y;
uniform float u_near;

uniform vec3 u_center;
uniform float u_radius;
uniform int u_add_floor;
uniform float u_floor_y;
uniform vec3 u_bg_top;
uniform vec3 u_bg_bot;
uniform vec3 u_floor_color;
uniform int u_floor_grid;

// Multi-light array (supports up to 16 native Houdini /obj lights or 3-point studio rig)
// u_light_pos_kind[i]: xyz = world pos (for point/spot), w = kind (0=distant, 1=point, 2=spot/area)
// u_light_dir_atten[i]: xyz = dir toward light (kind 0) OR emit dir -Z (kind 2), w = atten_type (0=none,1=half,2=phys)
// u_light_col_rad[i]:   xyz = linear RGB * intensity, w = atten_radius / soft_radius
// u_light_cone[i]:      x = cos_inner, y = cos_outer, z = casts_shadow_flag (1.0 for shadow caster), w = unused
const int MAX_LIGHTS = 16;
uniform int u_num_lights;
uniform vec4 u_light_pos_kind[16];
uniform vec4 u_light_dir_atten[16];
uniform vec4 u_light_col_rad[16];
uniform vec4 u_light_cone[16];

uniform vec3 u_env_sky_col;
uniform vec3 u_env_gnd_col;
uniform vec3 u_flat_amb_col;
uniform float u_exposure;
uniform int u_has_shadow;

uniform vec3 u_sm_eye;
uniform vec3 u_sm_r;
uniform vec3 u_sm_u;
uniform vec3 u_sm_f;
uniform float u_sm_inv_ext;
uniform float u_sm_zfar;
uniform float u_sm_size;

uniform float u_ssao_radius_px;
uniform float u_ssao_range;
uniform float u_ssao_strength;

const float PI = 3.14159265359;

float sample_shadow_pcf(vec3 wpos, float bias) {
    vec3 d = wpos - u_sm_eye;
    float lx = dot(d, u_sm_r) * u_sm_inv_ext;
    float ly = dot(d, u_sm_u) * u_sm_inv_ext;
    float lz = dot(d, u_sm_f);

    float u = lx * 0.5 + 0.5;
    float v = ly * 0.5 + 0.5;
    float margin = 1.5 / u_sm_size;
    if (u < margin || u > 1.0 - margin || v < margin || v > 1.0 - margin) {
        return 1.0;
    }
    float texel = 1.0 / u_sm_size;
    float lit = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float sm_d = texture(u_tex_shadow, vec2(u, v) + vec2(float(dx), float(dy)) * texel).r * u_sm_zfar;
            lit += (lz - bias <= sm_d) ? 1.0 : 0.0;
        }
    }
    return lit * (1.0 / 9.0);
}

float compute_ssao(vec2 uv, float depth) {
    float r = u_ssao_radius_px;
    float r07 = floor(r * 0.7);
    float r2 = r * 2.0;
    vec2 inv_res = 1.0 / u_res;
    vec2 offs[12] = vec2[12](
        vec2( r,  0.0), vec2(-r,  0.0), vec2(0.0,  r), vec2(0.0, -r),
        vec2( r07,  r07), vec2(-r07,  r07), vec2( r07, -r07), vec2(-r07, -r07),
        vec2( r2,  0.0), vec2(-r2,  0.0), vec2(0.0,  r2), vec2(0.0, -r2)
    );
    float rng = u_ssao_range;
    float occ = 0.0;
    for (int i = 0; i < 12; i++) {
        vec2 suv = clamp(uv + offs[i] * inv_res, vec2(0.0005), vec2(0.9995));
        vec4 sd = texture(u_tex_depth_coat_hit, suv);
        float sdepth = (sd.z > 0.5) ? sd.x : 1e9;
        float diff = depth - sdepth;
        if (diff > rng * 0.04 && diff < rng * 2.5) {
            occ += clamp((diff - rng * 0.04) / rng, 0.0, 1.0);
        }
    }
    occ *= (1.0 / 12.0);
    return clamp(1.0 - occ * u_ssao_strength * 1.85, 0.30, 1.0);
}

vec3 aces_tonemap(vec3 rgb) {
    vec3 x = max(rgb, vec3(0.0));
    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return clamp(mapped, vec3(0.0), vec3(1.0));
}

void eval_light(int idx, vec3 wpos, out vec3 L, out vec3 radiance, out float is_shadow_caster) {
    vec4 pk = u_light_pos_kind[idx];
    vec4 da = u_light_dir_atten[idx];
    vec4 cr = u_light_col_rad[idx];
    vec4 cn = u_light_cone[idx];

    int kind = int(pk.w + 0.5);
    int atten_type = int(da.w + 0.5);
    float soft_r = max(cr.w, 0.05);
    is_shadow_caster = cn.z;

    if (kind == 0) {
        // Distant / Sun directional light (da.xyz points TOWARD the light)
        L = normalize(da.xyz);
        radiance = cr.rgb;
        return;
    }

    vec3 to_l = pk.xyz - wpos;
    float d = length(to_l);
    L = to_l / max(d, 1e-5);

    float atten = 1.0;
    if (atten_type == 1) {
        // Half-distance attenuation
        atten = 1.0 / (1.0 + d / max(soft_r, 0.25));
    } else if (atten_type == 2) {
        // Physically-based inverse-square with soft area radius (prevents singularity)
        atten = 1.0 / (d * d + soft_r * soft_r);
    }

    float cone_mul = 1.0;
    if (kind == 2) {
        // Spot light or one-sided Area light (da.xyz is emission direction -Z)
        float cos_ang = dot(-L, normalize(da.xyz));
        cone_mul = smoothstep(cn.y, cn.x, cos_ang);
    }

    radiance = cr.rgb * (atten * cone_mul);
}

void main() {
    float u_ndc = mix(u_ndc_bounds.x, u_ndc_bounds.y, v_uv.x);
    float v_ndc = mix(u_ndc_bounds.z, u_ndc_bounds.w, v_uv.y);

    vec3 ray_step = (u_ndc * u_tan_x) * u_cam_r + (v_ndc * u_tan_y) * u_cam_u + u_cam_f;
    vec3 ray_dir = normalize(ray_step);

    // Studio backdrop gradient + soft radial vignette
    float t_bg = clamp((v_ndc + 1.0) * 0.5, 0.0, 1.0);
    float rad_vig = clamp(1.0 - 0.24 * (u_ndc * u_ndc + v_ndc * v_ndc), 0.65, 1.0);
    vec3 col = mix(u_bg_bot, u_bg_top, t_bg) * rad_vig;

    vec4 dch = texture(u_tex_depth_coat_hit, v_uv);
    bool hit_mesh = (dch.z > 0.5);

    if (!hit_mesh) {
        if (u_add_floor != 0 && ray_step.y < -1e-5) {
            float t_fl = (u_floor_y - u_eye.y) / ray_step.y;
            if (t_fl > u_near && t_fl < u_radius * 16.0) {
                vec3 fl_pos = u_eye + t_fl * ray_step;
                float fl_dist = length(fl_pos.xz - u_center.xz);
                float fade = exp(-pow(fl_dist / (u_radius * 4.8), 2.0));

                float fl_sh = (u_has_shadow != 0) ? sample_shadow_pcf(fl_pos, u_radius * 0.012) : 1.0;
                float fl_ao = 0.55 + 0.45 * clamp(fl_dist / max(u_radius * 1.15, 0.1), 0.0, 1.0);

                vec3 fl_albedo = u_floor_color;
                if (u_floor_grid != 0) {
                    float g_step = max(0.25, floor(u_radius * 0.35 * 100.0 + 0.5) / 100.0);
                    float gx = abs(fract(fl_pos.x / g_step + 0.5) - 0.5);
                    float gz = abs(fract(fl_pos.z / g_step + 0.5) - 0.5);
                    float line = (gx < 0.015 || gz < 0.015) ? 1.0 : 0.0;
                    fl_albedo = mix(fl_albedo, vec3(0.30, 0.33, 0.40), 0.25 * line);
                }

                // Accumulate ambient + ALL scene lights on the floor (creates real spotlight/point pools!)
                vec3 fl_lit = (u_env_sky_col * 1.25 + u_flat_amb_col) * fl_ao;
                for (int li = 0; li < MAX_LIGHTS; li++) {
                    if (li >= u_num_lights) break;
                    vec3 L, rad;
                    float is_sc;
                    eval_light(li, fl_pos, L, rad, is_sc);
                    float ndotl = max(0.0, L.y);
                    if (ndotl <= 0.0) continue;
                    float lsh = (is_sc > 0.5) ? (0.35 + 0.65 * fl_sh) : 1.0;
                    fl_lit += rad * (0.36 * ndotl * lsh);
                }
                vec3 fl_col = fl_albedo * fl_lit;
                col = mix(col, fl_col, fade);
            }
        }
    } else {
        vec4 ar = texture(u_tex_albedo_rough, v_uv);
        vec4 nm = texture(u_tex_nrm_metal, v_uv);

        vec3 albedo = ar.rgb;
        float rough = clamp(ar.a, 0.04, 1.0);
        vec3 N = normalize(nm.rgb);
        float metal = clamp(nm.a, 0.0, 1.0);
        float z_m = dch.x;
        float coat = clamp(dch.y, 0.0, 1.0);

        vec3 wpos = u_eye + z_m * ray_step;
        vec3 V = -ray_dir;
        float ao = compute_ssao(v_uv, z_m);
        float sh = (u_has_shadow != 0) ? sample_shadow_pcf(wpos, u_radius * 0.014) : 1.0;

        float ndotv = clamp(dot(N, V), 0.001, 1.0);
        vec3 F0 = mix(vec3(0.04), albedo, metal);
        vec3 fresnel = F0 + (vec3(1.0) - F0) * pow(1.0 - ndotv, 5.0);

        float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 env_amb = mix(u_env_gnd_col, u_env_sky_col, hemi) + u_flat_amb_col;

        vec3 R = 2.0 * ndotv * N - V;
        float r_y = R.y;
        float sb_band = exp(-pow((r_y - 0.58) / (0.16 + rough * 0.40), 2.0));
        float sb_horz = exp(-pow((r_y + 0.08) / (0.12 + rough * 0.30), 2.0)) * 0.22;
        vec3 env_spec = (u_env_sky_col * (0.64 + 4.82 * sb_band) + u_env_gnd_col * (1.0 + 3.57 * sb_horz)) * (1.0 - rough * 0.55);

        col = (albedo * (1.0 - metal) * env_amb + fresnel * env_spec * (0.32 + 0.58 * metal)) * ao;

        float spec_pow = clamp(2.0 / max(rough * rough, 0.015) - 2.0, 4.0, 220.0);
        float spec_norm = (spec_pow + 8.0) / (8.0 * PI);

        for (int li = 0; li < MAX_LIGHTS; li++) {
            if (li >= u_num_lights) break;
            vec3 L, rad;
            float is_sc;
            eval_light(li, wpos, L, rad, is_sc);
            float ndotl = clamp(dot(N, L), 0.0, 1.0);
            if (ndotl <= 0.0) continue;
            vec3 Hvec = normalize(V + L);
            float ndoth = clamp(dot(N, Hvec), 0.0, 1.0);

            vec3 diff = albedo * (1.0 - metal) / PI;
            vec3 spec = fresnel * spec_norm * pow(ndoth, spec_pow) * 0.65;
            if (coat > 0.01) {
                float cc = coat * 0.14 * (pow(1.0 - ndotv, 3.0) + 0.25) * pow(ndoth, 96.0) * 14.0;
                spec += vec3(cc);
            }
            float lsh = (is_sc > 0.5) ? sh : 1.0;
            col += (diff + spec) * rad * (ndotl * lsh);
        }
    }

    col = aces_tonemap(col * u_exposure);
    col = pow(clamp(col, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
    frag_color = vec4(col, 1.0);
}
"""


# ----------------------------------------------------------------------
# GPU Particle Shaders (Instanced Analytical 3D Ray-Spheres + Glow Sparks)
# ----------------------------------------------------------------------
_PART_SHADOW_VERT = r"""
#version 330 core
layout(location = 0) in vec4 in_pos_rad;   // xyz = center, w = radius

uniform vec3 u_sm_eye;
uniform vec3 u_sm_r;
uniform vec3 u_sm_u;
uniform vec3 u_sm_f;
uniform float u_sm_inv_ext;
uniform float u_sm_zfar;

out vec2 v_uv;
out float v_lz;
out float v_rad;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
    );
    vec2 c = corners[gl_VertexID];
    float rad = max(in_pos_rad.w, 1e-4);
    vec3 wpos = in_pos_rad.xyz + (u_sm_r * c.x + u_sm_u * c.y) * rad;
    vec3 d = wpos - u_sm_eye;
    float lx = dot(d, u_sm_r) * u_sm_inv_ext;
    float ly = dot(d, u_sm_u) * u_sm_inv_ext;
    float lz = dot(d, u_sm_f);
    float ndc_z = (lz / u_sm_zfar) * 2.0 - 1.0;

    v_uv = c;
    v_lz = lz;
    v_rad = rad;
    gl_Position = vec4(lx, ly, ndc_z, 1.0);
}
"""

_PART_SHADOW_FRAG = r"""
#version 330 core
in vec2 v_uv;
in float v_lz;
in float v_rad;

uniform float u_sm_zfar;

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;
    float dz = sqrt(max(0.0, 1.0 - r2)) * v_rad;
    float lz_hit = max(0.0, v_lz - dz);
    gl_FragDepth = clamp(lz_hit / u_sm_zfar, 0.0, 1.0);
}
"""

_PART_GBUF_VERT = r"""
#version 330 core
layout(location = 0) in vec4 in_pos_rad;   // xyz = center, w = radius
layout(location = 1) in vec4 in_col_alpha; // rgb = linear albedo, a = alpha
layout(location = 2) in vec4 in_vel_rough; // xyz = velocity, w = rough

uniform vec3 u_eye;
uniform vec3 u_cam_r;
uniform vec3 u_cam_u;
uniform vec3 u_cam_f;
uniform float u_tan_x;
uniform float u_tan_y;
uniform float u_near;
uniform float u_far;
uniform vec4 u_tile_xform;

out vec3 v_center;
out float v_rad;
out vec3 v_col;
out float v_rough;
out vec3 v_ray_dir;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
    );
    vec2 c = corners[gl_VertexID];
    vec3 ctr = in_pos_rad.xyz;
    float rad = max(in_pos_rad.w, 1e-4);

    // Build billboard slightly forward of sphere center and padded for perspective silhouette
    vec3 to_c = ctr - u_eye;
    float cz_c = dot(to_c, u_cam_f);
    float d_c = max(length(to_c), rad * 1.05);
    vec3 view_dir = to_c / d_c;
    vec3 right_b = normalize(cross(view_dir, u_cam_u));
    if (length(cross(view_dir, u_cam_u)) < 1e-4) right_b = u_cam_r;
    vec3 up_b = normalize(cross(right_b, view_dir));

    // Inflate billboard so perspective rays always cover full sphere silhouette
    float pad = rad * 1.25;
    vec3 wpos = ctr - view_dir * (rad * 0.5) + (right_b * c.x + up_b * c.y) * pad;

    vec3 rel = wpos - u_eye;
    float cx = dot(rel, u_cam_r);
    float cy = dot(rel, u_cam_u);
    float cz = max(dot(rel, u_cam_f), u_near * 0.5);

    float A = (u_far + u_near) / (u_far - u_near);
    float B = (-2.0 * u_far * u_near) / (u_far - u_near);

    v_center = ctr;
    v_rad = rad;
    v_col = in_col_alpha.rgb;
    v_rough = in_vel_rough.w;
    v_ray_dir = rel;

    if (cz_c + rad <= u_near) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    } else {
        float px = (cx / u_tan_x) * u_tile_xform.x + cz * u_tile_xform.y;
        float py = (cy / u_tan_y) * u_tile_xform.z + cz * u_tile_xform.w;
        gl_Position = vec4(px, py, A * cz + B, cz);
    }
}
"""

_PART_GBUF_FRAG = r"""
#version 330 core
in vec3 v_center;
in float v_rad;
in vec3 v_col;
in float v_rough;
in vec3 v_ray_dir;

uniform vec3 u_eye;
uniform vec3 u_cam_f;
uniform float u_near;
uniform float u_far;
uniform float u_part_metal;
uniform float u_part_coat;

layout(location = 0) out vec4 out_albedo_rough;
layout(location = 1) out vec4 out_nrm_metal;
layout(location = 2) out vec4 out_depth_coat_hit;

void main() {
    vec3 rd = normalize(v_ray_dir);
    vec3 oc = u_eye - v_center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - v_rad * v_rad;
    float disc = b * b - c;
    if (disc < 0.0) discard;

    float t = -b - sqrt(disc);
    if (t <= 0.0) discard;
    vec3 hit_pos = u_eye + rd * t;
    float z_hit = dot(hit_pos - u_eye, u_cam_f);
    if (z_hit <= u_near) discard;

    vec3 N = normalize(hit_pos - v_center);
    float A = (u_far + u_near) / (u_far - u_near);
    float B = (-2.0 * u_far * u_near) / (u_far - u_near);
    float ndc_z = (A * z_hit + B) / z_hit;
    gl_FragDepth = clamp(ndc_z * 0.5 + 0.5, 0.0, 1.0);

    out_albedo_rough = vec4(v_col, v_rough);
    out_nrm_metal = vec4(N, u_part_metal);
    out_depth_coat_hit = vec4(z_hit, u_part_coat, 1.0, 1.0);
}
"""

_PART_GLOW_VERT = r"""
#version 330 core
layout(location = 0) in vec4 in_pos_rad;   // xyz = center, w = radius
layout(location = 1) in vec4 in_col_alpha; // rgb = linear color, a = alpha
layout(location = 2) in vec4 in_vel_rough; // xyz = velocity, w = rough

uniform vec3 u_eye;
uniform vec3 u_cam_r;
uniform vec3 u_cam_u;
uniform vec3 u_cam_f;
uniform float u_tan_x;
uniform float u_tan_y;
uniform float u_near;
uniform float u_far;
uniform vec4 u_tile_xform;
uniform float u_motion_stretch;

out vec2 v_uv;
out vec3 v_col;
out float v_alpha;
out float v_lin_z;
out float v_rad;

void main() {
    const vec2 corners[6] = vec2[6](
        vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
        vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
    );
    vec2 c = corners[gl_VertexID];
    vec3 ctr = in_pos_rad.xyz;
    float rad = max(in_pos_rad.w, 1e-4) * 1.65;
    vec3 vel = in_vel_rough.xyz;

    // Project velocity onto camera plane for crisp motion-stretched sparks
    float vx = dot(vel, u_cam_r);
    float vy = dot(vel, u_cam_u);
    vec2 v2 = vec2(vx, vy);
    float vlen = length(v2);

    vec3 axis_x = u_cam_r;
    vec3 axis_y = u_cam_u;
    float half_w = rad;
    float half_h = rad;

    if (vlen > 1e-4 && u_motion_stretch > 1e-5) {
        vec2 vd = v2 / vlen;
        axis_x = u_cam_r * vd.x + u_cam_u * vd.y;
        axis_y = -u_cam_r * vd.y + u_cam_u * vd.x;
        half_w = rad + min(vlen * u_motion_stretch, rad * 10.0);
    }

    vec3 wpos = ctr + axis_x * (c.x * half_w) + axis_y * (c.y * half_h);
    vec3 rel = wpos - u_eye;
    float cx = dot(rel, u_cam_r);
    float cy = dot(rel, u_cam_u);
    float cz = dot(rel, u_cam_f);

    float A = (u_far + u_near) / (u_far - u_near);
    float B = (-2.0 * u_far * u_near) / (u_far - u_near);

    v_uv = c;
    v_col = in_col_alpha.rgb;
    v_alpha = clamp(in_col_alpha.a, 0.0, 1.0);
    v_lin_z = dot(ctr - u_eye, u_cam_f);
    v_rad = rad;

    if (cz <= u_near) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    } else {
        float px = (cx / u_tan_x) * u_tile_xform.x + cz * u_tile_xform.y;
        float py = (cy / u_tan_y) * u_tile_xform.z + cz * u_tile_xform.w;
        gl_Position = vec4(px, py, A * cz + B, cz);
    }
}
"""

_PART_GLOW_FRAG = r"""
#version 330 core
in vec2 v_uv;
in vec3 v_col;
in float v_alpha;
in float v_lin_z;
in float v_rad;

uniform sampler2D u_tex_depth_coat_hit;
uniform vec2 u_res;
uniform float u_exposure;

out vec4 frag_color;

vec3 aces_tonemap(vec3 rgb) {
    vec3 x = max(rgb, vec3(0.0));
    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return clamp(mapped, vec3(0.0), vec3(1.0));
}

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;

    // Depth test against opaque G-Buffer with soft contact fade
    vec2 suv = gl_FragCoord.xy / u_res;
    vec4 g_d = texture(u_tex_depth_coat_hit, suv);
    float depth_vis = 1.0;
    if (g_d.z > 0.5) {
        float scene_z = g_d.x;
        float dz = scene_z - (v_lin_z - v_rad * 0.35);
        if (dz <= 0.0) discard;
        depth_vis = clamp(dz / max(v_rad * 0.85, 0.01), 0.0, 1.0);
    }

    float core = exp(-r2 * 9.0) * 0.70;
    float halo = exp(-r2 * 2.8) * 0.22;
    float edge_fade = smoothstep(1.0, 0.40, r2);
    float intensity = (core + halo) * edge_fade * v_alpha * depth_vis;
    if (intensity <= 0.002) discard;

    // Saturated colored halo + warm hot core without early white blowout
    vec3 lin = (v_col * (1.25 * halo + 1.85 * core) + vec3(1.0, 0.94, 0.82) * (core * core * 0.75)) * u_exposure;
    vec3 tone = pow(aces_tonemap(lin), vec3(1.0 / 2.2));
    // Additive blend: luminous sparks layer cleanly onto scene
    frag_color = vec4(tone * intensity, 0.0);
}
"""


# ----------------------------------------------------------------------
# GPU Volumetric Raymarching Shader (Pyro / OpenVDB Smoke, Clouds & Fire)
# ----------------------------------------------------------------------
_VOL_FRAG = r"""
#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler3D u_tex_vol;            // R = density, G = emission (flame/heat/temperature)
uniform sampler2D u_tex_depth_coat_hit; // G-Buffer linear depth for exact geometry occlusion

uniform vec2 u_res;
uniform vec4 u_ndc_bounds;
uniform vec3 u_eye;
uniform vec3 u_cam_r;
uniform vec3 u_cam_u;
uniform vec3 u_cam_f;
uniform float u_tan_x;
uniform float u_tan_y;
uniform float u_near;

uniform vec3 u_vol_bmin;
uniform vec3 u_vol_bmax;
uniform float u_vol_density_scale;
uniform float u_vol_emission_scale;
uniform vec3 u_vol_smoke_col;
uniform int u_vol_steps;

uniform vec3 u_vol_light_dir;  // normalized direction TOWARD key light
uniform vec3 u_vol_light_col;  // linear RGB radiance of key light
uniform vec3 u_env_sky_col;
uniform vec3 u_env_gnd_col;
uniform vec3 u_flat_amb_col;
uniform float u_exposure;

uniform int u_add_floor;
uniform float u_floor_y;
uniform float u_radius;

vec3 aces_tonemap(vec3 rgb) {
    vec3 x = max(rgb, vec3(0.0));
    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return clamp(mapped, vec3(0.0), vec3(1.0));
}

float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

vec3 blackbody_fire(float t) {
    float x = max(t, 0.0);
    vec3 c0 = vec3(0.85, 0.05, 0.005); // deep ember red
    vec3 c1 = vec3(1.00, 0.34, 0.03);  // vivid pyro orange
    vec3 c2 = vec3(1.00, 0.80, 0.22);  // bright flame yellow
    vec3 c3 = vec3(1.00, 0.97, 0.90);  // hot white core
    vec3 col;
    if (x < 0.30) {
        col = mix(vec3(0.0), c0, x / 0.30);
    } else if (x < 0.65) {
        col = mix(c0, c1, (x - 0.30) / 0.35);
    } else if (x < 1.05) {
        col = mix(c1, c2, (x - 0.65) / 0.40);
    } else {
        col = mix(c2, c3, clamp((x - 1.05) / 0.55, 0.0, 1.0));
    }
    return col * (1.2 + x * 2.8);
}

void main() {
    float ndc_x = mix(u_ndc_bounds.x, u_ndc_bounds.y, v_uv.x);
    float ndc_y = mix(u_ndc_bounds.z, u_ndc_bounds.w, v_uv.y);

    vec3 ray_step = u_cam_f + (ndc_x * u_tan_x) * u_cam_r + (ndc_y * u_tan_y) * u_cam_u;
    float ray_len = length(ray_step);
    vec3 ray_dir = ray_step / ray_len;
    float cos_cam = dot(ray_dir, u_cam_f);

    // Ray-AABB intersection with volume bounds
    vec3 inv_d = 1.0 / mix(ray_dir, vec3(1e-6), lessThan(abs(ray_dir), vec3(1e-6)));
    vec3 t0s = (u_vol_bmin - u_eye) * inv_d;
    vec3 t1s = (u_vol_bmax - u_eye) * inv_d;
    vec3 tsmall = min(t0s, t1s);
    vec3 tbig = max(t0s, t1s);

    float t_enter = max(max(tsmall.x, max(tsmall.y, tsmall.z)), u_near);
    float t_exit = min(tbig.x, min(tbig.y, tbig.z));
    if (t_exit <= t_enter) discard;

    // Occlude cleanly against opaque G-Buffer geometry and studio floor
    vec4 g_d = texture(u_tex_depth_coat_hit, v_uv);
    if (g_d.z > 0.5) {
        float t_mesh = g_d.x / max(cos_cam, 1e-4);
        t_exit = min(t_exit, t_mesh);
    } else if (u_add_floor != 0 && ray_dir.y < -1e-5) {
        float t_fl = (u_floor_y - u_eye.y) / ray_dir.y;
        if (t_fl > u_near && t_fl < u_radius * 16.0) {
            t_exit = min(t_exit, t_fl);
        }
    }
    if (t_exit <= t_enter) discard;

    vec3 vol_size = max(u_vol_bmax - u_vol_bmin, vec3(1e-4));
    vec3 inv_size = 1.0 / vol_size;
    float diag = length(vol_size);

    int steps = clamp(u_vol_steps, 32, 192);
    float march_len = t_exit - t_enter;
    float dt = march_len / float(steps);

    // Interleaved gradient noise jitter eliminates slicing/banding
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float t = t_enter + dt * jitter;

    vec3 ldir = normalize(u_vol_light_dir);
    float cos_l = dot(ray_dir, ldir);
    float phase = mix(0.25, hg_phase(cos_l, 0.42) * 3.2, 0.65);

    // Light march step size scaled to volume box
    float l_step = diag * 0.075;
    float sigma_t = u_vol_density_scale * (9.0 / max(diag, 0.25));

    float transmittance = 1.0;
    vec3 accum_lin = vec3(0.0);

    for (int i = 0; i < 192; i++) {
        if (i >= steps || transmittance < 0.012) break;
        vec3 p = u_eye + ray_dir * t;
        vec3 uvw = (p - u_vol_bmin) * inv_size;
        vec2 de = texture(u_tex_vol, uvw).rg;
        float dens = max(de.r, 0.0);
        float emit = max(de.g, 0.0);

        if (dens > 0.0015 || emit > 0.003) {
            // Self-shadowing light march (7 steps toward key light with dual-octave multiple scattering)
            float sh_od = 0.0;
            if (dens > 0.0015) {
                float lt_d = l_step * (0.35 + 0.65 * jitter);
                for (int s = 0; s < 7; s++) {
                    vec3 lp = p + ldir * lt_d;
                    vec3 luvw = (lp - u_vol_bmin) * inv_size;
                    if (any(lessThan(luvw, vec3(0.0))) || any(greaterThan(luvw, vec3(1.0)))) break;
                    float ld_val = max(texture(u_tex_vol, luvw).r, 0.0);
                    sh_od += ld_val * l_step;
                    lt_d += l_step * 1.15;
                }
            }
            float od_scaled = sh_od * sigma_t * 1.25;
            // Dual-octave Beer-Lambert with crisp sculptural contrast between sunlit crests & dark undersides
            float light_t = 0.80 * exp(-od_scaled) + 0.20 * exp(-od_scaled * 0.22);
            float powder = 1.0 - 0.65 * exp(-dens * sigma_t * dt * 2.2);

            float h_grad = clamp(uvw.y, 0.0, 1.0);
            vec3 amb_lit = mix(u_env_gnd_col, u_env_sky_col, h_grad) * 0.72 + u_flat_amb_col;
            vec3 direct_lit = u_vol_light_col * (light_t * phase * powder * 1.85);

            // Internal fire illumination scattering softly into nearby smoke
            vec3 fire_scatter = vec3(1.0, 0.36, 0.05) * (emit * u_vol_emission_scale * 1.35);

            float ext = dens * sigma_t;
            float step_alpha = 1.0 - exp(-ext * dt);

            vec3 scatter_col = u_vol_smoke_col * (amb_lit + direct_lit + fire_scatter);
            accum_lin += transmittance * step_alpha * scatter_col;

            if (emit > 0.003 && u_vol_emission_scale > 0.001) {
                vec3 em_col = blackbody_fire(emit * u_vol_emission_scale * 0.92);
                float em_weight = clamp(emit * u_vol_emission_scale * dt * (4.2 / max(diag, 0.25)), 0.0, 1.6);
                accum_lin += transmittance * em_col * em_weight;
            }

            transmittance *= (1.0 - step_alpha);
        }
        t += dt;
    }

    if (transmittance > 0.996 && dot(accum_lin, accum_lin) < 1e-6) discard;

    // Tone-map scattered+emissive volume radiance and composite via GL_ONE, GL_SRC_ALPHA
    vec3 vol_srgb = pow(aces_tonemap(accum_lin * u_exposure), vec3(1.0 / 2.2));
    frag_color = vec4(vol_srgb, clamp(transmittance, 0.0, 1.0));
}
"""


def _compile_shader(GL, src, shader_type):
    sh = GL.glCreateShader(shader_type)
    GL.glShaderSource(sh, src)
    GL.glCompileShader(sh)
    ok = GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS)
    if not ok:
        log = GL.glGetShaderInfoLog(sh)
        if isinstance(log, bytes):
            log = log.decode("utf-8", "replace")
        GL.glDeleteShader(sh)
        raise RuntimeError(f"GLSL compile error:\n{log}")
    return sh


def _link_program(GL, vert_src, frag_src):
    vs = _compile_shader(GL, vert_src, GL.GL_VERTEX_SHADER)
    fs = _compile_shader(GL, frag_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    ok = GL.glGetProgramiv(prog, GL.GL_LINK_STATUS)
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    if not ok:
        log = GL.glGetProgramInfoLog(prog)
        if isinstance(log, bytes):
            log = log.decode("utf-8", "replace")
        GL.glDeleteProgram(prog)
        raise RuntimeError(f"GLSL link error:\n{log}")
    return prog


class _GPUStudioContext:
    """Persistent offscreen OpenGL 3.3 Core context with cached shader programs & FBOs."""

    def __init__(self):
        QtGui = None
        for mod_name in ("PySide2", "PySide6", "hutil.Qt"):
            try:
                m = __import__(mod_name, fromlist=["QtGui"])
                if hasattr(m.QtGui, "QOpenGLContext") and hasattr(m.QtGui, "QOffscreenSurface"):
                    QtGui = m.QtGui
                    break
            except Exception:
                continue
        if QtGui is None:
            raise RuntimeError("No QtGui with QOpenGLContext/QOffscreenSurface found (PySide2/PySide6)")
        from OpenGL import GL

        self.QtGui = QtGui
        self.GL = GL

        self._app = QtGui.QGuiApplication.instance()
        if self._app is None:
            self._app = QtGui.QGuiApplication(sys.argv[:1])

        prev_ctx = QtGui.QOpenGLContext.currentContext()
        prev_surf = prev_ctx.surface() if prev_ctx is not None else None

        fmt = QtGui.QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
        fmt.setRenderableType(QtGui.QSurfaceFormat.OpenGL)
        fmt.setDepthBufferSize(24)

        self.ctx = QtGui.QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise RuntimeError("Failed to create OpenGL 3.3 Core QOpenGLContext")

        self.surface = QtGui.QOffscreenSurface()
        self.surface.setFormat(self.ctx.format())
        self.surface.create()
        if not self.surface.isValid():
            raise RuntimeError("Failed to create QOffscreenSurface")

        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("Failed to activate offscreen OpenGL context")

        try:
            def _s(enum_val):
                raw = GL.glGetString(enum_val)
                return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw or "")

            self.vendor = _s(GL.GL_VENDOR)
            self.renderer = _s(GL.GL_RENDERER)
            self.version = _s(GL.GL_VERSION)
            try:
                self.max_tex_size = int(GL.glGetIntegerv(GL.GL_MAX_TEXTURE_SIZE))
            except Exception:
                self.max_tex_size = 8192

            self.prog_shadow = _link_program(GL, _SHADOW_VERT, _SHADOW_FRAG)
            self.prog_gbuf = _link_program(GL, _GBUF_VERT, _GBUF_FRAG)
            self.prog_deferred = _link_program(GL, _DEFERRED_VERT, _DEFERRED_FRAG)
            self.prog_part_shadow = _link_program(GL, _PART_SHADOW_VERT, _PART_SHADOW_FRAG)
            self.prog_part_gbuf = _link_program(GL, _PART_GBUF_VERT, _PART_GBUF_FRAG)
            self.prog_part_glow = _link_program(GL, _PART_GLOW_VERT, _PART_GLOW_FRAG)
            self.prog_vol = _link_program(GL, _DEFERRED_VERT, _VOL_FRAG)

            # Empty VAO for fullscreen triangle pass
            self.fs_vao = int(GL.glGenVertexArrays(1))
            self.mesh_vao = int(GL.glGenVertexArrays(1))
            self.mesh_vbo = int(GL.glGenBuffers(1))
            self.part_vao = int(GL.glGenVertexArrays(1))
            self.part_vbo = int(GL.glGenBuffers(1))
            self._vol_tex = 0

            # Cached FBO state (reallocated lazily when dimensions change)
            self._sm_size = 0
            self._sm_fbo = 0
            self._sm_tex = 0

            self._fb_w = 0
            self._fb_h = 0
            self._gbuf_fbo = 0
            self._gbuf_tex_ar = 0
            self._gbuf_tex_nm = 0
            self._gbuf_tex_dch = 0
            self._gbuf_depth = 0

            self._out_fbo = 0
            self._out_tex = 0
        finally:
            self._restore_context(prev_ctx, prev_surf)

    def _restore_context(self, prev_ctx, prev_surf):
        try:
            if prev_ctx is not None and prev_surf is not None:
                prev_ctx.makeCurrent(prev_surf)
            else:
                self.ctx.doneCurrent()
        except Exception:
            try:
                self.ctx.doneCurrent()
            except Exception:
                pass

    def _ensure_shadow_fbo(self, sm_size):
        GL = self.GL
        if self._sm_size == sm_size and self._sm_fbo:
            return
        if self._sm_fbo:
            GL.glDeleteFramebuffers(1, [self._sm_fbo])
            GL.glDeleteTextures(1, [self._sm_tex])

        self._sm_tex = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._sm_tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT32F,
            sm_size, sm_size, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None,
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

        self._sm_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._sm_fbo)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._sm_tex, 0
        )
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"Shadow FBO incomplete: 0x{int(status):x}")
        self._sm_size = sm_size

    def _ensure_render_fbos(self, W, H):
        GL = self.GL
        if self._fb_w == W and self._fb_h == H and self._gbuf_fbo:
            return
        if self._gbuf_fbo:
            GL.glDeleteFramebuffers(2, [self._gbuf_fbo, self._out_fbo])
            GL.glDeleteTextures(5, [
                self._gbuf_tex_ar, self._gbuf_tex_nm, self._gbuf_tex_dch, self._gbuf_depth, self._out_tex
            ])

        def _make_tex(internal_fmt, fmt, typ):
            t = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, t)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal_fmt, W, H, 0, fmt, typ, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            return t

        self._gbuf_tex_ar = _make_tex(GL.GL_RGBA16F, GL.GL_RGBA, GL.GL_FLOAT)
        self._gbuf_tex_nm = _make_tex(GL.GL_RGBA16F, GL.GL_RGBA, GL.GL_FLOAT)
        self._gbuf_tex_dch = _make_tex(GL.GL_RGBA32F, GL.GL_RGBA, GL.GL_FLOAT)
        self._gbuf_depth = _make_tex(GL.GL_DEPTH_COMPONENT32F, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)

        self._gbuf_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._gbuf_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._gbuf_tex_ar, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self._gbuf_tex_nm, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT2, GL.GL_TEXTURE_2D, self._gbuf_tex_dch, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._gbuf_depth, 0)
        GL.glDrawBuffers(3, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1, GL.GL_COLOR_ATTACHMENT2])
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"G-Buffer FBO incomplete: 0x{int(status):x}")

        self._out_tex = _make_tex(GL.GL_RGBA8, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        self._out_fbo = int(GL.glGenFramebuffers(1))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._out_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._out_tex, 0)
        GL.glDrawBuffers(1, [GL.GL_COLOR_ATTACHMENT0])
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"Output FBO incomplete: 0x{int(status):x}")

        self._fb_w = W
        self._fb_h = H

    def render_mesh(
        self,
        P, tris, Cd, rough_t, metal_t, coat_t, fn,
        W, H, ssaa,
        eye, cam_r, cam_u, cam_f, tan_half_x, tan_half_y, near, dist,
        center, radius,
        lights_list, shadow_dir, has_shadow, env_sky_col, env_gnd_col, flat_amb_col,
        double_sided, add_floor, floor_y, bg_top, bg_bot, floor_color, floor_grid,
        exposure,
        sm_size=1536,
        ndc_bounds=(-1.0, 1.0, -1.0, 1.0),
        particles=None,
        particle_style="sphere",
        particle_motion_stretch=0.04,
        volume=None,
        volume_density=1.0,
        volume_emission=1.2,
        volume_smoke_color=(0.80, 0.83, 0.88),
        volume_steps=96,
    ):
        GL = self.GL
        prev_ctx = self.QtGui.QOpenGLContext.currentContext()
        prev_surf = prev_ctx.surface() if prev_ctx is not None else None
        if not self.ctx.makeCurrent(self.surface):
            raise RuntimeError("Could not make GPU OpenGL context current")

        try:
            self._ensure_shadow_fbo(sm_size)
            self._ensure_render_fbos(W, H)

            # Build flat-shaded interleaved VBO: (N_tris * 3, 12) float32
            # [pos.xyz, nrm.xyz, albedo.rgb, rough, metal, coat]
            n_tris = int(tris.shape[0]) if tris is not None else 0
            n_verts = n_tris * 3
            if n_tris > 0:
                vdata = np.empty((n_tris, 3, 12), dtype=np.float32)
                vdata[:, :, 0:3] = P[tris]
                vdata[:, :, 3:6] = fn[:, None, :]
                vdata[:, :, 6:9] = Cd[:, None, :]
                vdata[:, :, 9] = rough_t[:, None]
                vdata[:, :, 10] = metal_t[:, None]
                vdata[:, :, 11] = coat_t[:, None]
                vdata_flat = np.ascontiguousarray(vdata.reshape(n_verts, 12), dtype=np.float32)

                GL.glBindVertexArray(self.mesh_vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.mesh_vbo)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, vdata_flat.nbytes, vdata_flat, GL.GL_STREAM_DRAW)

                stride = 12 * 4
                for loc, offset_floats in ((0, 0), (1, 3), (2, 6), (3, 9)):
                    GL.glEnableVertexAttribArray(loc)
                    GL.glVertexAttribPointer(loc, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(offset_floats * 4))

            # Upload instanced particle buffer if present
            p_style = (particle_style or "sphere").strip().lower()
            n_parts = 0
            part_metal = 0.05
            part_coat = 0.35
            if particles is not None and p_style != "off":
                p_pos = particles.get("pos")
                if p_pos is not None and len(p_pos) > 0:
                    n_parts = int(p_pos.shape[0])
                    pdata = np.empty((n_parts, 12), dtype=np.float32)
                    pdata[:, 0:3] = p_pos
                    pdata[:, 3] = particles["rad"]
                    pdata[:, 4:7] = particles["cd"]
                    pdata[:, 7] = particles["alpha"]
                    pdata[:, 8:11] = particles["vel"]
                    pdata[:, 11] = particles["rough"]
                    part_metal = float(particles.get("metal", 0.05))
                    part_coat = float(particles.get("coat", 0.35))
                    pdata_flat = np.ascontiguousarray(pdata, dtype=np.float32)

                    GL.glBindVertexArray(self.part_vao)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.part_vbo)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, pdata_flat.nbytes, pdata_flat, GL.GL_STREAM_DRAW)
                    pstride = 12 * 4
                    for loc, offset_floats in ((0, 0), (1, 4), (2, 8)):
                        GL.glEnableVertexAttribArray(loc)
                        GL.glVertexAttribPointer(loc, 4, GL.GL_FLOAT, GL.GL_FALSE, pstride, ctypes.c_void_p(offset_floats * 4))
                        GL.glVertexAttribDivisor(loc, 1)

            # Shadow map orthographic camera basis (driven by primary shadow-casting light)
            ld = shadow_dir / max(float(np.linalg.norm(shadow_dir)), 1e-8)
            sm_eye = (center + ld * (radius * 4.0)).astype(np.float32)
            sm_f = center - sm_eye
            sm_f = (sm_f / max(float(np.linalg.norm(sm_f)), 1e-8)).astype(np.float32)
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            sm_r = np.cross(sm_f, up_ref)
            rn = float(np.linalg.norm(sm_r))
            sm_r = (np.array([1.0, 0.0, 0.0], dtype=np.float32) if rn < 1e-6 else (sm_r / rn).astype(np.float32))
            sm_u = np.cross(sm_r, sm_f).astype(np.float32)
            sm_inv_ext = float(1.0 / max(radius * 1.45, 1e-4))
            sm_zfar = float(max(radius * 9.0, 1.0))

            # ----------------------------------------------------------
            # PASS 1: Primary Shadow-Casting Light Shadow Map (Depth Only)
            # ----------------------------------------------------------
            if has_shadow:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._sm_fbo)
                GL.glViewport(0, 0, sm_size, sm_size)
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthFunc(GL.GL_LESS)
                GL.glDisable(GL.GL_CULL_FACE)
                GL.glDisable(GL.GL_BLEND)
                GL.glClearDepth(1.0)
                GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

                if n_tris > 0:
                    GL.glBindVertexArray(self.mesh_vao)
                    GL.glUseProgram(self.prog_shadow)
                    GL.glUniform3f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_eye"), float(sm_eye[0]), float(sm_eye[1]), float(sm_eye[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_r"), float(sm_r[0]), float(sm_r[1]), float(sm_r[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_u"), float(sm_u[0]), float(sm_u[1]), float(sm_u[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_f"), float(sm_f[0]), float(sm_f[1]), float(sm_f[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_inv_ext"), sm_inv_ext)
                    GL.glUniform1f(GL.glGetUniformLocation(self.prog_shadow, "u_sm_zfar"), sm_zfar)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, n_verts)

                if n_parts > 0 and p_style == "sphere":
                    GL.glBindVertexArray(self.part_vao)
                    ps = self.prog_part_shadow
                    GL.glUseProgram(ps)
                    GL.glUniform3f(GL.glGetUniformLocation(ps, "u_sm_eye"), float(sm_eye[0]), float(sm_eye[1]), float(sm_eye[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(ps, "u_sm_r"), float(sm_r[0]), float(sm_r[1]), float(sm_r[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(ps, "u_sm_u"), float(sm_u[0]), float(sm_u[1]), float(sm_u[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(ps, "u_sm_f"), float(sm_f[0]), float(sm_f[1]), float(sm_f[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(ps, "u_sm_inv_ext"), sm_inv_ext)
                    GL.glUniform1f(GL.glGetUniformLocation(ps, "u_sm_zfar"), sm_zfar)
                    GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, 6, n_parts)

            # ----------------------------------------------------------
            # PASS 2: Perspective Camera G-Buffer (MRT)
            # ----------------------------------------------------------
            far_clip = float(max(dist * 10.0, radius * 32.0, near + 10.0))

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._gbuf_fbo)
            GL.glViewport(0, 0, W, H)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LESS)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glDisable(GL.GL_BLEND)
            GL.glClearColor(0.0, 0.0, 0.0, 0.0)
            GL.glClearDepth(1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

            u_min, u_max, v_min, v_max = (float(ndc_bounds[0]), float(ndc_bounds[1]), float(ndc_bounds[2]), float(ndc_bounds[3]))
            u_span = max(u_max - u_min, 1e-6)
            v_span = max(v_max - v_min, 1e-6)
            u_scale = 2.0 / u_span
            u_bias = -(u_max + u_min) / u_span
            v_scale = 2.0 / v_span
            v_bias = -(v_max + v_min) / v_span

            if n_tris > 0:
                GL.glBindVertexArray(self.mesh_vao)
                GL.glUseProgram(self.prog_gbuf)
                GL.glUniform3f(GL.glGetUniformLocation(self.prog_gbuf, "u_eye"), float(eye[0]), float(eye[1]), float(eye[2]))
                GL.glUniform3f(GL.glGetUniformLocation(self.prog_gbuf, "u_cam_r"), float(cam_r[0]), float(cam_r[1]), float(cam_r[2]))
                GL.glUniform3f(GL.glGetUniformLocation(self.prog_gbuf, "u_cam_u"), float(cam_u[0]), float(cam_u[1]), float(cam_u[2]))
                GL.glUniform3f(GL.glGetUniformLocation(self.prog_gbuf, "u_cam_f"), float(cam_f[0]), float(cam_f[1]), float(cam_f[2]))
                GL.glUniform1f(GL.glGetUniformLocation(self.prog_gbuf, "u_tan_x"), float(tan_half_x))
                GL.glUniform1f(GL.glGetUniformLocation(self.prog_gbuf, "u_tan_y"), float(tan_half_y))
                GL.glUniform1f(GL.glGetUniformLocation(self.prog_gbuf, "u_near"), float(near))
                GL.glUniform1f(GL.glGetUniformLocation(self.prog_gbuf, "u_far"), far_clip)
                GL.glUniform4f(GL.glGetUniformLocation(self.prog_gbuf, "u_tile_xform"), u_scale, u_bias, v_scale, v_bias)
                GL.glUniform1i(GL.glGetUniformLocation(self.prog_gbuf, "u_double_sided"), 1 if double_sided else 0)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, n_verts)

            if n_parts > 0 and p_style == "sphere":
                GL.glBindVertexArray(self.part_vao)
                pg = self.prog_part_gbuf
                GL.glUseProgram(pg)
                GL.glUniform3f(GL.glGetUniformLocation(pg, "u_eye"), float(eye[0]), float(eye[1]), float(eye[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pg, "u_cam_r"), float(cam_r[0]), float(cam_r[1]), float(cam_r[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pg, "u_cam_u"), float(cam_u[0]), float(cam_u[1]), float(cam_u[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pg, "u_cam_f"), float(cam_f[0]), float(cam_f[1]), float(cam_f[2]))
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_tan_x"), float(tan_half_x))
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_tan_y"), float(tan_half_y))
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_near"), float(near))
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_far"), far_clip)
                GL.glUniform4f(GL.glGetUniformLocation(pg, "u_tile_xform"), u_scale, u_bias, v_scale, v_bias)
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_part_metal"), part_metal)
                GL.glUniform1f(GL.glGetUniformLocation(pg, "u_part_coat"), part_coat)
                GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, 6, n_parts)

            # ----------------------------------------------------------
            # PASS 3: Fullscreen Deferred PBR + Floor + PCF + SSAO + ACES
            # ----------------------------------------------------------
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._out_fbo)
            GL.glViewport(0, 0, W, H)
            GL.glDisable(GL.GL_DEPTH_TEST)

            p = self.prog_deferred
            GL.glUseProgram(p)

            for unit, tex, uname in (
                (0, self._gbuf_tex_ar, "u_tex_albedo_rough"),
                (1, self._gbuf_tex_nm, "u_tex_nrm_metal"),
                (2, self._gbuf_tex_dch, "u_tex_depth_coat_hit"),
                (3, self._sm_tex, "u_tex_shadow"),
            ):
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                GL.glUniform1i(GL.glGetUniformLocation(p, uname), unit)

            GL.glUniform2f(GL.glGetUniformLocation(p, "u_res"), float(W), float(H))
            GL.glUniform4f(GL.glGetUniformLocation(p, "u_ndc_bounds"), u_min, u_max, v_min, v_max)
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_eye"), float(eye[0]), float(eye[1]), float(eye[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_cam_r"), float(cam_r[0]), float(cam_r[1]), float(cam_r[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_cam_u"), float(cam_u[0]), float(cam_u[1]), float(cam_u[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_cam_f"), float(cam_f[0]), float(cam_f[1]), float(cam_f[2]))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_tan_x"), float(tan_half_x))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_tan_y"), float(tan_half_y))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_near"), float(near))

            GL.glUniform3f(GL.glGetUniformLocation(p, "u_center"), float(center[0]), float(center[1]), float(center[2]))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_radius"), float(radius))
            GL.glUniform1i(GL.glGetUniformLocation(p, "u_add_floor"), 1 if add_floor else 0)
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_floor_y"), float(floor_y))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_bg_top"), float(bg_top[0]), float(bg_top[1]), float(bg_top[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_bg_bot"), float(bg_bot[0]), float(bg_bot[1]), float(bg_bot[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_floor_color"), float(floor_color[0]), float(floor_color[1]), float(floor_color[2]))
            GL.glUniform1i(GL.glGetUniformLocation(p, "u_floor_grid"), 1 if floor_grid else 0)

            # Upload packed multi-light uniform arrays (up to 16 lights)
            n_lights = min(len(lights_list), 16)
            pk_arr = np.zeros((16, 4), dtype=np.float32)
            da_arr = np.zeros((16, 4), dtype=np.float32)
            cr_arr = np.zeros((16, 4), dtype=np.float32)
            cn_arr = np.zeros((16, 4), dtype=np.float32)
            for idx in range(n_lights):
                lt = lights_list[idx]
                pk_arr[idx, 0:3] = lt["pos"]
                pk_arr[idx, 3] = float(lt["kind"])
                da_arr[idx, 0:3] = lt["dir"]
                da_arr[idx, 3] = float(lt["atten_type"])
                cr_arr[idx, 0:3] = lt["color"]
                cr_arr[idx, 3] = float(lt["atten_radius"])
                cn_arr[idx, 0] = float(lt["cos_inner"])
                cn_arr[idx, 1] = float(lt["cos_outer"])
                cn_arr[idx, 2] = 1.0 if lt.get("is_shadow_caster") else 0.0

            GL.glUniform1i(GL.glGetUniformLocation(p, "u_num_lights"), n_lights)
            GL.glUniform4fv(GL.glGetUniformLocation(p, "u_light_pos_kind"), 16, pk_arr)
            GL.glUniform4fv(GL.glGetUniformLocation(p, "u_light_dir_atten"), 16, da_arr)
            GL.glUniform4fv(GL.glGetUniformLocation(p, "u_light_col_rad"), 16, cr_arr)
            GL.glUniform4fv(GL.glGetUniformLocation(p, "u_light_cone"), 16, cn_arr)

            GL.glUniform3f(GL.glGetUniformLocation(p, "u_env_sky_col"), float(env_sky_col[0]), float(env_sky_col[1]), float(env_sky_col[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_env_gnd_col"), float(env_gnd_col[0]), float(env_gnd_col[1]), float(env_gnd_col[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_flat_amb_col"), float(flat_amb_col[0]), float(flat_amb_col[1]), float(flat_amb_col[2]))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_exposure"), float(exposure))
            GL.glUniform1i(GL.glGetUniformLocation(p, "u_has_shadow"), 1 if has_shadow else 0)

            GL.glUniform3f(GL.glGetUniformLocation(p, "u_sm_eye"), float(sm_eye[0]), float(sm_eye[1]), float(sm_eye[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_sm_r"), float(sm_r[0]), float(sm_r[1]), float(sm_r[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_sm_u"), float(sm_u[0]), float(sm_u[1]), float(sm_u[2]))
            GL.glUniform3f(GL.glGetUniformLocation(p, "u_sm_f"), float(sm_f[0]), float(sm_f[1]), float(sm_f[2]))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_sm_inv_ext"), sm_inv_ext)
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_sm_zfar"), sm_zfar)
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_sm_size"), float(sm_size))

            ssao_rad = float(max(4, int(5 * ssaa)))
            ssao_rng = float(max(dist * 0.045, 0.015))
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_ssao_radius_px"), ssao_rad)
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_ssao_range"), ssao_rng)
            GL.glUniform1f(GL.glGetUniformLocation(p, "u_ssao_strength"), 0.48)

            GL.glBindVertexArray(self.fs_vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

            # ----------------------------------------------------------
            # PASS 4: Optional Glowing / Velocity-Stretched Spark Sprites
            # ----------------------------------------------------------
            if n_parts > 0 and p_style in ("glow", "sparks"):
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glBindVertexArray(self.part_vao)
                pl = self.prog_part_glow
                GL.glUseProgram(pl)
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_tex_dch)
                GL.glUniform1i(GL.glGetUniformLocation(pl, "u_tex_depth_coat_hit"), 0)
                GL.glUniform2f(GL.glGetUniformLocation(pl, "u_res"), float(W), float(H))
                GL.glUniform3f(GL.glGetUniformLocation(pl, "u_eye"), float(eye[0]), float(eye[1]), float(eye[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pl, "u_cam_r"), float(cam_r[0]), float(cam_r[1]), float(cam_r[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pl, "u_cam_u"), float(cam_u[0]), float(cam_u[1]), float(cam_u[2]))
                GL.glUniform3f(GL.glGetUniformLocation(pl, "u_cam_f"), float(cam_f[0]), float(cam_f[1]), float(cam_f[2]))
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_tan_x"), float(tan_half_x))
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_tan_y"), float(tan_half_y))
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_near"), float(near))
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_far"), far_clip)
                GL.glUniform4f(GL.glGetUniformLocation(pl, "u_tile_xform"), u_scale, u_bias, v_scale, v_bias)
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_motion_stretch"), float(particle_motion_stretch))
                GL.glUniform1f(GL.glGetUniformLocation(pl, "u_exposure"), float(exposure))
                GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, 6, n_parts)
                GL.glDisable(GL.GL_BLEND)

            # ----------------------------------------------------------
            # PASS 5: Volumetric Raymarching (Pyro / OpenVDB Smoke & Fire)
            # ----------------------------------------------------------
            if volume is not None and volume.get("data_rg") is not None:
                vdata_rg = volume["data_rg"]  # (rz, ry, rx, 2) float32
                rz, ry, rx = int(vdata_rg.shape[0]), int(vdata_rg.shape[1]), int(vdata_rg.shape[2])
                if rx > 0 and ry > 0 and rz > 0:
                    if not self._vol_tex:
                        self._vol_tex = int(GL.glGenTextures(1))
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_3D, self._vol_tex)
                    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                    GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
                    GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
                    GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
                    GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
                    GL.glTexParameteri(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_BORDER)
                    GL.glTexParameterfv(GL.GL_TEXTURE_3D, GL.GL_TEXTURE_BORDER_COLOR, (0.0, 0.0, 0.0, 0.0))
                    GL.glTexImage3D(
                        GL.GL_TEXTURE_3D, 0, GL.GL_RG16F,
                        rx, ry, rz, 0, GL.GL_RG, GL.GL_FLOAT,
                        np.ascontiguousarray(vdata_rg, dtype=np.float32),
                    )

                    # Key light direction & color for volumetric self-shadowing
                    vol_ldir = shadow_dir
                    vol_lcol = np.array([2.2, 2.1, 2.0], dtype=np.float32)
                    if lights_list:
                        main_lt = lights_list[0]
                        for lt in lights_list:
                            if lt.get("is_shadow_caster"):
                                main_lt = lt
                                break
                        vol_lcol = main_lt["color"]
                        if main_lt["kind"] == 0:
                            vol_ldir = main_lt["dir"]
                        else:
                            v_to = main_lt["pos"] - center
                            vn = float(np.linalg.norm(v_to))
                            if vn > 1e-4:
                                vol_ldir = (v_to / vn).astype(np.float32)

                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._out_fbo)
                    GL.glViewport(0, 0, W, H)
                    GL.glDisable(GL.GL_DEPTH_TEST)
                    GL.glEnable(GL.GL_BLEND)
                    # Premultiplied transmittance composite: out = vol_rgb + dst * transmittance
                    GL.glBlendFunc(GL.GL_ONE, GL.GL_SRC_ALPHA)

                    pv = self.prog_vol
                    GL.glUseProgram(pv)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_3D, self._vol_tex)
                    GL.glUniform1i(GL.glGetUniformLocation(pv, "u_tex_vol"), 0)
                    GL.glActiveTexture(GL.GL_TEXTURE1)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, self._gbuf_tex_dch)
                    GL.glUniform1i(GL.glGetUniformLocation(pv, "u_tex_depth_coat_hit"), 1)

                    vbmin = volume["bmin"]
                    vbmax = volume["bmax"]
                    GL.glUniform2f(GL.glGetUniformLocation(pv, "u_res"), float(W), float(H))
                    GL.glUniform4f(GL.glGetUniformLocation(pv, "u_ndc_bounds"), u_min, u_max, v_min, v_max)
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_eye"), float(eye[0]), float(eye[1]), float(eye[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_cam_r"), float(cam_r[0]), float(cam_r[1]), float(cam_r[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_cam_u"), float(cam_u[0]), float(cam_u[1]), float(cam_u[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_cam_f"), float(cam_f[0]), float(cam_f[1]), float(cam_f[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_tan_x"), float(tan_half_x))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_tan_y"), float(tan_half_y))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_near"), float(near))

                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_vol_bmin"), float(vbmin[0]), float(vbmin[1]), float(vbmin[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_vol_bmax"), float(vbmax[0]), float(vbmax[1]), float(vbmax[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_vol_density_scale"), float(volume_density))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_vol_emission_scale"), float(volume_emission))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_vol_smoke_col"), float(volume_smoke_color[0]), float(volume_smoke_color[1]), float(volume_smoke_color[2]))
                    GL.glUniform1i(GL.glGetUniformLocation(pv, "u_vol_steps"), int(volume_steps))

                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_vol_light_dir"), float(vol_ldir[0]), float(vol_ldir[1]), float(vol_ldir[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_vol_light_col"), float(vol_lcol[0]), float(vol_lcol[1]), float(vol_lcol[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_env_sky_col"), float(env_sky_col[0]), float(env_sky_col[1]), float(env_sky_col[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_env_gnd_col"), float(env_gnd_col[0]), float(env_gnd_col[1]), float(env_gnd_col[2]))
                    GL.glUniform3f(GL.glGetUniformLocation(pv, "u_flat_amb_col"), float(flat_amb_col[0]), float(flat_amb_col[1]), float(flat_amb_col[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_exposure"), float(exposure))
                    GL.glUniform1i(GL.glGetUniformLocation(pv, "u_add_floor"), 1 if add_floor else 0)
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_floor_y"), float(floor_y))
                    GL.glUniform1f(GL.glGetUniformLocation(pv, "u_radius"), float(radius))

                    GL.glBindVertexArray(self.fs_vao)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
                    GL.glDisable(GL.GL_BLEND)

            # Readback RGB8 buffer
            GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
            raw = GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
            u8 = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)
            # Flip OpenGL bottom-up origin to standard top-down image
            return np.ascontiguousarray(u8[::-1, :, :])
        finally:
            self._restore_context(prev_ctx, prev_surf)


_GPU_CTX = None
_GPU_INIT_ERROR = None


def get_gpu_context():
    global _GPU_CTX, _GPU_INIT_ERROR
    if _GPU_CTX is not None:
        return _GPU_CTX
    if _GPU_INIT_ERROR is not None:
        return None
    try:
        _GPU_CTX = _GPUStudioContext()
        return _GPU_CTX
    except Exception as exc:
        _GPU_INIT_ERROR = str(exc)
        return None


def get_gpu_info():
    ctx = get_gpu_context()
    if ctx is not None:
        return {
            "available": True,
            "vendor": ctx.vendor,
            "renderer": ctx.renderer,
            "version": ctx.version,
            "max_tex_size": int(getattr(ctx, "max_tex_size", 8192) or 8192),
            "error": None,
        }
    return {
        "available": False,
        "vendor": "",
        "renderer": "",
        "version": "",
        "max_tex_size": 0,
        "error": _GPU_INIT_ERROR or "Unavailable",
    }
