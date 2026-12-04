"""
OpenGL渲染器模块
OpenGL Renderer Module
"""

import time
import math
import numpy as np
from typing import List

from OpenGL.GL import glGetString
import moderngl
from PIL import Image

from ..utils.config import CONFIG
from ..utils.helpers import (
    ThrottleLog, create_perspective_matrix, 
    create_lookat_matrix, calculate_camera_position
)

class OpenGLRenderer:
    """ModernGL OpenGL渲染器"""

    def __init__(self, mesh_system):
        self.mesh_system = mesh_system
        self.ctx = None
        self.prog = None
        self.vao = None
        self.fbo = None

        # 节流日志
        self._tlog = ThrottleLog(0.5)

        # 深度图保存相关变量
        self.last_depth_save_time = 0
        self.depth_save_interval = CONFIG.DEPTH_SAVE_INTERVAL
        self.depth_frame_counter = 0
        self.depth_save_enabled = CONFIG.ENABLE_DEPTH_TEXTURE_SAVE
        self.depth_save_path = CONFIG.DEPTH_SAVE_PATH
        self.depth_save_format = CONFIG.DEPTH_SAVE_FORMAT
        self.depth_normalize_range = CONFIG.DEPTH_NORMALIZE_RANGE
        
        # 创建保存目录
        import os
        if self.depth_save_enabled:
            os.makedirs(self.depth_save_path, exist_ok=True)

        # 顶点和索引计数
        self.vertex_count = 0
        self.index_count = 0

        # Camera parameters
        self.camera_distance = CONFIG.CAMERA_DISTANCE
        self.camera_angle_x = CONFIG.CAMERA_ANGLE_X
        self.camera_angle_y = CONFIG.CAMERA_ANGLE_Y
        self.camera_target = CONFIG.CAMERA_TARGET.copy()

        # Mesh data - 预分配缓冲区
        self.vertices = []
        self.triangles = []
        self.vertex_buffer = None
        self.index_buffer = None

        # 预分配的GPU缓冲区
        self.max_vertices = CONFIG.VERTEX_BUFFER_SIZE
        self.max_indices = CONFIG.INDEX_BUFFER_SIZE

        # 临时缓冲区用于数据准备
        self._temp_vertex_data = None
        self._temp_index_data = None
        self._temp_verts = None
        self._temp_normals = None
        self._temp_counts = None
        self._vertex_data = None

        # SSFR parameters
        self.use_ssfr = CONFIG.USE_SSFR
        self.ssfr_scale = CONFIG.SSFR_SCALE
        self.ssfr_filter_iterations = CONFIG.SSFR_FILTER_ITERATIONS
        self.ssfr_filter_intervals = CONFIG.SSFR_FILTER_INTERVALS
        self.ssfr_blur_sigma = CONFIG.SSFR_BLUR_SIGMA
        self.ssfr_depth_sigma = CONFIG.SSFR_DEPTH_SIGMA
        self.ssfr_blur_radius = CONFIG.SSFR_BLUR_RADIUS
        self.ssfr_particle_radius_world = CONFIG.SSFR_PARTICLE_RADIUS_WORLD
        # pH 粒子色混入水体色的强度（调试面板实时可调）
        self.particle_tint = 0.35

        # runtime size cache
        self._ssfr_w = 0
        self._ssfr_h = 0

        # particle GPU resources
        self.particle_vbo = None
        self.particle_color_vbo = None  # 新增：粒子颜色VBO
        self.particle_vao_depth = None
        self.particle_vao_thick = None
        self.particle_vao_colored = None  # 新增：带颜色的粒子VAO
        self.particle_depth_prog = None
        self.particle_thick_prog = None
        self.particle_color_prog = None  # 新增：带颜色的粒子着色器程序
        self.particle_count = 0
        self.colored_particle_count = 0  # 颜色 VBO 里已写入多少个粒子的颜色

        # 静止固体 / 气泡独立于 SSFR 粒子缓冲，避免改变水面半径与厚度。
        self.phase_prog = None
        self.phase_vbo = None
        self.phase_vao = None
        self.phase_count = 0
        self.gas_count = 0
        self.solid_positions = np.zeros((0, 3), dtype=np.float32)
        self.solid_radii = np.zeros(0, dtype=np.float32)
        self.solid_flame_rgb = np.zeros((0, 3), dtype=np.float32)
        self.solid_burning = np.zeros(0, dtype=bool)
        self.gas_positions = np.zeros((0, 3), dtype=np.float32)
        self.gas_radii = np.zeros(0, dtype=np.float32)

        # ssfr passes
        self.bilateral_prog = None
        self.quad_vao_bilateral = None
        self.quad_vao_comp = None
        self.quad_vbo = None
        self.composite_prog = None

        # ssfr textures/fbos
        self.depth_tex0 = None
        self.depth_tex1 = None
        self.thick_tex = None
        self.depth_fbo0 = None
        self.depth_fbo1 = None
        self.thick_fbo = None
        
        # 新增：彩色粒子专用FBO和纹理
        self.color_particle_fbo = None
        self.color_particle_color_tex = None  # 存储粒子颜色
        self.color_particle_depth_tex = None  # 存储粒子深度

        # Shadow mapping
        self.shadow_scale = 1.0
        self.shadow_w = 0
        self.shadow_h = 0
        self.shadow_tex = None
        self.shadow_fbo = None
        self.shadow_prog = None
        self.shadow_vao = None

        # light config
        self.light_pos = CONFIG.LIGHT_POSITION.copy()
        self.light_target = CONFIG.LIGHT_TARGET.copy()

        # 深度缓冲暴露相关
        self.expose_depth_buffer = False  # 是否暴露深度缓冲用于反投影
        self.depth_exposure_callback = None  # 深度数据回调函数
        self.last_depth_data = None  # 缓存的深度数据
        self.depth_exposure_format = 'numpy'  # 暴露格式: 'numpy', 'texture', 'both'
        # 每帧整张深度纹理回读会强制 GPU 管线同步（实测单次 4 ms，一帧 3 次）。
        # 改成"谁需要谁请求"：只有鼠标取世界坐标时才回读一次。
        self._depth_exposure_requested = False

    def initialize(self, ctx):
        """Initialize OpenGL context and shaders"""
        self.ctx = ctx

        # Shader code
        vertex_shader = '''
            #version 330
            uniform mat4 projection;
            uniform mat4 view;
            uniform mat4 model;

            layout(location = 0) in vec3 in_position;
            layout(location = 1) in vec3 in_normal;

            out vec3 v_normal_ws;
            out vec3 v_pos_ws;

            void main() {
                vec4 world_pos = model * vec4(in_position, 1.0);
                v_pos_ws = world_pos.xyz;
                mat3 nmat = mat3(transpose(inverse(model)));
                v_normal_ws = normalize(nmat * in_normal);
                gl_Position = projection * view * world_pos;
            }
        '''

        fragment_shader = '''
            #version 330
            uniform vec3 light_pos;
            uniform vec3 camera_pos;
            uniform vec3 water_color;
            uniform float alpha_base;
            uniform float fresnel_power;
            uniform float spec_power;
            uniform float absorption;

            in vec3 v_normal_ws;
            in vec3 v_pos_ws;

            out vec4 frag_color;

            void main() {
                vec3 N = normalize(v_normal_ws);
                vec3 V = normalize(camera_pos - v_pos_ws);
                vec3 L = normalize(light_pos - v_pos_ws);

                vec3 H = normalize(L + V);

                float NdotL = max(dot(N, L), 0.0);
                float NdotV = max(dot(N, V), 0.0);
                float spec = pow(max(dot(N, H), 0.0), spec_power);

                float F0 = 0.02;
                float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, fresnel_power);

                float thickness = 1.0 / max(NdotV, 0.15);
                float atten = exp(-absorption * (thickness - 1.0));

                vec3 diffuse = water_color * NdotL * atten;
                vec3 specular = vec3(1.0) * spec;

                vec3 color = mix(diffuse, diffuse + specular, fresnel);

                float alpha = clamp(alpha_base + fresnel * 0.6, 0.02, 0.95);

                frag_color = vec4(color, alpha);
            }
        '''

        try:
            self.prog = self.ctx.program(
                vertex_shader=vertex_shader,
                fragment_shader=fragment_shader
            )
            print("✓ OpenGL shaders compiled successfully")
        except Exception as e:
            print(f"✗ Shader compilation failed: {e}")
            return False

        self._init_ssfr_resources()
        return True

    def _init_color_particle_resources(self):
        """初始化彩色粒子渲染资源"""
        # 这个方法将在 _ensure_ssfr_targets 中被调用
        pass
    
    def _init_ssfr_resources(self):
        """初始化SSFR资源"""
        # Quad vertex shader
        quad_vs = r'''
            #version 330
            in vec2 in_pos;
            out vec2 v_uv;
            void main() {
                v_uv = in_pos * 0.5 + 0.5;
                gl_Position = vec4(in_pos, 0.0, 1.0);
            }
        '''

        # Particle vertex shader
        particle_vs = r'''
        #version 330
        uniform mat4 projection;
        uniform mat4 view;
        uniform float u_particle_radius_world;
        uniform float u_viewport_h;
        uniform float u_point_scale;
        layout(location=0) in vec3 in_pos;
        out vec3 v_center_vs;
        void main() {
            vec4 view_pos = view * vec4(in_pos, 1.0);
            v_center_vs = view_pos.xyz;
            gl_Position = projection * view_pos;
            float z = max(-view_pos.z, 1e-4);
            float proj_y = projection[1][1];
            float r_px = (proj_y * u_particle_radius_world / z) * (u_viewport_h * 1.2);
            gl_PointSize = clamp(1.5 * r_px * u_point_scale, 1.0, 512.0);
        }
        '''

        # Depth fragment shader
        particle_depth_fs = r'''
        #version 330
        uniform mat4 projection;
        uniform float u_particle_radius_world;
        in vec3 v_center_vs;
        out float out_depth;
        void main() {
            vec2 p = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(p, p);
            if (r2 > 1.0) discard;
            float zcap = sqrt(1.0 - r2);
            float surf_z = v_center_vs.z + u_particle_radius_world * zcap;
            out_depth = max(-surf_z, 0.0);
            vec4 clip = projection * vec4(v_center_vs.xy, surf_z, 1.0);
            gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
        }
        '''

        # Thickness fragment shader
        particle_thick_fs = r'''
        #version 330
        uniform float u_particle_radius_world;
        out float out_thick;
        void main() {
            vec2 p = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(p, p);
            if (r2 > 1.0) discard;
            out_thick = 2.0 * u_particle_radius_world * sqrt(1.0 - r2);
        }
        '''

        # Colored particle vertex shader (新增)
        particle_color_vs = r'''
        #version 330
        uniform mat4 projection;
        uniform mat4 view;
        uniform float u_particle_radius_world;
        uniform float u_viewport_h;
        uniform float u_point_scale;
        layout(location=0) in vec3 in_pos;
        layout(location=1) in vec3 in_color;  // 新增颜色输入
        out vec3 v_color;
        out vec3 v_center_vs;
        void main() {
            vec4 view_pos = view * vec4(in_pos, 1.0);
            v_center_vs = view_pos.xyz;
            v_color = in_color;  // 传递颜色
            gl_Position = projection * view_pos;
            float z = max(-view_pos.z, 1e-4);
            float proj_y = projection[1][1];
            float r_px = (proj_y * u_particle_radius_world / z) * (u_viewport_h * 1.2);
            gl_PointSize = clamp(1.5 * r_px * u_point_scale, 1.0, 512.0);
        }
        '''

        # Colored particle fragment shader (新增)
        particle_color_fs = r'''
        #version 330
        uniform mat4 projection;
        uniform float u_particle_radius_world;
        in vec3 v_color;
        in vec3 v_center_vs;
        layout(location = 0) out vec4 frag_color;     // 颜色输出到attachment 0
        layout(location = 1) out float frag_depth;    // 深度输出到attachment 1
        void main() {
            vec2 p = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(p, p);
            if (r2 > 1.0) discard;
            
            // 计算表面深度
            float zcap = sqrt(1.0 - r2);
            float surf_z = v_center_vs.z + u_particle_radius_world * zcap;
            vec4 clip = projection * vec4(v_center_vs.xy, surf_z, 1.0);
            frag_depth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
            gl_FragDepth = frag_depth;
            
            // 使用传递的颜色
            frag_color = vec4(v_color, 0.8);  // 固定透明度
        }
        '''

        # Bilateral filter shader
        bilateral_fs = r'''
        #version 330
        uniform sampler2D u_depth;
        uniform vec2 u_texel;
        uniform int u_filter_interval;
        uniform float u_sigma_xy;
        uniform float u_sigma_z;
        uniform int u_kernel_radius;
        in vec2 v_uv;
        out float frag_out;
        void main() {
            float center = texture(u_depth, v_uv).r;
            if (center < 1e-4) { 
                // 尝试从邻居填充，避免空洞
                float nearest = 0.0;
                float nearest_dist = 1e10;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        vec2 uv = v_uv + vec2(float(dx), float(dy)) * u_texel;
                        float d = texture(u_depth, uv).r;
                        if (d > 1e-4 && length(vec2(dx,dy)) < nearest_dist) {
                            nearest = d;
                            nearest_dist = length(vec2(dx,dy));
                        }
                    }
                }
                frag_out = nearest;
                return; 
            }

            float sum = 0.0;
            float wsum = 0.0;

            for (int dy = -u_kernel_radius; dy <= u_kernel_radius; dy++) {
                for (int dx = -u_kernel_radius; dx <= u_kernel_radius; dx++) {
                    vec2 offset = vec2(float(dx), float(dy)) * float(u_filter_interval);
                    vec2 uv = v_uv + offset * u_texel;

                    float d = texture(u_depth, uv).r;
                    if (d < 1e-4) continue;

                    float d_spatial = length(offset);
                    float w_spatial = exp(-(d_spatial * d_spatial) / (2.0 * u_sigma_xy * u_sigma_xy));

                    float d_depth = abs(d - center);
                    float w_depth = exp(-(d_depth * d_depth) / (2.0 * u_sigma_z * u_sigma_z));

                    float w = w_spatial * w_depth;
                    sum += d * w;
                    wsum += w;
                }
            }

            frag_out = (wsum > 1e-6) ? (sum / wsum) : center;
        }
        '''

        # Shadow shaders
        shadow_vs = r'''
        #version 330
        uniform mat4 u_light_proj;
        uniform mat4 u_light_view;
        uniform float u_particle_radius_world;
        uniform float u_viewport_h;
        layout(location=0) in vec3 in_pos;
        out vec3 v_center_vs_light;
        void main() {
            vec4 view_pos = u_light_view * vec4(in_pos, 1.0);
            v_center_vs_light = view_pos.xyz;
            gl_Position = u_light_proj * view_pos;
            float z = max(-view_pos.z, 1e-3);
            float proj_y = u_light_proj[1][1];
            float point_size = (proj_y * u_particle_radius_world / z) * (u_viewport_h * 0.3) * 1.2;
            gl_PointSize = clamp(point_size, 1.0, 256.0);
        }
        '''

        shadow_fs = r'''
        #version 330
        uniform mat4 u_light_proj;
        uniform float u_particle_radius_world;
        in vec3 v_center_vs_light;
        out float out_depth;
        void main() {
            vec2 p = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(p, p);
            if (r2 > 1.0) discard;
            float zcap = sqrt(1.0 - r2);
            float surf_z = v_center_vs_light.z + u_particle_radius_world * zcap;
            vec4 clip = u_light_proj * vec4(v_center_vs_light.xy, surf_z, 1.0);
            out_depth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
            gl_FragDepth = out_depth;
        }
        '''

        # Composite shader
        comp_fs = r'''
        #version 330
        uniform sampler2D u_depth;
        uniform sampler2D u_thick;
        uniform sampler2D u_shadow;
        uniform sampler2D u_particle_color;  // 新增：粒子颜色纹理
        uniform vec2 u_texel;
        uniform vec2 u_shadow_texel;
        uniform float u_proj_x;
        uniform float u_proj_y;
        uniform mat4 u_view_inv;
        uniform mat4 u_light_vp;
        uniform vec3 u_light_dir_ws;
        uniform vec3 u_water_color;
        uniform float u_alpha_base;
        uniform float u_fresnel_power;
        uniform float u_spec_power;
        uniform float u_sigma_a;
        uniform float u_sigma_s;
        uniform float u_shadow_strength;
        uniform float u_caustic_strength;
        uniform float u_caustic_power;
        uniform bool u_use_particle_color;   // 新增：是否使用粒子颜色
        uniform float u_particle_tint;       // pH 染色强度（调试面板实时可调）

        in vec2 v_uv;
        out vec4 frag_color;

        vec3 vs_pos(vec2 uv, float lin_d) {
            vec2 ndc = uv * 2.0 - 1.0;
            return vec3(ndc.x * lin_d / u_proj_x, ndc.y * lin_d / u_proj_y, -lin_d);
        }

        vec3 vs_normal(vec2 uv, float dc) {
            vec3 pc = vs_pos(uv, dc);
            float dr = texture(u_depth, uv + vec2(u_texel.x * 2.0, 0.0)).r;
            float dl = texture(u_depth, uv - vec2(u_texel.x * 2.0, 0.0)).r;
            float du = texture(u_depth, uv + vec2(0.0, u_texel.y * 2.0)).r;
            float dd = texture(u_depth, uv - vec2(0.0, u_texel.y * 2.0)).r;

            vec3 pr = vs_pos(uv + vec2(u_texel.x * 2.0, 0.0), dr);
            vec3 pl = vs_pos(uv - vec2(u_texel.x * 2.0, 0.0), dl);
            vec3 pu = vs_pos(uv + vec2(0.0, u_texel.y * 2.0), du);
            vec3 pd = vs_pos(uv - vec2(0.0, u_texel.y * 2.0), dd);

            vec3 tangentU_right = pr - pc;
            vec3 tangentU_left = pc - pl;
            vec3 tangentV_up = pu - pc;
            vec3 tangentV_down = pc - pd;

            bool use_left = (dl > 1e-4) && (dr < 1e-4 || abs(tangentU_left.z) < abs(tangentU_right.z));
            bool use_down = (dd > 1e-4) && (du < 1e-4 || abs(tangentV_down.z) < abs(tangentV_up.z));

            vec3 dx, dy;

            if (use_left && dl > 1e-4) dx = normalize(tangentU_left);
            else if (dr > 1e-4) dx = normalize(tangentU_right);
            else return vec3(0.0, 0.0, 1.0);

            if (use_down && dd > 1e-4) dy = normalize(tangentV_down);
            else if (du > 1e-4) dy = normalize(tangentV_up);
            else return vec3(0.0, 0.0, 1.0);

            vec3 n = cross(dx, dy);
            float len = length(n);
            if (len < 1e-8) return vec3(0.0, 0.0, 1.0);
            return n / len;
        }

        vec3 sky(vec3 dir) {
            float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 zenith = vec3(0.10, 0.30, 0.80);
            vec3 horizon = vec3(0.70, 0.85, 1.00);
            vec3 ground = vec3(0.08, 0.08, 0.10);
            vec3 col = (dir.y >= 0.0) ? mix(horizon, zenith, pow(t, 0.6)) : mix(horizon, ground, pow(1.0 - t, 1.5));
            vec3 sun_dir = normalize(u_light_dir_ws);
            float sun = pow(max(dot(dir, sun_dir), 0.0), 256.0);
            col += vec3(1.0, 0.95, 0.80) * sun * 2.0;
            return col;
        }

        float sample_shadow(vec3 pos_ws) {
            vec4 lp = u_light_vp * vec4(pos_ws, 1.0);
            vec3 ndc = lp.xyz / lp.w;
            vec2 suv = ndc.xy * 0.5 + 0.5;
            if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99)
                return 1.0;
            float cur = ndc.z * 0.5 + 0.5;
            float shadow = 0.0;
            for (int dx = -1; dx <= 1; dx++) {
                for (int dy = -1; dy <= 1; dy++) {
                    float s = texture(u_shadow, suv + vec2(dx, dy) * u_shadow_texel).r;
                    shadow += (s + 0.003 < cur) ? (1.0 - u_shadow_strength) : 1.0;
                }
            }
            return shadow / 9.0;
        }

        void main() {
            float lin_d = texture(u_depth, v_uv).r;
            if (lin_d < 1e-4) discard;

            vec3 pos_vs = vs_pos(v_uv, lin_d);
            vec3 N_vs = vs_normal(v_uv, lin_d);

            vec3 pos_ws = (u_view_inv * vec4(pos_vs, 1.0)).xyz;
            vec3 N_ws = normalize(mat3(u_view_inv) * N_vs);
            vec3 cam_ws = (u_view_inv * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
            vec3 V = normalize(cam_ws - pos_ws);

            float NdotV = max(dot(N_ws, V), 0.0);

            float F0 = 0.02;
            float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, u_fresnel_power);
            fresnel = min(fresnel, 0.85);

            float thick = clamp(texture(u_thick, v_uv).r, 0.0, 10.0);
            float trans = exp(-u_sigma_a * thick);
            float scatter = (1.0 - trans) * u_sigma_s;

            vec3 L = normalize(u_light_dir_ws);
            vec3 H = normalize(L + V);
            float NdotL = max(dot(N_ws, L), 0.0);
            float spec = pow(max(dot(N_ws, H), 0.0), u_spec_power);

            float shad = sample_shadow(pos_ws);

            vec3 refl_dir = reflect(-V, N_ws);
            vec3 refr_dir = refract(-V, N_ws, 1.0 / 1.333);
            vec3 env_refl = sky(refl_dir);
            vec3 env_refr = (length(refr_dir) > 0.5) ? sky(refr_dir) : sky(-V);

            // 基础流体颜色
            vec3 base_fluid_color = u_water_color;
            
            // ★ 粒子颜色（pH 着色）只做"薄薄一层"的染色：
            //    早先按 alpha*0.7 混合，pH 色几乎完全盖住水体色，
            //    整杯水看上去像一块荧光塑料。压到 0.35 后仍是"水"，
            //    pH 只是水色上的一层倾向。
            if (u_use_particle_color) {
                vec4 particle_color_sample = texture(u_particle_color, v_uv);
                if (particle_color_sample.a > 0.1) {
                    base_fluid_color = mix(base_fluid_color, particle_color_sample.rgb, particle_color_sample.a * u_particle_tint);
                }
            }

            // Beer-Lambert: transmitted environment attenuated by absorption (line below),
            // plus in-scattered fluid body color from direct lighting (line after)
            vec3 refr_color = trans * env_refr + (1.0 - trans) * base_fluid_color;
            refr_color += base_fluid_color * scatter * NdotL * shad;

            vec3 color = mix(refr_color, env_refl, fresnel);
            color += vec3(1.0) * spec * (0.3 + 0.7 * fresnel) * shad;

            float tC = texture(u_thick, v_uv).r;
            float tR = texture(u_thick, v_uv + vec2(u_texel.x, 0.0)).r;
            float tU = texture(u_thick, v_uv + vec2(0.0, u_texel.y)).r;
            float cgrad = length(vec2(tR - tC, tU - tC));
            float caustic_factor = clamp(cgrad * 4.0, 0.0, 1.0);
            float caustic = pow(caustic_factor, u_caustic_power) * u_caustic_strength;
            // 焦散在早先权重下把水面染成一片黄绿"土堆"。水面的焦散是冷白偏
            // 微黄的高光，不该主导基色：权重压到 0.22 再叠。
            caustic = min(caustic, 0.22);
            color += caustic * vec3(0.95, 0.98, 1.0) * shad;

            // 水面透明度：原来上限 0.98 让水像不透明塑料。水应当"越厚越实、
            // 越薄越透"，且不做成完全不透明。
            float alpha = clamp(u_alpha_base + (1.0 - trans) * 0.55 + fresnel * 0.30, 0.06, 0.82);

            frag_color = vec4(color, alpha);
        }
        '''

        phase_vs = r'''
        #version 330
        uniform mat4 projection;
        uniform mat4 view;
        uniform float u_viewport_h;
        layout(location=0) in vec3 in_pos;
        layout(location=1) in float in_radius;
        layout(location=2) in float in_kind;
        layout(location=3) in vec3 in_color;
        out vec3 v_color;
        out float v_kind;
        void main() {
            vec4 view_pos = view * vec4(in_pos, 1.0);
            gl_Position = projection * view_pos;
            float z = max(-view_pos.z, 1e-4);
            float r_px = projection[1][1] * in_radius / z * (u_viewport_h * 1.2);
            gl_PointSize = clamp(1.5 * r_px, 2.0, 512.0);
            v_color = in_color;
            v_kind = in_kind;
        }
        '''
        phase_fs = r'''
        #version 330
        uniform vec3 u_light_dir;
        in vec3 v_color;
        in float v_kind;
        out vec4 frag_color;
        void main() {
            vec2 p = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(p, p);
            if (r2 > 1.0) discard;
            vec3 n = normalize(vec3(p.x, -p.y, sqrt(max(0.0, 1.0 - r2))));
            if (v_kind > 1.5) {
                // 火头烧到的晶粒：自身发光，中心更亮，不吃场景光照
                float core = 1.0 - r2;
                frag_color = vec4(min(v_color * (0.85 + 0.9 * core), vec3(1.0)), 1.0);
            } else if (v_kind < 0.5) {
                float diffuse = 0.35 + 0.65 * max(dot(n, u_light_dir), 0.0);
                float spec = pow(max(dot(reflect(-u_light_dir, n), vec3(0.0, 0.0, 1.0)), 0.0), 28.0);
                frag_color = vec4(v_color * diffuse + vec3(spec * 0.35), 1.0);
            } else {
                float rim = pow(1.0 - n.z, 2.2);
                float highlight = pow(max(dot(n, normalize(vec3(-0.45, 0.65, 0.75))), 0.0), 42.0);
                vec3 color = mix(vec3(0.72, 0.88, 0.96), vec3(0.96, 0.99, 1.0), rim);
                color += highlight * vec3(0.8);
                float alpha = 0.07 + rim * 0.48 + highlight * 0.35;
                frag_color = vec4(color, alpha);
            }
        }
        '''

        # Compile programs
        self.particle_depth_prog = self.ctx.program(vertex_shader=particle_vs, fragment_shader=particle_depth_fs)
        self.particle_thick_prog = self.ctx.program(vertex_shader=particle_vs, fragment_shader=particle_thick_fs)
        self.particle_color_prog = self.ctx.program(vertex_shader=particle_color_vs, fragment_shader=particle_color_fs)  # 新增
        self.bilateral_prog = self.ctx.program(vertex_shader=quad_vs, fragment_shader=bilateral_fs)
        self.composite_prog = self.ctx.program(vertex_shader=quad_vs, fragment_shader=comp_fs)
        self.shadow_prog = self.ctx.program(vertex_shader=shadow_vs, fragment_shader=shadow_fs)
        self.phase_prog = self.ctx.program(vertex_shader=phase_vs, fragment_shader=phase_fs)

        # Fullscreen quad
        quad = np.array([
            -1.0, -1.0, 1.0, -1.0, -1.0, 1.0,
            -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
        ], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())

        self.quad_vao_bilateral = self.ctx.vertex_array(self.bilateral_prog, [(self.quad_vbo, '2f', 'in_pos')])
        self.quad_vao_comp = self.ctx.vertex_array(self.composite_prog, [(self.quad_vbo, '2f', 'in_pos')])

        # Particle VBO / VAOs
        self.particle_vbo = self.ctx.buffer(reserve=CONFIG.MAX_PARTICLES * 3 * 4)
        self.particle_color_vbo = self.ctx.buffer(reserve=CONFIG.MAX_PARTICLES * 3 * 4)  # 新增颜色VBO
        
        # 基础VAOs
        self.particle_vao_depth = self.ctx.vertex_array(self.particle_depth_prog, [(self.particle_vbo, '3f', 'in_pos')])
        self.particle_vao_thick = self.ctx.vertex_array(self.particle_thick_prog, [(self.particle_vbo, '3f', 'in_pos')])
        self.shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(self.particle_vbo, '3f', 'in_pos')])
        
        # 带颜色的VAO（新增）
        self.particle_vao_colored = self.ctx.vertex_array(
            self.particle_color_prog, 
            [
                (self.particle_vbo, '3f', 'in_pos'),
                (self.particle_color_vbo, '3f', 'in_color')  # 颜色属性
            ]
        )
        
        # 初始化彩色粒子资源
        self._init_color_particle_resources()

        phase_capacity = int(CONFIG.MAX_PARTICLES) + 256
        self.phase_vbo = self.ctx.buffer(reserve=phase_capacity * 8 * 4)
        self.phase_vao = self.ctx.vertex_array(
            self.phase_prog,
            [(self.phase_vbo, '3f 1f 1f 3f', 'in_pos', 'in_radius',
              'in_kind', 'in_color')])

    def update_mesh_data(self, vertices, triangles):
        """Update mesh vertex and index data - GPU优化版"""
        if vertices is None or triangles is None:
            return

        if len(vertices) == 0 or len(triangles) == 0:
            self.vertices = []
            self.triangles = []
            self.vertex_count = 0
            self.index_count = 0
            return

        self.vertices = vertices
        self.triangles = triangles

        t0 = time.perf_counter()
        vertex_data = self._create_vertex_data(vertices, triangles)
        indices_u32 = np.asarray(triangles, dtype=np.uint32).reshape(-1)
        t_cpu = time.perf_counter() - t0

        vertex_bytes = vertex_data.nbytes
        index_bytes = indices_u32.nbytes

        recreate_buffers = (
            self.vertex_buffer is None or
            self.index_buffer is None or
            vertex_bytes > self.vertex_buffer.size or
            index_bytes > self.index_buffer.size
        )

        if recreate_buffers:
            if self.vertex_buffer:
                self.vertex_buffer.release()
            if self.index_buffer:
                self.index_buffer.release()
            if self.vao:
                self.vao.release()

            self.vertex_buffer = self.ctx.buffer(reserve=max(vertex_bytes, self.max_vertices * 24))
            self.index_buffer = self.ctx.buffer(reserve=max(index_bytes, self.max_indices * 4))

            self.vao = self.ctx.vertex_array(
                self.prog,
                [(self.vertex_buffer, '3f 3f', 0, 1)],
                self.index_buffer,
                index_element_size=4,
            )

        t1 = time.perf_counter()
        self.vertex_buffer.write(vertex_data.tobytes())
        self.index_buffer.write(indices_u32.tobytes())
        t_gpu = time.perf_counter() - t1

        self.vertex_count = int(vertex_data.shape[0])
        self.index_count = int(indices_u32.size)

        self._tlog.print(
            f"upload: cpu_prep={t_cpu*1000:.1f}ms gpu_write={t_gpu*1000:.1f}ms "
            f"verts={self.vertex_count} idx={self.index_count}"
        )

        self.mesh_system.performance_stats['gpu_upload_time'] = t_gpu

    def _ensure_ssfr_targets(self, width: int, height: int):
        w = max(1, int(width * self.ssfr_scale))
        h = max(1, int(height * self.ssfr_scale))
        if w == self._ssfr_w and h == self._ssfr_h and getattr(self, "depth_fbo0", None) is not None:
            return

        self._ssfr_w, self._ssfr_h = w, h

        # Release old resources
        for obj in (
            getattr(self, "depth_fbo0", None),
            getattr(self, "depth_fbo1", None),
            getattr(self, "thick_fbo", None),
            getattr(self, "depth_tex0", None),
            getattr(self, "depth_tex1", None),
            getattr(self, "thick_tex", None),
            getattr(self, "_depth_rb0", None),
            getattr(self, "_depth_rb1", None),
        ):
            try:
                if obj is not None:
                    obj.release()
            except Exception:
                pass

        # Linear depth textures
        self.depth_tex0 = self.ctx.texture((w, h), components=1, dtype='f4')
        self.depth_tex1 = self.ctx.texture((w, h), components=1, dtype='f4')
        for t in (self.depth_tex0, self.depth_tex1):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # Depth renderbuffers
        self._depth_rb0 = self.ctx.depth_renderbuffer((w, h))
        self._depth_rb1 = self.ctx.depth_renderbuffer((w, h))

        # Thickness texture
        self.thick_tex = self.ctx.texture((w, h), components=1, dtype='f2')
        self.thick_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # FBOs
        self.depth_fbo0 = self.ctx.framebuffer(
            color_attachments=[self.depth_tex0], depth_attachment=self._depth_rb0)
        self.depth_fbo1 = self.ctx.framebuffer(
            color_attachments=[self.depth_tex1], depth_attachment=self._depth_rb1)
        self.thick_fbo = self.ctx.framebuffer(color_attachments=[self.thick_tex])
        
        # 创建彩色粒子FBO（MRT：Multiple Render Targets）
        self._ensure_color_particle_targets(w, h)

    def _ensure_color_particle_targets(self, width: int, height: int):
        """确保彩色粒子渲染目标存在"""
        if (hasattr(self, '_color_particle_w') and 
            hasattr(self, '_color_particle_h') and
            self._color_particle_w == width and 
            self._color_particle_h == height and 
            self.color_particle_fbo is not None):
            return
        
        self._color_particle_w = width
        self._color_particle_h = height
        
        # 释放旧资源
        for obj in (
            getattr(self, 'color_particle_fbo', None),
            getattr(self, 'color_particle_color_tex', None),
            getattr(self, 'color_particle_depth_tex', None),
            getattr(self, '_color_particle_depth_rb', None)
        ):
            try:
                if obj is not None:
                    obj.release()
            except Exception:
                pass
        
        # 创建颜色纹理 (RGBA8)
        self.color_particle_color_tex = self.ctx.texture((width, height), components=4, dtype='f1')
        self.color_particle_color_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        
        # 创建深度纹理 (R32F)
        self.color_particle_depth_tex = self.ctx.texture((width, height), components=1, dtype='f4')
        self.color_particle_depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        
        # 创建深度渲染缓冲区
        self._color_particle_depth_rb = self.ctx.depth_renderbuffer((width, height))
        
        # 创建MRT FBO
        self.color_particle_fbo = self.ctx.framebuffer(
            color_attachments=[self.color_particle_color_tex, self.color_particle_depth_tex],
            depth_attachment=self._color_particle_depth_rb
        )
    
    def _ensure_shadow_targets(self, width: int, height: int):
        w = CONFIG.SHADOW_MAP_SIZE
        h = CONFIG.SHADOW_MAP_SIZE
        if w == self.shadow_w and h == self.shadow_h and self.shadow_fbo is not None:
            return

        self.shadow_w, self.shadow_h = w, h

        # Release old shadow resources
        for obj in (self.shadow_fbo, self.shadow_tex, getattr(self, "_shadow_depth_rb", None)):
            try:
                if obj is not None:
                    obj.release()
            except Exception:
                pass

        self.shadow_tex = self.ctx.texture((w, h), components=1, dtype='f4')
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_tex.repeat_x = False
        self.shadow_tex.repeat_y = False

        self._shadow_depth_rb = self.ctx.depth_renderbuffer((w, h))
        self.shadow_fbo = self.ctx.framebuffer(
            color_attachments=[self.shadow_tex], depth_attachment=self._shadow_depth_rb)

    def update_particles(self, positions: np.ndarray):
        """更新粒子位置数据

        Args:
            positions: shape (N,3) float32 粒子位置数组

        颜色不在这里更新：pH→颜色由 on_ph_data_updated 单独驱动，
        位置每帧都变而 pH 只在化学步变，绑在一起会白跑一遍 O(N) 转换。
        """
        if positions is None:
            self.particle_count = 0
            return
        
        n = int(len(positions))
        self.particle_count = n
        
        if n == 0 or self.particle_vbo is None:
            return

        # 确保数据类型和连续性
        pos = np.asarray(positions, dtype=np.float32)
        if not pos.flags['C_CONTIGUOUS']:
            pos = np.ascontiguousarray(pos)

        # 计算所需字节数
        byte_len = n * 3 * 4  # 3个float32，每个4字节
        
        # 如果缓冲区太小，重新创建
        if byte_len > self.particle_vbo.size:
            self._resize_particle_buffers(byte_len, n)

        # 写入粒子数据。直接传 numpy 数组（走 buffer 协议），不用 .tobytes()：
        # 后者会再复制一整份 N*3*4 字节，10M 粒子时是每帧 120 MB 的无谓拷贝。
        try:
            self.particle_vbo.write(pos)
        except Exception as e:
            print(f"✗ 粒子数据更新失败: {e}")
            return

    def reset_particles(self) -> None:
        """清空全部粒子渲染状态（"重置场景"用，见 §3.2-D）。

        particle_count 与 colored_particle_count 必须一起归零：颜色 VBO 里
        上一批粒子的颜色还在，只清前者的话 GUI 那句 `n > colored` 门槛
        （coupled_chemistry_physics_gui.py:5176）在新批次上不成立，不会补
        「无数据」色；而着色渲染门看的是 `colored >= particle_count`，于是
        重置后投放的第一批粒子会被画成上一批前几名的颜色。
        """
        self.particle_count = 0
        self.colored_particle_count = 0
        self.solid_positions = np.zeros((0, 3), dtype=np.float32)
        self.solid_radii = np.zeros(0, dtype=np.float32)
        self.solid_flame_rgb = np.zeros((0, 3), dtype=np.float32)
        self.solid_burning = np.zeros(0, dtype=bool)
        self.gas_positions = np.zeros((0, 3), dtype=np.float32)
        self.gas_radii = np.zeros(0, dtype=np.float32)

    def _resize_particle_buffers(self, byte_len: int, n: int):
        """调整粒子缓冲区大小"""
        # 释放旧资源
        try:
            self.particle_vbo.release()
            if self.particle_color_vbo:
                self.particle_color_vbo.release()
        except:
            pass
            
        self.particle_vbo = self.ctx.buffer(reserve=max(byte_len, CONFIG.MAX_PARTICLES * 3 * 4))
        self.particle_color_vbo = self.ctx.buffer(reserve=max(byte_len, CONFIG.MAX_PARTICLES * 3 * 4))
        # 重建等于清空：颜色 VBO 里的旧数据没了，必须让上层重新上色，
        # 否则渲染门会放行一批全零（黑色）颜色。
        self.colored_particle_count = 0

        # 重新创建VAOs
        try:
            if self.particle_vao_depth:
                self.particle_vao_depth.release()
            if self.particle_vao_thick:
                self.particle_vao_thick.release()
            if self.shadow_vao:
                self.shadow_vao.release()
            if self.particle_vao_colored:
                self.particle_vao_colored.release()
        except:
            pass

        self.particle_vao_depth = self.ctx.vertex_array(
            self.particle_depth_prog, [(self.particle_vbo, '3f', 'in_pos')]
        )
        self.particle_vao_thick = self.ctx.vertex_array(
            self.particle_thick_prog, [(self.particle_vbo, '3f', 'in_pos')]
        )
        self.shadow_vao = self.ctx.vertex_array(
            self.shadow_prog, [(self.particle_vbo, '3f', 'in_pos')]
        )
        
        # 带颜色的VAO
        self.particle_vao_colored = self.ctx.vertex_array(
            self.particle_color_prog,
            [
                (self.particle_vbo, '3f', 'in_pos'),
                (self.particle_color_vbo, '3f', 'in_color')
            ]
        )

    def update_particle_colors(self, colors: np.ndarray):
        """更新粒子颜色数据
        
        Args:
            colors: shape (N,3) float32 RGB颜色数组，值范围[0,1]
        """
        if colors is None or self.particle_color_vbo is None:
            return
            
        n = min(len(colors), self.particle_count)
        if n == 0:
            return
            
        # 确保数据类型和连续性
        color_data = np.asarray(colors[:n], dtype=np.float32)
        if not color_data.flags['C_CONTIGUOUS']:
            color_data = np.ascontiguousarray(color_data)
            
        # 写入颜色数据
        try:
            self.particle_color_vbo.write(color_data)
            self.colored_particle_count = n
        except Exception as e:
            print(f"✗ 粒子颜色更新失败: {e}")

    def fill_new_particle_colors(self, n_old: int, n_new: int):
        """给新增的粒子尾部补「无数据」色，不重算已有粒子的颜色。

        点击加粒子时只有尾部是新的，前面 n_old 个的颜色仍然有效（决策 D3
        保证 particleId==行号，老粒子不会被重排）。原来这里靠整帧重跑
        convert_ph_to_color 来覆盖新粒子，10M 时是每帧多花数秒。
        """
        if n_new <= n_old or self.particle_color_vbo is None:
            return
        tail = np.empty((n_new - n_old, 3), dtype=np.float32)
        tail[:] = np.asarray(self.NO_DATA_RGB, dtype=np.float32)
        try:
            self.particle_color_vbo.write(tail, offset=n_old * 3 * 4)
            self.colored_particle_count = max(self.colored_particle_count, n_new)
        except Exception as e:
            print(f"✗ 新增粒子颜色填充失败: {e}")

    # 【决策 D9 —— 用户裁决：pH 图层按粒子画「无数据」，其余照画】
    # 一个既不在酸端也不在碱端、明显不属于色带任何一段的中性灰蓝。
    # 原来没有这个概念：NaN 走到色带末尾的 else 分支，t=(nan-0.857)/0.143 仍是
    # nan，那一格颜色变成 (nan, 0, 1) 写进 VBO——"没数据"在屏幕上是一片花，
    # 而且 np.min/np.max 一旦被 NaN 污染，范围日志也跟着说谎。
    NO_DATA_RGB = (0.42, 0.45, 0.52)

    def convert_ph_to_color(self, ph_values: np.ndarray) -> np.ndarray:
        """将pH值转换为RGB颜色

        Args:
            ph_values: pH值数组，通常范围0-14；
                       **允许含 NaN**，NaN/±inf 表示"该粒子本帧没有 pH 数据"
                       （决策 D9：按粒子画「无数据」色，其余粒子照常上色，
                       绝不把无数据画成 pH 0 / pH 7 / pH 14 中的任何一种）。

        Returns:
            colors: (N,3) RGB颜色数组，值范围[0,1]，保证有限（无 NaN 写入 GPU）
        """
        if ph_values is None or len(ph_values) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        ph_arr = np.asarray(ph_values, dtype=np.float64).ravel()
        valid = np.isfinite(ph_arr)

        # 先把所有粒子置为「无数据」色，再用真实 pH 覆盖有值的那些粒子：
        # 这样"漏掉一个分支"最坏结果也只是显示无数据，不会显示假酸假碱。
        colors = np.empty((ph_arr.size, 3), dtype=np.float32)
        colors[:] = np.asarray(self.NO_DATA_RGB, dtype=np.float32)

        # 将pH值归一化到[0,1]范围
        # pH 0-14 映射到 0-1
        normalized_ph = np.clip((ph_arr - 0.0) / (14.0 - 0.0), 0.0, 1.0)

        # 色带是 6 段分段线性（中酸段内部再分两半）。原实现逐粒子走 if/elif
        # 链，是 O(N) 次 Python 解释执行；这里按段分组，每段整块向量化，
        # 断点与各式系数与原逐粒子版本逐字一致（含浮点减法写法）。
        rows = np.flatnonzero(valid)
        if rows.size == 0:
            return colors
        x_all = normalized_ph[rows]
        edges = (0.214, 0.429, 0.5, 0.643, 0.857)
        seg = np.searchsorted(edges, x_all, side="right")

        for s in range(6):
            sel = np.flatnonzero(seg == s)
            if sel.size == 0:
                continue
            x = x_all[sel]
            rgb = np.empty((sel.size, 3), dtype=np.float32)
            if s == 0:      # 强酸性 (pH 1-3): 深红到橙红
                t = x / 0.214
                rgb[:, 0] = 1.0
                rgb[:, 1] = t * 0.4
                rgb[:, 2] = 0.0
            elif s == 1:    # 中酸性 (pH 4-6): 橙 -> 黄 -> 黄绿
                t = (x - 0.214) / (0.429 - 0.214)
                first = t < 0.5
                t2 = (t - 0.5) * 2.0
                rgb[:, 0] = np.where(first, 1.0, 1.0 - t2 * 0.3)
                rgb[:, 1] = np.where(first, 0.4 + t * 0.6, 1.0)
                rgb[:, 2] = np.where(first, 0.0, t2 * 0.3)
            elif s == 2:    # 中性 (pH 7): 绿色
                t = (x - 0.429) / (0.5 - 0.429)
                rgb[:, 0] = 0.7 + t * 0.3
                rgb[:, 1] = 1.0
                rgb[:, 2] = 0.3 + t * 0.4
            elif s == 3:    # 弱碱性 (pH 8-9): 蓝绿到浅蓝
                t = (x - 0.5) / (0.643 - 0.5)
                rgb[:, 0] = 0.0
                rgb[:, 1] = 1.0 - t * 0.3
                rgb[:, 2] = 0.7 + t * 0.3
            elif s == 4:    # 中碱性 (pH 10-11): 深蓝
                t = (x - 0.643) / (0.857 - 0.643)
                rgb[:, 0] = 0.0
                rgb[:, 1] = 0.3 + t * 0.4
                rgb[:, 2] = 1.0
            else:           # 强碱性 (pH 12-14): 紫到蓝紫
                t = (x - 0.857) / (1.0 - 0.857)
                rgb[:, 0] = t * 0.6
                rgb[:, 1] = 0.0
                rgb[:, 2] = 1.0
            colors[rows[sel]] = rgb

        return colors

    _CONCENTRATION_LUT = None

    @classmethod
    def _concentration_colormap(cls, normalized: np.ndarray) -> np.ndarray:
        if cls._CONCENTRATION_LUT is None:
            n = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            low = n < 0.5
            r = np.where(low, 510.0 * n, 255.0 * (2.0 * n - 0.5))
            g = np.where(low, 510.0 * n, 255.0 * (2.0 - 2.0 * n))
            b = np.where(low, 255.0 * (1.0 - 2.0 * n), 0.0)
            cls._CONCENTRATION_LUT = np.clip(
                np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)
        idx = np.clip(normalized * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return cls._CONCENTRATION_LUT[idx].astype(np.float32) / 255.0

    def convert_concentration_to_color(
            self, values: np.ndarray, log_scale: bool = True) -> np.ndarray:
        """把非负浓度映射为蓝→绿→红；NaN/Inf/负值表示无数据。"""
        if values is None or len(values) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        arr = np.asarray(values, dtype=np.float64).ravel()
        valid = np.isfinite(arr) & (arr >= 0.0)
        colors = np.empty((arr.size, 3), dtype=np.float32)
        colors[:] = np.asarray(self.NO_DATA_RGB, dtype=np.float32)
        if not np.any(valid):
            return colors

        transformed = np.zeros(arr.size, dtype=np.float64)
        normalized = np.zeros(arr.size, dtype=np.float64)
        if log_scale:
            positive = valid & (arr > 0.0)
            transformed[positive] = np.log10(arr[positive])
            if np.any(positive):
                vmin = float(np.min(transformed[positive]))
                vmax = float(np.max(transformed[positive]))
                if vmax > vmin:
                    normalized[positive] = np.clip(
                        (transformed[positive] - vmin) / (vmax - vmin), 0.0, 1.0)
                else:
                    normalized[positive] = 0.5
        else:
            transformed[valid] = arr[valid]
            vmin = float(np.min(transformed[valid]))
            vmax = float(np.max(transformed[valid]))
            if vmax > vmin:
                normalized[valid] = np.clip(
                    (transformed[valid] - vmin) / (vmax - vmin), 0.0, 1.0)
            elif vmax > 0.0:
                normalized[valid] = 0.5
        colors[valid] = self._concentration_colormap(normalized[valid])
        return colors

    def _create_vertex_data(self, vertices, triangles):
        """
        更快/更正确的法线计算版本
        """
        verts = np.asarray(vertices, dtype=np.float32)
        tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        vert_count = verts.shape[0]
        tri_count = tris.shape[0]

        if vert_count == 0 or tri_count == 0:
            if self._vertex_data is None or self._vertex_data.shape[0] < vert_count:
                self._vertex_data = np.empty((max(vert_count, 1), 6), dtype=np.float32)
            vd = self._vertex_data[:vert_count]
            if vert_count:
                vd[:, :3] = verts
                vd[:, 3:] = 0
            return vd

        if self._temp_normals is None or self._temp_normals.shape[0] < vert_count:
            self._temp_normals = np.zeros((vert_count, 3), dtype=np.float32)
            self._temp_counts = np.zeros((vert_count,), dtype=np.int32)
        normals = self._temp_normals[:vert_count]
        counts = self._temp_counts[:vert_count]
        normals.fill(0.0)
        counts.fill(0)

        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]

        face_normals = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(face_normals, axis=1)
        mask = lens > 1e-12
        face_normals[mask] /= lens[mask][:, None]

        np.add.at(normals, tris[:, 0], face_normals)
        np.add.at(normals, tris[:, 1], face_normals)
        np.add.at(normals, tris[:, 2], face_normals)
        np.add.at(counts, tris[:, 0], 1)
        np.add.at(counts, tris[:, 1], 1)
        np.add.at(counts, tris[:, 2], 1)

        m = counts > 0
        normals[m] /= counts[m][:, None]
        nlen = np.linalg.norm(normals, axis=1)
        m2 = nlen > 1e-12
        normals[m2] /= nlen[m2][:, None]

        if self._vertex_data is None or self._vertex_data.shape[0] < vert_count:
            self._vertex_data = np.empty((vert_count, 6), dtype=np.float32)
        vertex_data = self._vertex_data[:vert_count]
        vertex_data[:, :3] = verts
        vertex_data[:, 3:] = normals
        return vertex_data

    def update_static_solids(self, positions: np.ndarray, radii: np.ndarray,
                             flame_rgb=None, burning=None):
        """保存 worker 传来的可见固体副本；GL 写入留在渲染线程。

        flame_rgb/burning 成对给出"这颗晶粒正被火头烧到 + 火焰颜色"，
        缺省表示本帧没有火（固体按普通灰相绘制）。
        """
        pos = np.asarray(positions, dtype=np.float32)
        rad = np.asarray(radii, dtype=np.float32)
        if pos.ndim != 2 or pos.shape[1] != 3 or rad.shape != (len(pos),):
            raise ValueError(f"固体数据形状错误: positions={pos.shape}, radii={rad.shape}")
        if not np.isfinite(pos).all() or not np.isfinite(rad).all() or np.any(rad <= 0.0):
            raise ValueError("固体位置或半径含 NaN/Inf/非正数")
        if flame_rgb is None or burning is None:
            rgb = np.zeros((len(pos), 3), dtype=np.float32)
            lit = np.zeros(len(pos), dtype=bool)
        else:
            rgb = np.asarray(flame_rgb, dtype=np.float32)
            lit = np.asarray(burning, dtype=bool)
            if rgb.shape != (len(pos), 3) or lit.shape != (len(pos),):
                raise ValueError(
                    f"火焰数据与固体数量不符: flame_rgb={rgb.shape}, "
                    f"burning={lit.shape}, 固体 {len(pos)} 颗")
            if not np.isfinite(rgb).all():
                raise ValueError("火焰颜色含 NaN/Inf")
        self.solid_positions = pos.copy()
        self.solid_radii = rad.copy()
        self.solid_flame_rgb = np.clip(rgb, 0.0, 1.0).copy()
        self.solid_burning = lit.copy()

    def update_gas_bubbles(self, positions: np.ndarray, radii: np.ndarray):
        """保存 worker 传来的气泡副本；真正的 GL 写入留在渲染线程。"""
        pos = np.asarray(positions, dtype=np.float32)
        rad = np.asarray(radii, dtype=np.float32)
        if pos.ndim != 2 or pos.shape[1] != 3 or rad.shape != (len(pos),):
            raise ValueError(f"气泡数据形状错误: positions={pos.shape}, radii={rad.shape}")
        if not np.isfinite(pos).all() or not np.isfinite(rad).all() or np.any(rad <= 0.0):
            raise ValueError("气泡位置或半径含 NaN/Inf/非正数")
        self.gas_positions = pos.copy()
        self.gas_radii = rad.copy()

    def _upload_phase_particles(self) -> None:
        n_solid = int(len(self.solid_positions))
        n_gas = int(len(self.gas_positions))
        total = n_solid + n_gas
        self.phase_count = n_solid
        self.gas_count = n_gas
        if total == 0 or self.phase_vbo is None:
            return
        data = np.empty((total, 8), dtype=np.float32)
        if n_solid:
            data[:n_solid, 0:3] = self.solid_positions
            data[:n_solid, 3] = self.solid_radii
            data[:n_solid, 4] = 0.0
            shade = np.linspace(0.38, 0.52, n_solid, dtype=np.float32)[:, None]
            data[:n_solid, 5:8] = shade
            # 被火头烧到的晶粒换 kind=2（自发光）并改用火焰色
            lit = np.flatnonzero(self.solid_burning[:n_solid])
            if lit.size:
                data[lit, 4] = 2.0
                data[lit, 5:8] = self.solid_flame_rgb[:n_solid][lit]
        if n_gas:
            data[n_solid:, 0:3] = self.gas_positions
            data[n_solid:, 3] = self.gas_radii
            data[n_solid:, 4] = 1.0
            data[n_solid:, 5:8] = (0.82, 0.93, 0.98)
        self.phase_vbo.write(data)

    def _render_phase_overlay(self, width: int, height: int, projection,
                              view, screen_fbo) -> None:
        if self.phase_prog is None or self.phase_vao is None:
            return
        self._upload_phase_particles()
        if self.phase_count + self.gas_count == 0:
            return
        screen_fbo.use()
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.ctx.depth_mask = True
        # 深度由各渲染入口在合成水之前统一清到 1。这里绝不能再 clear：
        # 本机 moderngl 实测 depth-only clear 会连带把颜色缓冲清成黑屏，
        # 刚合成的液体会被整屏擦掉，只剩固体/气体。
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        try:
            prog = self.phase_prog
            prog['projection'].write(projection.astype(np.float32).tobytes())
            prog['view'].write(view.astype(np.float32).tobytes())
            prog['u_viewport_h'].value = float(height)
            light_dir = self.light_pos - self.light_target
            light_dir = light_dir / (np.linalg.norm(light_dir) + 1.0e-8)
            prog['u_light_dir'].value = tuple(light_dir.astype(np.float32).tolist())
            if self.phase_count:
                self.phase_vao.render(moderngl.POINTS, vertices=self.phase_count)
            if self.gas_count:
                self.ctx.depth_mask = False
                self.phase_vao.render(moderngl.POINTS, vertices=self.gas_count,
                                      first=self.phase_count)
        finally:
            self.ctx.depth_mask = True
            self.ctx.disable(moderngl.DEPTH_TEST)

    def render(self, width, height, screen_fbo=None):
        """Render the scene"""
        if not self.ctx:
            return

        if self.use_ssfr:
            self._render_ssfr(width, height, screen_fbo)
            return

        # Original mesh rendering logic
        projection = create_perspective_matrix(60.0, width / height, 0.1, 100.0)
        cam_pos = calculate_camera_position(
            self.camera_distance,
            self.camera_angle_x,
            self.camera_angle_y,
            self.camera_target,
        )
        view = create_lookat_matrix(
            cam_pos, self.camera_target, [0.0, 1.0, 0.0])
        model = np.eye(4, dtype=np.float32)

        self.prog['projection'].write(projection.astype('f4').tobytes())
        self.prog['view'].write(view.astype('f4').tobytes())
        self.prog['model'].write(model.astype('f4').tobytes())
        self.prog['light_pos'].value = (5.0, 8.0, 5.0)
        self.prog['camera_pos'].value = tuple(cam_pos)
        self.prog['water_color'].value = CONFIG.WATER_COLOR
        self.prog['alpha_base'].value = CONFIG.ALPHA_BASE
        self.prog['fresnel_power'].value = CONFIG.FRESNEL_POWER
        self.prog['spec_power'].value = CONFIG.SPEC_POWER
        self.prog['absorption'].value = 2.0

        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        # self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.depth_mask = True
        self.ctx.clear(0.1, 0.1, 0.15, 1.0, depth=1.0)

        fbo = self.ctx.detect_framebuffer()
        fbo.use()

        if self.vao is not None and self.index_count > 0:
            self.vao.render(moderngl.TRIANGLES, vertices=self.index_count)
        self._render_phase_overlay(width, height, projection, view,
                                   screen_fbo or fbo)

    def _render_ssfr(self, width: int, height: int, screen_fbo):
        self._ensure_ssfr_targets(width, height)
        self._ensure_shadow_targets(width, height)
        self.use_colored_particles  = True
        near, far = 0.1, 100.0
        projection = create_perspective_matrix(60.0, width / height, near, far)
        cam_pos = calculate_camera_position(self.camera_distance, self.camera_angle_x, self.camera_angle_y, self.camera_target)
        view = create_lookat_matrix(cam_pos, self.camera_target, [0.0, 1.0, 0.0])
        view_inv = np.linalg.inv(view).astype(np.float32)

        r_world = float(self.ssfr_particle_radius_world)

        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        # Pass 1 - Depth (原始深度pass)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.depth_fbo0.use()
        self.ctx.viewport = (0, 0, self._ssfr_w, self._ssfr_h)
        # 清除深度为远平面(1.0)，颜色为黑色
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        # ★ 修改：即使没有粒子也执行深度pass，确保纹理被正确初始化
        if self.particle_count > 0 and self.particle_vao_depth is not None:
            p = self.particle_depth_prog
            p['projection'].write(projection.tobytes())
            p['view'].write(view.tobytes())
            p['u_particle_radius_world'].value = r_world
            p['u_viewport_h'].value = float(self._ssfr_h)
            p['u_point_scale'].value = 1.0
            self.particle_vao_depth.render(mode=moderngl.POINTS, vertices=self.particle_count)
            self._tlog.print(f"✓ 渲染了 {self.particle_count} 个粒子的深度")
        else:
            self._tlog.print(f"⚠ 深度pass: 粒子数量为 {self.particle_count}，仅执行清屏操作")

        # Pass 1.5 - Colored Particles (新增：独立的颜色渲染pass)
        if (hasattr(self, 'use_colored_particles') and 
            self.use_colored_particles and 
            self.particle_count > 0 and
            self.colored_particle_count >= self.particle_count):
            
            # 切换到彩色粒子FBO (MRT)
            self.color_particle_fbo.use()
            self.ctx.viewport = (0, 0, self._ssfr_w, self._ssfr_h)
            # 清除颜色为透明黑色，深度为远平面
            self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            
            # 启用深度测试和混合
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            
            # 渲染带颜色的粒子
            p = self.particle_color_prog
            p['projection'].write(projection.tobytes())
            p['view'].write(view.tobytes())
            p['u_particle_radius_world'].value = r_world
            p['u_viewport_h'].value = float(self._ssfr_h)
            p['u_point_scale'].value = 1.0
            self.particle_vao_colored.render(mode=moderngl.POINTS, vertices=self.particle_count)
            
            self._tlog.print(f"✓ 渲染了 {self.particle_count} 个彩色粒子")
        
        self.ctx.disable(moderngl.BLEND)

        # Pass 2 - Bilateral filtering with clean ping-pong logic
        self.ctx.disable(moderngl.DEPTH_TEST)
        
        # Perform bilateral filtering with proper ping-pong
        final_depth_tex = self._filter_depth_passes()

        # Save depth texture if needed
        current_time = time.time()
        if current_time - self.last_depth_save_time >= self.depth_save_interval:
            self._save_depth_texture("depth_tex0")
            self.last_depth_save_time = current_time
            self.depth_frame_counter += 1

        # 需要时回读一次最终（双边滤波后）深度：供鼠标反投影使用。
        # 每帧无条件回读会让 GPU 管线同步等待，是历史上最大的单帧卡顿源。
        if self.expose_depth_buffer and self._depth_exposure_requested:
            self._expose_depth_for_projection(final_depth_tex)
            self._depth_exposure_requested = False

        # Pass 3 - Thickness
        self.thick_fbo.use()
        self.ctx.viewport = (0, 0, self._ssfr_w, self._ssfr_h)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)

        if self.particle_count > 0:
            p = self.particle_thick_prog
            p['projection'].write(projection.tobytes())
            p['view'].write(view.tobytes())
            p['u_particle_radius_world'].value = r_world
            p['u_viewport_h'].value = float(self._ssfr_h)
            p['u_point_scale'].value = 1.0
            self.particle_vao_thick.render(mode=moderngl.POINTS, vertices=self.particle_count)

        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # Pass 4 - Shadow
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)

        light_proj = create_perspective_matrix(70.0, 1.0, 0.5, 60.0)
        light_view = create_lookat_matrix(self.light_pos.tolist(), self.light_target.tolist(), [0.0, 1.0, 0.0])
        light_vp = (light_proj @ light_view).astype(np.float32)
        light_dir_ws = (self.light_target - self.light_pos)
        light_dir_ws = light_dir_ws / (np.linalg.norm(light_dir_ws) + 1e-8)

        self.shadow_fbo.use()
        self.ctx.viewport = (0, 0, self.shadow_w, self.shadow_h)
        self.ctx.clear(1.0, 1.0, 1.0, 1.0)

        if self.particle_count > 0:
            p = self.shadow_prog
            p['u_light_proj'].write(light_proj.tobytes())
            p['u_light_view'].write(light_view.tobytes())
            p['u_particle_radius_world'].value = r_world
            p['u_viewport_h'].value = float(self.shadow_h)
            self.shadow_vao.render(mode=moderngl.POINTS, vertices=self.particle_count)

        # Pass 5 - Composite
        if screen_fbo is None:
            screen_fbo = self.ctx.detect_framebuffer()
        screen_fbo.use()
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = True
        self.ctx.clear(0.06, 0.08, 0.12, 1.0, depth=1.0)

        cp = self.composite_prog

        cp['u_texel'].value = (1.0 / self._ssfr_w, 1.0 / self._ssfr_h)
        cp['u_proj_x'].value = float(projection[0, 0])
        cp['u_proj_y'].value = float(projection[1, 1])
        cp['u_view_inv'].write(view_inv.tobytes())

        cp['u_light_vp'].write(light_vp.tobytes())
        cp['u_light_dir_ws'].value = tuple(light_dir_ws.astype(np.float32).tolist())
        cp['u_shadow_texel'].value = (1.0 / self.shadow_w, 1.0 / self.shadow_h)

        cp['u_water_color'].value = CONFIG.WATER_COLOR
        cp['u_alpha_base'].value = CONFIG.ALPHA_BASE
        cp['u_fresnel_power'].value = CONFIG.FRESNEL_POWER
        cp['u_spec_power'].value = CONFIG.SPEC_POWER
        cp['u_sigma_a'].value = CONFIG.SIGMA_A
        cp['u_sigma_s'].value = CONFIG.SIGMA_S

        cp['u_shadow_strength'].value = CONFIG.SHADOW_STRENGTH
        cp['u_caustic_strength'].value = CONFIG.CAUSTIC_STRENGTH
        cp['u_caustic_power'].value = CONFIG.CAUSTIC_POWER
        cp['u_particle_tint'].value = float(getattr(self, 'particle_tint', 0.35))

        # 绑定纹理
        final_depth_tex.use(location=0)
        self.thick_tex.use(location=1)
        self.shadow_tex.use(location=2)
        
        # ★ 新增：绑定粒子颜色纹理（如果存在且启用）
        use_particle_color = (hasattr(self, 'use_colored_particles') and 
                             self.use_colored_particles and 
                             self.color_particle_color_tex is not None)
        
        if use_particle_color:
            self.color_particle_color_tex.use(location=3)
            cp['u_particle_color'].value = 3
            self._tlog.print("✓ 使用粒子颜色纹理进行渲染")
        else:
            # 如果没有粒子颜色，绑定一个默认的黑色纹理或者使用depth纹理作为占位符
            final_depth_tex.use(location=3)  # 占位符
            cp['u_particle_color'].value = 3
            
        cp['u_depth'].value = 0
        cp['u_thick'].value = 1
        cp['u_shadow'].value = 2
        cp['u_use_particle_color'].value = use_particle_color

        self.quad_vao_comp.render(moderngl.TRIANGLES, vertices=6)
        if screen_fbo is None:
            screen_fbo = self.ctx.detect_framebuffer()
        self._render_phase_overlay(width, height, projection, view,
                                   screen_fbo)

    def render_default_scene(self, width, height):
        """渲染默认场景"""
        if not self.ctx or not self.prog:
            return

        try:
            self.ctx.clear(0.1, 0.1, 0.15, 1.0)
            fbo = self.ctx.detect_framebuffer()
            fbo.use()

            if not hasattr(self, '_cached_projection'):
                self._cached_projection = np.empty((4, 4), dtype=np.float32)
                self._cached_view = np.empty((4, 4), dtype=np.float32)
                self._cached_model = np.eye(4, dtype=np.float32)

            create_perspective_matrix(60.0, width / height, 0.1, 100.0, out=self._cached_projection)
            camera_pos = calculate_camera_position(self.camera_distance, self.camera_angle_x, self.camera_angle_y, self.camera_target)
            create_lookat_matrix(camera_pos, self.camera_target, [0.0, 1.0, 0.0], out=self._cached_view)

            self.prog['projection'].write(self._cached_projection.astype('f4').tobytes())
            self.prog['view'].write(self._cached_view.astype('f4').tobytes())
            self.prog['model'].write(self._cached_model.astype('f4').tobytes())
            self.prog['light_pos'].value = (5.0, 5.0, 5.0)
            self.prog['camera_pos'].value = tuple(camera_pos)

        except Exception as e:
            print(f"Default scene rendering error: {e}")

    def cleanup(self):
        """Clean up OpenGL resources"""
        resources = [
            'vao', 'vertex_buffer', 'index_buffer', 'prog',
            'depth_fbo0', 'depth_fbo1', 'thick_fbo',
            'depth_tex0', 'depth_tex1', 'thick_tex',
            'particle_vao_depth', 'particle_vao_thick',
            'particle_depth_prog', 'particle_thick_prog',
            'bilateral_prog', 'quad_vao_bilateral', 'quad_vao_comp',
            # 新增的彩色粒子资源
            'color_particle_fbo', 'color_particle_color_tex', 'color_particle_depth_tex',
            'particle_vao_colored', 'particle_color_prog', 'particle_color_vbo',
            'phase_vao', 'phase_vbo', 'phase_prog',
        ]

        for attr_name in resources:
            obj = getattr(self, attr_name, None)
            try:
                if obj is not None:
                    obj.release()
            except Exception:
                pass

    def _filter_depth_passes(self):
        """执行双边滤波，返回最终的深度纹理"""
        bp = self.bilateral_prog
        bp['u_texel'].value = (1.0 / self._ssfr_w, 1.0 / self._ssfr_h)
        bp['u_sigma_xy'].value = float(self.ssfr_blur_sigma)
        bp['u_sigma_z'].value = float(self.ssfr_depth_sigma)
        
        # 初始化乒乓缓冲
        src_tex = self.depth_tex0
        dst_fbo = self.depth_fbo1

        # 执行5次滤波，间隔按指数增长: 2, 4, 8, 16, 32
        for index, interval in enumerate(self.ssfr_filter_intervals):
            bp['u_kernel_radius'].value = 3 + 2 * index
            dst_fbo.use()
            self.ctx.viewport = (0, 0, self._ssfr_w, self._ssfr_h)
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
            bp['u_filter_interval'].value = interval
            src_tex.use(location=0)
            bp['u_depth'].value = 0
            self.quad_vao_bilateral.render(moderngl.TRIANGLES, vertices=6)
            # 乒乓交换
            src_tex, dst_fbo = (
                self.depth_tex1 if src_tex == self.depth_tex0 else self.depth_tex0,
                self.depth_fbo0 if dst_fbo == self.depth_fbo1 else self.depth_fbo1
            )
            # self._save_depth_texture(src_tex)

        # After 5 iterations (odd count): src_tex=depth_tex1, dst_fbo=depth_fbo0
        # 9x9核精炼 (interval=1): reads depth_tex1 → writes depth_fbo0 (depth_tex0), no hazard
        bp['u_kernel_radius'].value = 4
        bp['u_filter_interval'].value = 1
        dst_fbo.use()
        self.ctx.viewport = (0, 0, self._ssfr_w, self._ssfr_h)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        src_tex.use(location=0)
        bp['u_depth'].value = 0
        self.quad_vao_bilateral.render(moderngl.TRIANGLES, vertices=6)


        # Result is in the texture attached to dst_fbo
        # (depth_fbo0 attaches depth_tex0; depth_fbo1 attaches depth_tex1)
        final_tex = self.depth_tex0 if dst_fbo == self.depth_fbo0 else self.depth_tex1
        # self._save_depth_texture(final_tex)
        return final_tex

    def _save_depth_texture(self, name):
        """保存深度纹理到文件"""
        if not self.depth_save_enabled or not hasattr(self, 'depth_tex0') or self.depth_tex0 is None:
            return
        
        try:
            import os
            import datetime
            
            # 从GPU读取深度纹理数据
            depth_data = self._read_depth_texture(name)
            if depth_data is None:
                return
            
            # 生成文件名
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            frame_num = self.depth_frame_counter
            filename = f"depth_frame_{frame_num:06d}_{timestamp}.{self.depth_save_format}"
            filepath = os.path.join(self.depth_save_path, filename)
            
            # 保存数据
            if self.depth_save_format.lower() == 'png':
                self._save_depth_as_png(depth_data, filepath)
            elif self.depth_save_format.lower() == 'npy':
                self._save_depth_as_npy(depth_data, filepath)
            else:
                # 默认保存为PNG
                self._save_depth_as_png(depth_data, filepath)
            
            print(f"✓ 深度纹理已保存: {filepath}")
            
        except Exception as e:
            print(f"✗ 深度纹理保存失败: {e}")
    
    def _read_depth_texture(self, name):
        """从GPU读取深度纹理数据"""
        try:
            # 确保有有效的深度纹理
            try:
                target = getattr(self, name, None)
            except:
                target = name
            if target is None:
                print("✗ 深度纹理未初始化")
                return None
            
            # 获取纹理尺寸
            width, height = target.size
            
            # 创建临时FBO来读取纹理数据
            temp_fbo = self.ctx.framebuffer(color_attachments=[target])
            
            # 读取浮点数据
            depth_bytes = temp_fbo.read(
                viewport=(0, 0, width, height),
                components=1,
                dtype='f4'
            )
            
            # 释放临时FBO
            temp_fbo.release()
            
            # 转换为numpy数组
            import numpy as np
            depth_data = np.frombuffer(depth_bytes, dtype=np.float32)
            depth_data = depth_data.reshape((height, width))
            
            return depth_data
            
        except Exception as e:
            print(f"✗ 读取深度纹理失败: {e}")
            return None
    
    def _save_depth_as_png(self, depth_data, filepath):
        """将深度数据保存为PNG格式"""
        try:
            import numpy as np
            from PIL import Image
            
            # 处理深度数据
            if self.depth_normalize_range:
                # 归一化到[0,1]范围
                depth_min = np.min(depth_data[depth_data > 0]) if np.any(depth_data > 0) else 0
                depth_max = np.max(depth_data)
                if depth_max > depth_min:
                    normalized = (depth_data - depth_min) / (depth_max - depth_min)
                else:
                    normalized = depth_data
                # 转换为8位灰度图像
                image_data = (normalized * 255).astype(np.uint8)
            else:
                # 直接转换，可能丢失精度
                image_data = (depth_data * 255).astype(np.uint8)
            
            # 创建并保存图像
            image = Image.fromarray(image_data, mode='L')
            image.save(filepath, format='PNG', compress_level=1)
            
        except Exception as e:
            print(f"✗ 保存PNG失败: {e}")
            raise
    
    def _save_depth_as_npy(self, depth_data, filepath):
        """将深度数据保存为NumPy格式"""
        try:
            import numpy as np
            np.save(filepath, depth_data)
        except Exception as e:
            print(f"✗ 保存NPY失败: {e}")
            raise

    def enable_depth_exposure(self, callback=None, format='numpy'):
        """启用深度缓冲暴露用于反投影
        
        Args:
            callback: 可选的回调函数，接收深度数据作为参数
            format: 暴露格式 ('numpy', 'texture', 'both')
        """
        self.expose_depth_buffer = True
        self.depth_exposure_callback = callback
        self.depth_exposure_format = format
        self._depth_exposure_requested = True
        print("✓ 深度缓冲暴露已启用（按需回读）")
        
    def disable_depth_exposure(self):
        """禁用深度缓冲暴露"""
        self.expose_depth_buffer = False
        self.depth_exposure_callback = None
        print("✓ 深度缓冲暴露已禁用")
        
    def request_depth_exposure(self):
        """请求在本帧渲染时回读一次深度（供鼠标反投影取世界坐标）。"""
        if self.expose_depth_buffer:
            self._depth_exposure_requested = True

    def get_exposed_depth_data(self):
        """获取最近一次暴露的深度数据
        
        Returns:
            dict: 包含'data'(numpy数组)和'texture'(ModernGL纹理对象)的字典
        """
        if not self.expose_depth_buffer:
            return None
            
        result = {}
        
        # 返回numpy数据
        if self.depth_exposure_format in ['numpy', 'both'] and self.last_depth_data is not None:
            # 调用方只按坐标取值，不回写，直接给缓存引用，避免每次点鼠标复制整张深度图
            result['data'] = self.last_depth_data
            
        # 返回纹理对象
        if self.depth_exposure_format in ['texture', 'both']:
            # TODO: 这里可以返回深度纹理引用
            # 注意：直接返回纹理对象需要小心生命周期管理
            pass
        return result if result else None
        
    def _expose_depth_for_projection(self, depth_texture):
        """将深度数据暴露给外部用于反投影计算
        
        Args:
            depth_texture: 要暴露的深度纹理对象
        """
        if not self.expose_depth_buffer:
            return
            
        try:
            # 检查纹理是否有效
            if depth_texture is None:
                print("✗ 深度纹理为空，无法暴露")
                return
                
            # 从GPU读取深度数据
            width, height = depth_texture.size
            if width <= 0 or height <= 0:
                print("✗ 深度纹理尺寸无效")
                return
                
            temp_fbo = self.ctx.framebuffer(color_attachments=[depth_texture])
            
            # 读取浮点深度数据
            depth_bytes = temp_fbo.read(
                viewport=(0, 0, width, height),
                components=1,
                dtype='f4'
            )
            
            # 转换为numpy数组
            import numpy as np
            depth_data = np.frombuffer(depth_bytes, dtype=np.float32)
            depth_data = depth_data.reshape((height, width))
            
            # 检查数据有效性
            data_min = np.min(depth_data)
            data_max = np.max(depth_data)
            data_mean = np.mean(depth_data)
            
            # 如果所有数据都是0，记录详细信息
            if data_max == 0.0:
                print(f"⚠ 深度数据全为0! 纹理尺寸: {width}x{height}")
                print(f"  粒子数量: {self.particle_count}")
                print(f"  已上色粒子数: {self.colored_particle_count}")
                print(f"  粒子VBO状态: {self.particle_vbo is not None}")
                print(f"  深度VAO状态: {self.particle_vao_depth is not None}")
                print(f"  深度程序状态: {self.particle_depth_prog is not None}")
            else:
                print(f"✓ 深度数据已暴露: {width}x{height}, 范围 [{data_min:.6f}, {data_max:.6f}], 平均值 {data_mean:.6f}")
            
            # 缓存数据
            self.last_depth_data = depth_data
            
            # 调用回调函数
            if self.depth_exposure_callback:
                try:
                    callback_data = {
                        'data': depth_data,
                        'shape': (height, width),
                        'range': (data_min, data_max),
                        'mean': data_mean,
                        'particle_count': self.particle_count
                    }
                    self.depth_exposure_callback(callback_data)
                except Exception as e:
                    print(f"✗ 深度回调执行失败: {e}")
            
            # 释放临时资源
            temp_fbo.release()
            
        except Exception as e:
            print(f"✗ 深度暴露失败: {e}")
            import traceback
            traceback.print_exc()