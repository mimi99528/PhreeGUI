"""3D 渲染面板的 Qt 控件：`QOpenGLWrapper`。

原本它是嵌在 `CoupledSimulationMainWindow.create_right_panel()` 里的一个
**方法内嵌套类**（主文件 4193-4645 行，缩进 12 空格）。这次提取是纯移动：
类名、三个信号、20 个方法、鼠标语义一律没改，只是把缩进降回模块级。

留在主窗口那边的是装配：三个信号在 `setup_simulation_thread` 里连到 worker
（鼠标只投递"世界坐标 + 流体类型 + 个数"，真正的 `add_particles` 在 worker
线程做），以及 `set_particle_count` 与左侧 spinbox 的对接。这个类本身只吃
`renderer` 和 `mesh_system` 两个引用，不回头找主窗口，所以没有循环依赖。
"""

import logging
import math
import traceback

import numpy as np

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from modular_mesh_system.utils.config import CONFIG
from modular_mesh_system.utils.helpers import calculate_camera_position

import substances

try:
    from phreeqc_config import WATER_COMPOSITIONS
except ImportError:  # 与主文件同款的兜底：拿不到配置就只认三种水
    WATER_COMPOSITIONS = {1: None, 2: None, 3: None}

logger = logging.getLogger(__name__)

class QOpenGLWrapper(QOpenGLWidget):
    # 鼠标线程只负责把"在世界坐标哪里、生成哪种流体、多少个"
    # 投递给 worker 线程。
    particles_requested = Signal(object, int, int)
    substance_requested = Signal(object, str, float)
    substance_key_changed = Signal(str)

    def __init__(self, renderer, mesh_system):
        super().__init__()
        self.renderer = renderer
        self.mesh_system = mesh_system  # 直接传入网格系统引用
        self.ctx = None

        # 鼠标控制相关属性
        self.last_pos = None
        self.is_dragging = False
        self.drag_button = None

        # 粒子生成相关属性
        self.current_fluid_type = 1  # 当前液体类型 (1..7)
        self.allowed_fluid_types = [1, 2, 3]  # 当前场景允许的液体
        self.particles_per_click = 8  # 每次生成的粒子数（左侧面板可调）
        self.selected_substance_key = ""
        self.selected_substance_moles = 0.0
        self.is_generating_particles = False
        self.particle_generation_timer = QTimer()
        self.particle_generation_timer.timeout.connect(self.continue_particle_generation)
        self.particle_generation_timer.setInterval(50)  # 50ms间隔持续生成

        # 设置鼠标跟踪
        self.setMouseTracking(True)

    def set_fluid_types(self, allowed, default=None):
        """限定本场景可生成哪些液体（场景切换时由主窗口调用）。

        只影响"之后点击生成什么水"：已有粒子的化学状态保持不动。
        当前类型不在白名单里时立刻切到默认类型，避免下一次点击
        生成本场景之外的液体。
        """
        allowed = [int(t) for t in allowed if t]
        if not allowed:
            return
        self.allowed_fluid_types = allowed
        if default is not None:
            default = int(default)
            self.current_fluid_type = (
                default if default in allowed else allowed[0])
        elif self.current_fluid_type not in allowed:
            self.current_fluid_type = allowed[0]
        self.update()

    def set_substance_selection(self, key: str, moles: float):
        self.selected_substance_key = str(key)
        self.selected_substance_moles = float(moles)
        substance = substances.substance_by_key(str(key))
        if substance.phase == substances.PHASE_LIQUID:
            self.current_fluid_type = int(substance.fluid_type)
        self.update()

    def initializeGL(self):
        try:
            import moderngl
            self.ctx = moderngl.create_context(standalone=False)
            if not self.renderer.initialize(self.ctx):
                print("渲染器初始化失败")
            else:
                # 启用颜色粒子渲染（但不影响主SSFR流程）
                self.renderer.use_colored_particles = True
                print("✓ 启用pH颜色可视化渲染")
        except Exception as e:
            print(f"OpenGL初始化失败: {e}")

    def mousePressEvent(self, event):
        """鼠标按下事件 - 开始拖拽或粒子生成"""
        if event.button() == Qt.LeftButton:
            if self.selected_substance_key:
                self.generate_particles_at_mouse(event.pos())
                event.accept()
            else:
                # 兼容未选择物质时的旧连续注水模式。
                self.is_generating_particles = True
                self.generate_particles_at_mouse(event.pos())
                self.particle_generation_timer.start()
                event.accept()
        elif event.button() == Qt.RightButton:
            # 右键：开始摄像机拖拽
            self.is_dragging = True
            self.drag_button = event.button()
            self.last_pos = event.pos()
            event.accept()

    def mouseReleaseEvent(self, event):
        """鼠标释放事件 - 结束拖拽或粒子生成"""
        if event.button() == Qt.LeftButton:
            # 停止粒子生成
            self.is_generating_particles = False
            self.particle_generation_timer.stop()
            event.accept()
        elif event.button() == self.drag_button:
            # 结束摄像机拖拽
            self.is_dragging = False
            self.drag_button = None
            self.last_pos = None
            event.accept()

    def mouseMoveEvent(self, event):
        """鼠标移动事件 - 处理摄像机旋转和粒子生成"""
        if self.is_dragging and self.last_pos is not None:
            delta = event.pos() - self.last_pos

            # 根据拖拽方向调整摄像机角度
            sensitivity = 0.01  # 敏感度调节

            if self.drag_button == Qt.RightButton:
                # 右键拖拽：围绕注视点旋转摄像机
                self.renderer.camera_angle_x += delta.x() * sensitivity
                self.renderer.camera_angle_y -= delta.y() * sensitivity  # Y轴反向更符合直觉

                # 限制垂直角度范围，避免万向节锁
                self.renderer.camera_angle_y = max(-math.pi/2 + 0.1, 
                                                  min(math.pi/2 - 0.1, 
                                                      self.renderer.camera_angle_y))

                # 触发重绘
                self.update()

            self.last_pos = event.pos()
            event.accept()
        elif self.is_generating_particles:
            # 持续生成粒子
            self.generate_particles_at_mouse(event.pos())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def paintGL(self):
        if self.ctx:
            try:
                # 检查OpenGL上下文状态（使用更兼容的方式）
                try:
                    # 尝试访问上下文的基本属性来验证其有效性
                    _ = self.ctx.viewport  # 简单的验证访问
                except:
                    print("OpenGL上下文无效，跳过渲染")
                    return

                # 检测当前framebuffer
                screen_fbo = self.ctx.detect_framebuffer()
                if screen_fbo is None:
                    print("无法检测到framebuffer，跳过渲染")
                    return

                screen_fbo.use()

                # 设置视口
                size = self.size()
                if size.width() <= 0 or size.height() <= 0:
                    print("无效的视口尺寸，跳过渲染")
                    return

                self.ctx.viewport = (0, 0, size.width(), size.height())

                # 清屏
                self.ctx.clear(0.1, 0.1, 0.15, 1.0)

                # 调用渲染器
                self.renderer.render(size.width(), size.height(), screen_fbo)

            except Exception as e:
                print(f"渲染错误: {e}")
                import traceback
                traceback.print_exc()

    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放摄像机距离和切换液体类型"""
        delta = event.angleDelta().y()

        if event.modifiers() & Qt.ControlModifier:
            candidates = [
                s.key for s in substances.LIQUID_SUBSTANCES
                if s.is_placeable
            ]
            if candidates:
                current = self.selected_substance_key
                try:
                    i = candidates.index(current)
                except ValueError:
                    i = 0
                i = (i + (1 if delta > 0 else -1)) % len(candidates)
                key = candidates[i]
                self.selected_substance_key = key
                substance = substances.substance_by_key(key)
                self.current_fluid_type = int(substance.fluid_type)
                self.substance_key_changed.emit(key)
                logger.info("切换液体：%s", substance.name)
        else:
            # 普通滚轮：缩放摄像机距离
            zoom_sensitivity = 0.1

            # 调整摄像机距离
            if delta > 0:
                self.renderer.camera_distance *= (1.0 - zoom_sensitivity)
            else:
                self.renderer.camera_distance *= (1.0 + zoom_sensitivity)

            # 限制距离范围：容器 1.6 m 宽、高 2.4 m，
            # 能看全整个杯子大致需要 2.5~8 m。
            self.renderer.camera_distance = max(1.2, min(9.0, self.renderer.camera_distance))

        # 触发重绘
        self.update()
        event.accept()

    def resizeGL(self, width, height):
        if self.ctx and width > 0 and height > 0:
            self.ctx.viewport = (0, 0, width, height)

    def generate_particles_at_mouse(self, mouse_pos):
        """把鼠标命中位置投递给 worker；化学与物理修改均在 worker 线程。"""
        try:
            world_pos = self.world_position_at_mouse(mouse_pos)
            if self.selected_substance_key:
                if self.selected_substance_moles <= 0.0:
                    raise RuntimeError("请先在物质库中设置正数投放量")
                self.substance_requested.emit(
                    world_pos, self.selected_substance_key,
                    self.selected_substance_moles)
            else:
                self.add_fluid_particles(world_pos,
                                         self.current_fluid_type)
        except Exception as e:
            logger.exception("物质投放错误: %s", e)

    def world_position_at_mouse(self, mouse_pos):
        size = self.size()
        x = mouse_pos.x()
        y = mouse_pos.y()
        projection = self.create_projection_matrix(
            size.width(), size.height())
        view = self.create_view_matrix()
        world_pos = self.screen_to_world(
            x, y, size.width(), size.height(), projection, view)
        bounds_min = np.asarray(self.mesh_system.boundary_min)
        bounds_max = np.asarray(self.mesh_system.boundary_max)
        radius = float(CONFIG.PARTICLE_RADIUS)
        for axis in range(3):
            world_pos[axis] = np.clip(
                world_pos[axis],
                bounds_min[axis] + radius,
                bounds_max[axis] - radius)
        return np.asarray(world_pos, dtype=np.float32)

    def continue_particle_generation(self):
        """持续生成粒子（当鼠标按下时）"""
        if self.is_generating_particles:
            cursor_pos = self.mapFromGlobal(self.cursor().pos())
            if self.rect().contains(cursor_pos):
                self.generate_particles_at_mouse(cursor_pos)

    def create_projection_matrix(self, width, height):
        """创建投影矩阵 - 修复版"""
        import numpy as np
        fov = 60.0
        aspect = width / height if height > 0 else 1.0
        near = 0.1
        far = 100.0

        f = 1.0 / math.tan(math.radians(fov) / 2.0)
        nf = 1.0 / (near - far)

        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = (far + near) * nf
        proj[3, 2] = -1.0
        proj[2, 3] = 2.0 * far * near * nf
        proj[3, 3] = 0.0
        return proj

    def create_view_matrix(self):
        """创建视图矩阵 - 修复版"""
        import numpy as np

        # 计算摄像机位置
        cam_x = self.renderer.camera_target[0] + self.renderer.camera_distance * math.sin(self.renderer.camera_angle_x) * math.cos(self.renderer.camera_angle_y)
        cam_y = self.renderer.camera_target[1] + self.renderer.camera_distance * math.sin(self.renderer.camera_angle_y)
        cam_z = self.renderer.camera_target[2] + self.renderer.camera_distance * math.cos(self.renderer.camera_angle_x) * math.cos(self.renderer.camera_angle_y)
        # 计算视图矩阵 (LookAt矩阵)
        eye = np.array([cam_x, cam_y, cam_z])
        target = np.array(self.renderer.camera_target)
        up = np.array([0.0, 1.0, 0.0])

        # 前向向量
        f = target - eye
        f = f / np.linalg.norm(f)

        # 右向量
        s = np.cross(f, up)
        s = s / np.linalg.norm(s)

        # 上向量
        u = np.cross(s, f)

        # 构造视图矩阵
        view = np.eye(4, dtype=np.float32)
        view[0, :3] = s
        view[1, :3] = u
        view[2, :3] = -f
        view[0, 3] = -np.dot(s, eye)
        view[1, 3] = -np.dot(u, eye)
        view[2, 3] = np.dot(f, eye)
        return view

    def screen_to_world(self, x, y, width, height, projection, view):
        """屏幕坐标转世界坐标 - 射线法（推荐）"""
        import numpy as np

        # 1. 构造射线（从相机出发，穿过屏幕像素）
        ndc_x = (2.0 * x / width) - 1.0
        ndc_y = 1.0 - (2.0 * y / height)

        # 射线起点（近裁剪面）
        near_point = np.array([ndc_x, ndc_y, -1.0, 1.0])
        # 射线方向点（远裁剪面）
        far_point = np.array([ndc_x, ndc_y, 1.0, 1.0])

        vp_matrix = projection @ view
        inv_vp = np.linalg.inv(vp_matrix)

        # 转换到世界空间
        near_world = (inv_vp @ near_point)
        far_world = (inv_vp @ far_point)
        near_world /= near_world[3]
        far_world /= far_world[3]

        ray_origin = near_world[:3]
        ray_dir = far_world[:3] - ray_origin
        ray_dir = ray_dir / np.linalg.norm(ray_dir)

        # 2. 有水时直接按鼠标像素处的线性深度反投影到世界点。
        #    注意 depth 是视图空间深度(-z)，不是射线参数 t：
        #    t = depth / dot(ray_dir, cam_forward)，否则点击会落偏。
        depth = self._get_depth_from_texture(x, y, width, height)
        if depth is not None and 0.0 < depth < 100.0:
            cam_pos = np.array(calculate_camera_position(
                self.renderer.camera_distance, self.renderer.camera_angle_x,
                self.renderer.camera_angle_y, self.renderer.camera_target),
                dtype=np.float64)
            cam_fwd = np.asarray(self.renderer.camera_target, dtype=np.float64) - cam_pos
            cam_fwd /= (np.linalg.norm(cam_fwd) + 1e-12)
            denom = float(np.dot(ray_dir, cam_fwd))
            if denom > 1e-6:
                return ray_origin + ray_dir * (depth / denom)

        # 3. 空场/没点在水面上：射线与容器内部求交。
        #    旧逻辑回退成"沿射线走 10 m"，射线早已飞出容器，
        #    所有点击都被 clip 到同一圈边缘高度 —— 这就是
        #    "永远是一个平面"的另一半原因。
        hit = self._ray_box_intersection(
            ray_origin, ray_dir,
            np.asarray(self.mesh_system.boundary_min, dtype=np.float64),
            np.asarray(self.mesh_system.boundary_max, dtype=np.float64))
        if hit is not None:
            return hit

        # 4. 极端视角下射线不与容器相交：退到地板平面
        if abs(ray_dir[1]) > 1e-6:
            t = (self.mesh_system.boundary_min[1] - ray_origin[1]) / ray_dir[1]
            if t > 0.0:
                return ray_origin + ray_dir * t
        return ray_origin + ray_dir * 4.0

    def _ray_box_intersection(self, origin, direction, bmin, bmax):
        """射线 × 轴对齐盒：返回射线进入盒内那一点（无交返回 None）。"""
        import numpy as np
        inv = np.where(np.abs(direction) < 1e-9, 1e9, 1.0 / direction)
        t0 = (bmin - origin) * inv
        t1 = (bmax - origin) * inv
        t_near = np.max(np.minimum(t0, t1))
        t_far = np.min(np.maximum(t0, t1))
        if t_far < max(t_near, 0.0):
            return None
        t = t_near if t_near > 0.0 else t_far
        return origin + direction * t

    def _get_depth_from_texture(self, x, y, width, height):
        """从深度纹理获取指定像素的深度值"""
        try:
            # 确保渲染器已启用深度暴露，并请求本帧回读一次深度
            if not hasattr(self.renderer, 'expose_depth_buffer') or not self.renderer.expose_depth_buffer:
                self.renderer.enable_depth_exposure(format='numpy')
                print("已启用深度缓冲暴露")
            self.renderer.request_depth_exposure()

            # 获取最近一次暴露的深度数据
            depth_data = self.renderer.get_exposed_depth_data()
            if depth_data and 'data' in depth_data:
                depth_array = depth_data['data']
                # 转换屏幕坐标到纹理坐标
                tex_x = int(x)
                tex_y = int(y)
                # 边界检查
                if (0 <= tex_x < depth_array.shape[1] and 
                    0 <= tex_y < depth_array.shape[0]):
                    depth_value = depth_array[tex_y, tex_x]
                    # 只返回有效的深度值（排除背景）
                    if depth_value > 0:
                        return depth_value

            return None
        except Exception as e:
            print(f"获取深度值失败: {e}")
            return None

    def set_particle_count(self, n):
        """左侧面板"每次生成粒子数"的值（主线程内读写）。"""
        self.particles_per_click = max(1, int(n))

    def add_fluid_particles(self, position, fluid_type):
        """把"在世界坐标 position 生成一批 fluid_type 粒子"投递给 worker 线程。

        【竞态修复】以前这里直接在鼠标事件（主线程）里调
        mesh_system.add_particles() + seed_particle_chemistry()。
        物理步/化学步跑在 worker 线程，两边无锁读写同一个 MeshSystem：
        _update_particle_mapping 先读 ids(n)、再读 positions 时，
        中间落进主线程一批 8 个粒子 → ids/positions 长度不一致，
        守卫抛错后整场仿真停摆（交接文档第 4 节，中性水约 1/3 概率）。

        现在本方法只做参数校验 + 发请求；真正的 add/seed 在
        SimulationWorker.add_particles_request() 里执行 —— 它由
        worker 线程的排队事件调用，天然与物理/化学步串行。
        决策 D3（先加后播种、按引擎稳定 id）在 worker 侧保持不变。
        """
        if not hasattr(self, 'mesh_system') or self.mesh_system is None:
            raise RuntimeError("网格系统未初始化，无法添加粒子")
        if int(fluid_type) not in WATER_COMPOSITIONS:
            raise RuntimeError(
                f"未知的流体类型: {fluid_type!r}（合法值 "
                f"{sorted(WATER_COMPOSITIONS)}，"
                "见 phreeqc_config.WATER_COMPOSITIONS）")

        count = int(self.particles_per_click)
        if count < 1:
            raise RuntimeError(f"每次生成数量必须 >= 1（收到 {count}）")

        pos = np.asarray(position, dtype=np.float32).copy()
        if np.any(np.isnan(pos)) or np.any(np.isinf(pos)):
            raise RuntimeError("粒子位置包含 NaN/Inf")

        print(f"投递粒子生成请求: 位置={pos.tolist()} 类型={fluid_type} "
              f"数量={count}")
        self.particles_requested.emit(pos, int(fluid_type), count)
        self.update()

# 【修复 b1/b4/b5/c3 + 决策 D6/D7】本类原先还带着三个方法：
#   _initialize_neutral_water_chemistry / _initialize_acidic_chemistry
#   _initialize_alkaline_chemistry
# 三份互相拷贝的实现各自硬写一张表，键是"物种名"
#   {'H+':1.006e-07, 'OH-':1.006e-07, 'H':1.433e-25, 'O':0, 'Charge':0.0}
# 而 PhreeqcRM 的真实组分名是 H/O/Charge/Cl/Na（rm.GetComponents() 实测）：
#   - 'H+'/'OH-'/'Cl-'/'Na+' 四个键永远查不中 -> .get(name, 1e-6) 兜底
#   - 'H' 被写成 1.433e-25（全仓库无出处），'O' 被写成 0
# 结果喂给 RunCells 的浓度里没有水，PHREEQC 报
#   "Oxygen Mass of oxygen has not converged" 后进程 exit(127)。
# 而且它们用 start_pid=end_pid 之前的"行号"当粒子号，还带
#   if pid < len(...):  # 越界就静默跳过
# 的假成功分支。现在唯一入口是
#   CoupledSimulation.seed_particle_chemistry(ids, fluid_type)
# 数值表统一在 phreeqc_config.WATER_COMPOSITIONS。
