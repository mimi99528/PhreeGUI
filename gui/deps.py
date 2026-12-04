"""项目内部模块的"可选导入"集中处（原来散在主文件的四段 try/except）。

主文件以前有四段几乎一样的保护导入（网格系统 / 耦合仿真 / 容器预设 /
phreeqc_config），把它们抽到这里只有一个理由：**主窗口和 worker 需要同同一批
名字和同一条降级规则**。两边各抄一遍，就会出现"一边降级过、另一边 NameError"
这种没法复现的分歧。

行为差别只有一处，而且是为了拆分才加的：以前某段导入失败时，那段 try 里的名字
（例如 `CoupledSimulation`）在主文件命名空间里**根本不存在**，用到就 NameError；
现在它们在降级时是 `None`，用到是 AttributeError。两条路都是"当场炸给你看"，
不会静默走偏，而且只有"该模块装不上"这一种情况才会走到这里
（`COUPLED_SIM_AVAILABLE` / `MODULAR_MESH_AVAILABLE` 这两个开关本来就在拦）。
"""

# 网格系统与 3D 渲染
try:
    from modular_mesh_system.core.mesh_factory import create_mesh_system
    from modular_mesh_system.renderer.opengl_renderer import OpenGLRenderer
    from modular_mesh_system.utils.config import CONFIG
    from modular_mesh_system.utils.helpers import calculate_camera_position
    # 3D 控件本体在 gui/opengl_widget.py（从主文件的方法内嵌套类原样搬过去的）。
    from gui.opengl_widget import QOpenGLWrapper
    MODULAR_MESH_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入模块化网格系统: {e}")
    create_mesh_system = None
    OpenGLRenderer = None
    CONFIG = None
    calculate_camera_position = None
    QOpenGLWrapper = None
    MODULAR_MESH_AVAILABLE = False

# 化学-物理耦合层
try:
    from coupled_simulation import (
        CoupledSimulation, Particle, GAS_MOLAR_VOLUME_L,
        CHEM_STEP_RATIO, DEFAULT_CHEM_DT)
    COUPLED_SIM_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入耦合仿真模块: {e}")
    CoupledSimulation = None
    Particle = None
    GAS_MOLAR_VOLUME_L = None
    CHEM_STEP_RATIO = None
    DEFAULT_CHEM_DT = None
    COUPLED_SIM_AVAILABLE = False

# 容器耐压预设
try:
    from vessel_model import VESSEL_PRESETS
except ImportError as e:
    print(f"警告: 无法导入容器预设: {e}")
    VESSEL_PRESETS = {}

# 化学配置（液体类型名、默认水组成、浓度上下界、要显示的输出组分）
try:
    from phreeqc_config import (
        FLUID_TYPE_NAMES, WATER_COMPOSITIONS, liquid_molarity_bounds,
        selected_output_species)
except ImportError as e:
    print(f"警告: 无法导入 phreeqc_config: {e}")
    FLUID_TYPE_NAMES = {1: "水", 2: "盐酸 (HCl)", 3: "氢氧化钠溶液 (NaOH)"}
    WATER_COMPOSITIONS = {1: None, 2: None, 3: None}
    liquid_molarity_bounds = None

    def selected_output_species(headings):
        return [h[2:h.index("(")] for h in headings
                if str(h).startswith("m_") and "(mol/kgw)" in str(h)]
