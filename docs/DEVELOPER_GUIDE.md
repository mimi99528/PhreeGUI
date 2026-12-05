# 开发者文档：模块地图与接口

**对齐版本**：`master` @ `49db0a6`（2026-12-05 实测）。文中所有行数、测试条数、参数值都是当场跑出来的，不是估的；怎么跑、怎么重新核对见 §2 与 §10。
**该读哪份**：动手前先读这份（现在有什么、接口长什么样）；要改"重置/撤销/删除的语义"再读 [REVIEW_FIX_DESIGN_2026-12-03.md](REVIEW_FIX_DESIGN_2026-12-03.md)（那是裁决与契约，不是地图）。

---

## 1. 30 秒看懂整个程序

```
鼠标点击 / 滑块
   │  主线程（Qt GUI）
   ▼
CoupledSimulationMainWindow          coupled_chemistry_physics_gui.py
   │  ├─ 控件真源在这里（界面才是设置的唯一入口）
   │  ├─ 22 个 worker_*_requested 信号 ──┐ 全部显式 QueuedConnection
   │  └─ render_timer 60 fps 只管 repaint │
   ▼                                      ▼
QOpenGLWrapper  gui/opengl_widget.py   SimulationWorker   gui/simulation_worker.py
   （只投递世界坐标，不改任何状态）        │  仿真线程（QThread + QTimer 驱动）
                                          ▼
                                   CoupledSimulation   coupled_simulation.py
                                      │  一帧的次序（见 §5 的"一帧的次序"）：
                                      │  物理步 → 映射/播种 → 分解 → 气体输运
                                      │  → 气-气化合 → 火 → 燃烧 → 温度场
                                      │  → 每 3 帧一次 RunCells(PHREEQC)
                                      ├─ 现象模型：combustion / fire / thermal_model /
                                      │   vessel_model / phase_transitions / gas_transport /
                                      │   gas_combination / oxidizer_ledger / reaction_kinetics
                                      ├─ 化学引擎：phreeqc_config（PhreeqcRM 唯一入口）
                                      └─ 物理后端：modular_mesh_system（Taichi 或 SPlisHSPlasH）
                                          │
   ◄── simulation_updated / *_updated 信号（dict + ndarray）──┘
```

一句话的分工：**界面拥有设置，worker 拥有节拍，coupled_simulation 拥有状态，模型模块只做算术，PhreeqcRM 只有一个实例。** 任何新代码若打破了这五条中的任何一条，就是在制造第二个真源。

---

## 2. 怎么跑、怎么自检

| 事 | 命令 | 备注 |
|---|---|---|
| 启动 GUI | `./.venv/Scripts/python.exe run_modular_system.py` | `--mode {mesh,coupled}`（默认 `coupled` = 耦合窗口；`mesh` 走 `modular_mesh_system.gui.main_window`）、`--scene <场景名>`（按名字在 `scenario_combo` 里找）。`launch_coupled_simulation.py` 是用 `subprocess` 直起耦合窗口的包装脚本，`coupled_chemistry_physics_gui.py` 自己也能直接跑 |
| **一键自检（改完必跑）** | `./.venv/Scripts/python.exe scripts/verify.py` | 三件套：import 自检 → 全量 pytest → headless 真机 60 帧冒烟。实测 2026-12-05：`ALL PASS`，`403 passed, 2 warnings, 22 subtests passed` |
| 只跑测试 | `PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen ./.venv/Scripts/python.exe -m pytest -o addopts= -q` | `pytest.ini` 已经把 `addopts=-q` 与 `norecursedirs` 配好，`-o addopts=` 是为了不被缓存参数干扰 |
| 跳过慢用例 | `pytest -m "not slow"` | `slow` = 需要真 Taichi / 真 PhreeqcRM 的集成用例，是唯一能证明"化学真的算了"的证据 |

**环境纪律**（本机实测，别绕）：必须用项目 `.venv`（Git Bash 里的 `python` 是商店存根，会静默退出码 49）；`PYTHONIOENCODING=utf-8` 否则中文输出撞 GBK；跑 GUI 相关测试要 `QT_QPA_PLATFORM=offscreen`；**整机 GUI 验收（`test_reset_acceptance.py`）必须子进程隔离**——每个进程只能有一条 PhreeqcRM 初始化路径；不要把退出码敏感的命令管道给 `grep`，先重定向到文件再读。

环境变量开关（都在 `modular_mesh_system/utils/config.py` 与 `coupled_simulation.py` 里读）：
`PHREEGUI_PHYSICS_BACKEND`（默认 `taichi`，可换 `cpu`/SPlisHSPlasH）、`PHREEGUI_TAICHI_ARCH`（默认 `cuda`）、`PHREEGUI_LOG_LEVEL`（默认 `INFO`）、`PHREEGUI_CONSERVATION_AUDIT`（默认关；`1` = 每个收敛的化学步做一次元素守恒对账）、`PHREEGUI_CONSERVATION_AUDIT_RTOL`（对账相对容差，默认 `0.01`）。

---

## 3. 目录地图

| 路径 | 行数 | 层 | 用途 |
|---|---|---|---|
| `coupled_chemistry_physics_gui.py` | 1938 | 界面 | 主窗口：装配、槽、按钮状态机、重置协议、信号表 |
| `gui/simulation_worker.py` | 2294 | 界面/引擎交界 | 仿真线程：节拍、投放、气泡与固体颗粒、设置镜像、发数据信号 |
| `gui/opengl_widget.py` | 502 | 界面 | 3D 视口 Qt 控件：相机、鼠标命中、只投递坐标 |
| `gui/panels/*.py` | 1080（6 个模块；`__init__.py` 另 6 行） | 界面 | 各页签的控件构造（`build_xxx(window)`），不拥有状态 |
| `gui/widgets/*.py` | 2 个模块 217 | 界面 | 热力图控件 `ChemistryVisualizationWidget`、`MolaritySpinBox` |
| `gui/deps.py` | 68 | 界面 | 可选导入 + 降级规则集中处（导不进来就给 `None` + 标志位） |
| `coupled_simulation.py` | 5048 | 引擎 | 耦合内核：粒子↔单元映射、单元库存、一帧的次序、RunCells |
| `phreeqc_config.py` | 1046 | 化学接口 | PhreeqcRM 的创建/库加载/组分名/相块构造/映射护栏 |
| `combustion.py` | 698 | 模型 | 燃料登记、点火线、烧速（含温度增益与接触下限）、热解、爆燃判定 |
| `fire.py` | 675 | 模型 | 火头：火花、延烧、熄灭、焰色合成 |
| `substances.py` | 831 | 数据 | 物质库（固/液/气/工具）+ 到 PHREEQC 的相名/组分/动力学映射 |
| `docs/substance_library.yaml` + `docs/load_substance_library.py` | 33 种 / 1036 | 数据 | 物质参数的**运行时单一真源** + 校验与回填器 |
| `phase_transitions.py` | 493 | 模型 | 固相热分解、H₂O₂ 催化分解、溶解气析出、挥发、升华 |
| `reaction_kinetics.py` | 539 | 模型 | 溶解/析出/成核/气液传质的速率积分（等效球群） |
| `gas_transport.py` | 399 | 模型 | 单元间气体扩散、通大气弛豫、局域可用氧 |
| `thermal_model.py` | 379 | 模型 | 单元温度场：加热、导热、散热、沸腾潜热 |
| `vessel_model.py` | 262 | 模型 | 开口/密封容器、0D 顶空压力、耐压与爆裂 |
| `oxidizer_ledger.py` | 198 | 模型 | 固体氧化剂的化合氧账本（供多少、供完剩什么、按什么顺序被还原） |
| `gas_combination.py` | 185 | 模型 | 气-气化合（H₂+Cl₂、NH₃+HCl 白烟） |
| `conservation_audit.py` | 393 | 门禁/观察 | 元素守恒审计：基线 + 投放 − 排出 对比各库存实际量，只读不改状态，见 §6.6 |
| `utils.py` | 262 | 化学接口 | 老一代独立 PhreeqcRM 脚本；耦合路径只用它的 `build_consecutive_mapping` |
| `modular_mesh_system/` | — | 物理后端 | 两后端 + 渲染器 + 配置，见 §6.5 |
| `scripts/verify.py` | 163 | 门禁 | 上面那三件套 |
| `test_*.py`（根目录 17 个） | — | 测试 | 见 §8 |
| `phreeqc.dat` / `phreeqc_merged.dat` | — | 数据 | **运行时只用 `phreeqc_merged.dat`**（裁决 6）；`find_phreeqc_database()` 实测返回它 |

---

## 4. 界面层

### 4.1 `coupled_chemistry_physics_gui.py`（主窗口）

**用途**：唯一持有控件的地方，也是"用户设置"的真源。装配仿真线程、连接全部信号、派生按钮可点性、执行重置协议。

**关键对象**
- `class UiState(Enum)`：`NOT_READY / EMPTY / RUNNING / PAUSED / STOPPED / RESETTING`。
- `class ChemicalScenario` dataclass：场景（名称、初始条件、允许液体白名单 `fluid_types`、默认分布指标 `field_kind`）。
- `class CoupledSimulationMainWindow(QMainWindow)`。
- `main()`：先 `docs.load_substance_library.apply_at_startup()`（**必须排在化学系统建立之前**，YAML 里的相名决定 SELECTED_OUTPUT 列），再设 QSurfaceFormat（3.3 core），再起窗口。

**22 个下行信号**（界面 → worker，**全部显式 `Qt.QueuedConnection`**）：
`worker_start_requested()`、`worker_pause_requested()`、`worker_stop_requested()`、`worker_reset_requested()`、`worker_settings_baseline_requested()`、`worker_speed_requested(float)`、`worker_substeps_requested(int)`、`worker_kinetics_scale_requested(float)`、`worker_chem_ratio_requested(int)`、`worker_chem_dt_requested(float)`、`worker_chem_real_time_requested(bool)`、`worker_liquid_concentration_requested(int, float)`、`worker_grain_radius_requested(float)`、`worker_heater_requested(float, float, bool)`、`worker_vessel_requested(str, str)`、`worker_combustion_requested(bool, float)`、`worker_fire_requested(bool, float, float, float)`、`worker_field_kind_requested(str)`、`worker_field_amount_requested(bool)`、`worker_particle_field_requested(str)`、`worker_particle_scale_requested(bool)`、`worker_cleanup_requested()`（这条是 `BlockingQueuedConnection`，因为要等定时器真的停掉再退线程）。

**必须留在这个文件里的东西**（拆分时明确没搬，别再搬）：全部 `on_*` 槽、`_capture_control_settings()` / `_restore_device_controls()` / `_resend_device_settings()`、`_set_ui_state()` + `_apply_ui_state()`（按钮可点性**只在这一个函数里派生**）、`setup_simulation_thread()`（信号表本体）、`UiState`、`TEMPERATURE_FIELD_RANGE_C`、`RESET_ACK_TIMEOUT_MS = 8000`。

**改它时的坑**
- 面板已搬出去，但**控件仍挂在主窗口身上**，主文件里的 `create_control_tab()` 等只是可 `patch.object` 的一行委托。测试就在 patch 这些方法名（`test_gui_worker_settings.py:242/244`），改成别名赋值会让测试静默假绿。
- `initialize_chemistry_system()` 失败**必须上抛**（决策 D4）。以前只记一条 error 就继续，用户以为在跑化学耦合，实际一层没算，且半初始化的 `rm` 上读浓度会 exit 139 段错误。
- 重置：只发 `worker_reset_requested`，界面**等 ack 才归零**（`on_reset_completed`），8 s 看门狗兜"ack 永远没回来"。运行/暂停中重置前先 `_confirm_reset_while_running()`。

### 4.2 `gui/simulation_worker.py`

**用途**：跑在仿真线程上的步进循环 + 一切会改引擎状态的入口（投放、气泡、固体沉降）。它是"界面线程之外唯一能碰物理/化学状态的对象"。

**构造契约**：`SimulationWorker(mesh_system=None, rm_provider=None)`。`mesh_system` 构造期就有；`rm` 要等主窗口 `initialize_chemistry_system()` 才存在，所以注入的是**可调用对象**（每次用时重新问一次，避免缓存出一个过期的 `None`）。缺物理后端由 `_require_mesh(doing)` 当场报"网格系统未初始化…"。

**15 个上行信号**（worker → 界面）：`simulation_updated(dict)`、`concentration_updated(ndarray)`、`field_metadata_updated(str, bool)`、`ph_data_updated(ndarray)`、`particle_field_updated(str, ndarray)`、`particle_flame_updated(ndarray, ndarray)`、`inventory_updated(dict)`、`error_occurred(str)`、`experiment_failed(str)`、`simulation_initialized(bool)`、`particles_updated(ndarray)`、`static_solids_updated(ndarray×4)`、`gas_bubbles_updated(ndarray×2)`、`status_message(str)`、`reset_completed(bool, str)`。

**可排队调用的槽**：`start_simulation / pause_simulation / stop_simulation / reset_all / cleanup`；设置类 `set_speed / set_physics_substeps / set_kinetics_time_scale / set_chem_step_ratio / set_chem_dt / set_chem_real_time / set_liquid_molarity / set_solid_grain_radius / set_heater / set_vessel / set_combustion / set_fire / set_field_kind / set_field_amount / set_particle_field / set_particle_log_scale / capture_default_settings`；投放类 `add_particles_request(position, fluid_type, count)`、`place_substance_request(position, key, moles)`。
`SETTING_FIELDS` 这份元组是"哪些算设备设置"的唯一名单（重置基线与恢复都读它），加新设置**必须同时加进它**。

**节拍**：`physics_substeps` 默认 3、夹在 1..8；`simulation_timer` 间隔 = `frame_delay * 1000 / speed_factor`。名义物理步长取后端的 `solver.dt`（会被 CFL 夹小），化学时钟用**真走过的 dt**，不用名义值。

**坑**：`cleanup()` 必须在 worker 所属线程执行（所以主窗口用 `BlockingQueuedConnection`）；`initialization_timer` 也只能在本对象所属线程里创建（`_start_initialization_timer` 由 `QThread.started` 触发）。日志前缀是 `gui.simulation_worker`（拆分后变的，翻旧日志的人会撞上）。

### 4.3 `gui/opengl_widget.py`

`QOpenGLWrapper(QOpenGLWidget)`，`__init__(renderer, mesh_system)`。三个信号是它的全部对外面：`particles_requested(object, int, int)`、`substance_requested(object, str, float)`、`substance_key_changed(str)`。前两个连到 worker（Queued），第三个连主窗口（同线程）。
规矩：**鼠标事件只算世界坐标然后发信号**，绝不在这里加/删粒子（早期竞态就是在这里直接 `add_particles` 造成的）。`set_fluid_types()` 限场景液体白名单，`set_particle_count()` 是"每次生成几个粒子"。

### 4.4 `gui/panels/*.py` 与 `gui/widgets/*.py`

面板模块只有一个形状：`def build_xxx(window) -> QWidget`，把控件挂到 `window.<名字>`，**不返回值之外的状态**。

| 模块 | 出口 | 造出的关键控件 |
|---|---|---|
| `left_panel.py` | `build_left_panel(window)`、`build_scenario_tab(window)` | 左侧页签容器、场景选择、日志框 |
| `control_tab.py` | `build_control_tab(window)` | `start_btn/pause_btn/stop_btn/reset_btn`、速度、粒子数、加热器、容器、燃烧/点火、火焰参数 |
| `chemistry_tab.py` | `build_chemistry_tab(window)` | 动力学倍率、化学步长、化学实时开关、化学日志 |
| `monitoring_tab.py` | `build_monitoring_tab(window)` | 分布图指标/模式、粒子场、投放记录表头 |
| `right_panel.py` | `build_right_panel(window)`、`build_placeholder_panel(window)` | `mesh_system`、`renderer`、`opengl_renderer`、`opengl_widget`（导不进来时走占位面板） |
| `substance_dock.py` | `build_substance_dock(window)`、`build_concentration_group(window)`，常量 `SUBSTANCE_PHASE_TABS` | 物质列表、克/摩尔输入、浓度对数滑块 |
| `widgets/concentration_viz.py` | `ChemistryVisualizationWidget` | `update_concentration_data(data)`、`set_field_label(name, value_range)`、`clear()` |
| `widgets/molarity_spinbox.py` | `MolaritySpinBox` | 有效数字显示的浓度输入框 |

**硬规矩**：面板/控件模块**不得 import 主模块**（会成 import 环，守卫测试用 AST 扫这条）。`ChemistryVisualizationWidget` 在主文件继续 re-export，因为测试按 `gui.ChemistryVisualizationWidget` 取它。

### 4.5 `gui/deps.py`

把"可选导入 + 失败降级"集中成一处：`MODULAR_MESH_AVAILABLE`、`COUPLED_SIM_AVAILABLE`、`PHREEQC_AVAILABLE` 之类标志 + `create_mesh_system` / `OpenGLRenderer` / `QOpenGLWrapper` / `CoupledSimulation` / `VESSEL_PRESETS` / `WATER_COMPOSITIONS` / `liquid_molarity_bounds` / `selected_output_species` / `CONFIG` / `CHEM_STEP_RATIO` / `DEFAULT_CHEM_DT`。
一个明确的行为差异：某段导不进来时，那些名字现在是 `None`（以前是"主模块里根本没有这个名字"，访问即 `NameError`）。只在降级路径可见。

---

## 5. 耦合内核 `coupled_simulation.py`

**用途**：唯一持有"仿真状态"的地方。粒子↔化学单元映射、单元级固相/气相/孔隙薄层库存、一帧里各现象的调用次序、RunCells 的调用与广播。

**主要类**
- `CoupledSimulation(mesh_system=None, phreeqc_rm=None, domain_min=None, domain_max=None, chem_step_ratio=CHEM_STEP_RATIO, chem_grid_dim=CHEM_GRID_DIM, particle_volume=…, chem_dt=DEFAULT_CHEM_DT, chem_diffusion_m2_s=1e-5)`
- `ChemicalField`：粒子→单元登记（`assign_particles_bulk(ids, cell_ids)`、`cell_counts()`）。
- `Particle` dataclass：`pid / position / velocity / solution / cell_id`。

**常量口径**（改之前先想清楚影响谁）：`CHEM_GRID_DIM = 10`（→ 1000 个化学单元，主窗口因此用 `nx=ny=nz=10` 建 rm）、`CHEM_STEP_RATIO = 3`、`DEFAULT_CHEM_DT = 0.067`、`CHEM_MAX_RETRIES = 3`（RunCells 不收敛时 dt 自动减半重试次数）、`GAS_MOLAR_VOLUME_L = 24.465`。

**一帧的次序（`step()`，顺序是语义的一部分，不要重排）**
1. 已判失败（容器爆裂/爆燃）→ 直接返回失败状态，不再推进。
2. 物理步 `mesh_system.step_simulation()`，并从 `solver.dt` 取**真实** dt。
3. `_update_particle_mapping()` + `_initialize_new_particles()`（按"稳定 id + 已播种掩码"识别漏播种的粒子，**不再用粒子数增量**）。
4. `_step_decompositions` → `_step_gas_transport` → `_step_gas_combinations` → `_step_fire` → `_step_combustion` → `_step_thermal(heat_source_w=燃烧+氧化剂+分解+H₂O₂+化合+升华)` → `_push_particle_temperatures()`。
5. 一致性护栏：有活跃粒子没播种 → **抛错**（决策 D4，不静默补零）。
6. 每 `chem_step_ratio` 帧：`_aggregate_cell_concentrations()` → `_arm_real_time_chem_step()`（**最后一刻**才取化学 dt，聚合耗掉的上百毫秒也算间隔）→ `_run_chemical_step()` → 成功后才 `_broadcast_to_particles()` 并累计化学时间。

**对外读接口**（GUI 只通过这些拿数据）：`stats`（`step()` 返回的大 dict，初始化时就有 **40 个字段**：帧号、`chemical_step`、`chem_time`、温度均值/峰值、`vessel_pressure_bar`、`burning_particles/cells`、`observations`、`experiment_failed`、`failure_reason`…，化学步帧还会补 `chem_dt_used`）、`get_particle_ph()`、`get_particle_field(kind)`、`get_2d_field(kind, amount)`、`get_2d_temperature()`、`get_cell_concentrations()`、`get_beaker_inventory()`、`get_available_species()`、`get_particle_flame_rgb()`、`get_solid_flame_rgb(cells, keys)`。

**写接口**（worker 调）：`place_solid(phase_name, cell_moles, cell_grains=None, substance_key=None)`、`place_gas(cell_gas_moles)`、`seed_particle_chemistry(particle_ids, fluid_type, molarity=None)`（**全仓唯一的"给新粒子设初始水化学"入口**）、`set_gas_transfer_areas()`、`set_heater/set_vessel/set_combustion/set_fire/set_kinetics_time_scale`、`relocate_gas_inventory/vent_gas/relocate_solid_inventory`、`spark_at(position_units)`、`reset_state()`（回到"刚 initialize 完、未投放"）、`reset_chem_clock()`、`initialize()`。

**改它时的坑**
- `_significant_cells_mask()` 是"本步交给 PHREEQC 的单元"的**唯一判据**，日志和退化路径都得引用它，别处再写一遍就出现两套真值（历史上"-1 占位符"那套导致每帧谎报 1000/1000）。
- `stats["chemical_step"]` 必须反映 RunCells **真的收敛了**（`_chem_step_executed`），不能"调用了就算"。
- `reset_state()` 里对 PhreeqcRM 的库存清理有严格次序，见 §7.3。

---

## 6. 模型与数据模块（每个的用途 + 对外接口）

### 6.1 `phreeqc_config.py` — PhreeqcRM 的唯一入口
- **单一真源库**：`find_phreeqc_database()` 实测返回 `D:\PythonProject\PhreeGUI\phreeqc_merged.dat`（`REPO_MERGED_DATABASE_PATH`）；`REPO_DATABASE_PATH`（`phreeqc.dat`）只是历史/测试用。换库需要用户明确签核。
- **实例台账**：`rm_creation_ledger()` 给出本进程历次 `(where, nxyz, nthreads)`，`live_rm_count()` 给当前存活实例数——用来钉死"一个进程只有一条化学初始化路径"。`DEFAULT_NTHREADS = 4`（**注意 `.venv` 里的 PhreeqcRM 是仓库外打过线程补丁的构建；换回 PyPI 原版必须改回 1**）。
- **护栏**：`mark_rm_mapped(rm, where)` / `require_rm_mapped(rm, where)`——`CreateMapping` 之前读写浓度会段错误，所以任何读写前都要问一句。
- **组分名唯一入口**：`require_components(rm)`，拿不到就硬失败，绝不返回猜出来的列表。
- **输入块构造**：`build_equilibrium_phases_block_input(block_index, phase_amounts)`、`build_gas_phase_input(block_index, volume_l, comp_moles)`、`build_component_major_concentrations(comp_names, n_cells)`（**component-major 一维布局**）、`initial_equilibrium_block_count()` / `initial_gas_block_count()`（按需注册时预留的块号数）。
- **液体**：`WATER_COMPOSITIONS`、`FLUID_TYPE_NAMES`、`liquid_molarity_bounds(fluid_type) -> (默认, 上限, 元素计量表)`、`liquid_composition(fluid_type, molarity=None)`。
- **SELECTED_OUTPUT**：`selected_output_species(headings)` 从标题里取**实际注册成功**的 `-molalities` 物种（不是愿望清单）。
- 一站式：`create_fully_initialized_phreeqcrm(nx=…, ny=…, nz=…, nthreads=…)`（失败即上抛）。

### 6.2 `substances.py` — 物质到 PHREEQC 的映射表
`Substance` dataclass（`key/name/formula/phase/molar_mass/capability/phase_name/phase_reaction/log_k/fluid_type/gas_components/unsupported_reason`）+ 四张表 `SOLID_SUBSTANCES / LIQUID_SUBSTANCES / GAS_SUBSTANCES / TOOL_SUBSTANCES`（合成 `ALL_SUBSTANCES`）。
出口：`substance_by_key()`、`substances_by_phase()`、`moles_from_grams()` / `grams_from_moles()`、`custom_phase_definitions()`（自定义相的 `PHASES` 块文本）、`all_solid_phase_names()` / `all_gas_component_names()`（喂 SELECTED_OUTPUT）、`solid_substance_for_phase()`、`solid_kinetics(key)`（未登记就**硬失败**）、`aqueous_elements(key)` / `aqueous_elements_for_phase()`（溶解 1 mol 进液相的元素计量）、`formula_elements(formula)`（支持括号与结晶水）、`COLOUR_REACTIONS`（显色判据）。
`capability` 四档 `exact/solubility/derived/unsupported` 是给 UI 的诚实标签，别为了"看起来能算"把它拔高。

### 6.3 `docs/substance_library.yaml` + `docs/load_substance_library.py` — 参数真源与回填器
YAML 顶层：`version`、`defaults`(2)、`gas_combinations`(2)、`substances`(**33 种**)。
`load_library(path=None) -> (写入统计, 校验错误)`；`apply_at_startup()` 幂等，由 `main()` 在建化学系统**之前**调用；`build_backfill()` 只构造覆盖项不写全局，`apply_backfill(plan, dry_run=…)` 才落到 `substances` / `phase_transitions` / `combustion` / `oxidizer_ledger` / `gas_combination` 的全局字典（`dataclasses.replace` 保留未提供字段）。
**含义**：改物质参数改 YAML，不改 py 里的字面量——py 里的表只是 YAML 缺席时的兜底。加字段时要同时改 `validate_record()`（否则新字段被忽略）和 `load_substance_library.py` 里的转发表（这次燃速的 `burn_arrhenius_ea_j_mol` / `contact_burn_rate_per_s` 就是这么接上的）。

### 6.4 现象模型一览

| 模块 | 主要出口 | 契约要点 |
|---|---|---|
| `thermal_model.py` | `ThermalField(n_cells_per_dim=10, domain_size, ambient_c, max_temperature_c=2000)`：`set_heater(power_w, region_fraction, enabled)`、`step(dt, water_kg, solid_kg, pressure_bar, a_water, heat_source_w)`、`evaporation_fraction()`、`particle_temperatures(cell_ids)`、`reset()`；`saturation_pressure_bar(t_c)`、`boiling_point_c(p, a_water)` | **两个温度上限是刻意的**：`MAX_TEMPERATURE_C=2000`（物理）与 `CHEM_MAX_TEMPERATURE_C=300`（送进 PHREEQC 前先截）。没有网格加密（10³、纯传导）——燃烧格几秒内顶到 2000 是过冲，不是滞后 |
| `vessel_model.py` | `VesselModel(mode='open', preset='glass_jar', headspace_l=None)`：`add_gas/consume_oxygen/consume_gas/add_vapor/pressure_bar/update/reset`；`VESSEL_PRESETS` | 开口容器空气无限、不记账；`update()` 超压置 `burst`，耦合层据此报 `experiment_failed` |
| `combustion.py` | `FuelSpec`（含 `burn_arrhenius_ea_j_mol`、`contact_burn_rate_per_s`、`pyrolysis_*`、`flame_temp_c`）、`FUELS` + 四张反查表 + `rebuild_lookup_maps()`、`CombustionModel.step(dt, cell_temp_c, cell_fuel_moles, *, headspace_moles, vessel_open, available_oxygen_mol, burning_keys, cell_o2) -> CombustionStepResult`、`temperature_gain(ea, T_c, ref_c)`、`effective_ignition_c(fuel, threshold_c)` | 烧速 = `moles·(1−exp(−rate_k·dt))`，`rate_k = 常数 × temperature_gain(Ea, T, 点火线)`，预混单元再取 `contact_burn_rate_per_s` 为**下限**（那个值是混合物自身火焰温度下测的）。冷端钳 `max(1.0,…)`：不加钳会把锋面拖慢（实测 28 s → 64 s）。**记账约定：正数 = 放热**（KNO₃ 的 `heat_j_mol = −312800` 是吸热） |
| `oxidizer_ledger.py` | `OxidizerSpec`、`OXIDIZERS`、`register(...)`、`spec_for_phase`、`is_oxidizer`、`phases()`、`available_o2(inventories)`、`withdraw(o2_moles, inventories) -> OxygenWithdrawal` | 每个氧化剂有 A（自分解口径）与 B（燃料环境下的还原终点口径）两说，账本按燃料情境选（KNO₃ 用 B：1.25 mol O₂/mol，残渣 K₂O 0.5）。`contact_rank` 决定"谁先被还原" |
| `gas_transport.py` | `GasFilmModel(n_cells, n_per_dim, cell_edges_m)`：`add/moles_of/total_moles/clear_cell/gas_volume_l/take_oxygen/oxygen_state/step(dt, water_l, exposed, temp_c, vent_sink, atmosphere_open)`；`CellOxygen(moles, mole_fraction, solid_o2_moles)`；`oxygen_rate_factor(x)`、`thermal_draft_factor(T)`、`atmospheric_o2_moles()` | 缺氧折减是**纯线性**（空气=1.0、绝氧=0.0）；`AIR_O2_FRACTION=0.2095`；`exposed` 由耦合层从顶往下扫水封算出来 |
| `gas_combination.py` | `CombinationSpec`、`COMBINATIONS`、`register(key, **kw)`、`step_cell(moles_by_species, gas_volume_l, temp_c, dt) -> [CombinationResult]`、`may_react()`、`smoke_channels()` | `step_cell` **不改库存**，扣减由调用方做；`may_react()` 是给 1000 个空格准备的短路 |
| `fire.py` | `FireModel(enabled, spread_speed_m_s, reach_m, spark_radius_m)`：`spark(inputs, center_m)`、`step(inputs) -> FireStepResult`、`burning_mask(ids)`、`burning_keys_by_cell()`、`spark_flashes()`、`reset()`；颜色侧 `flame_rgb(fuel, T_c, emissions)`、`blackbody_rgb(T_k)`、`ion_weights()`、`FLAME_EMISSIONS` | 输入是 `FireInputs`（粒子 id/位置/单元/燃料 key/单元温度…）；火头按 `d/v` 预热进度延烧，找邻居用哈希分桶不是 O(N²)。`burning_keys` 决定"哪些单元无视温度直接烧" |
| `phase_transitions.py` | `DECOMPOSITIONS` + `decomposition_for()` / `decomposed_moles()`；`h2o2_decomposed_moles()` + `H2O2_CATALYST_POTENCY`；`henry_mol_l_atm()`、`co2_exsolution_moles()`；`VOLATILE_SPECS` + `volatile_transfer_moles()`、`hcl_partial_pressure_bar()`；`SUBLIMATION_SPECS` + `sublimation_transfer_moles()` | 湿/干两套 Arrhenius 参数（`SolidDecomposition.wet/dry`）；残渣没对应相时只计质量与热容（`RESIDUE_MOLAR_MASS_G`） |
| `reaction_kinetics.py` | `GrainState`（等效球群）、`grain_state_from_moles()`、`add_grains()`、`dissolution_rate()` / `integrate_dissolution()`、`precipitation_rate()` / `integrate_precipitation()`、`nucleation_state()`、`gas_liquid_transfer()`、`arrhenius_temperature_factor()`、`calcite_pwp_k()` | 四个模型常量 `mass_transfer / calcite_pwp / tst / inert`；积分显式、最多 16 子步、不会超过库存 |
| `utils.py` | 只有 `build_consecutive_mapping(n_cells, exclude_mask)` 还在耦合路径上（SWIG 的稀疏映射索引） | 其余是这个模块早期独立跑 PhreeqcRM 时的脚本（自带 `NTHREADS=8` 与自己的库路径列表），**改耦合行为时别顺手改它**，会误伤 |

### 6.5 `modular_mesh_system/` — 物理后端与渲染

- `core/mesh_factory.py::create_mesh_system()`：按 `CONFIG.PHYSICS_BACKEND` 选后端。**两个后端是鸭子类型契约**，加第三个必须凑齐这份名单：`capacity()`、`add_particles(positions, fluid_type) -> [稳定 id]`、`add_static_particles(positions, color)`、`clear_all() -> int`、`step_simulation(dt) -> (vertices, triangles)`、`sync_particle_data()`、`update_mesh()`、`generate_mesh_splashsurf()`、`get_system_stats()`；Taichi 额外有 `move_static_particles(pid_to_world)`、`set_particle_temperatures_by_pid()`、`set_fluid_types_by_pid()`（CPU 后端没有静止固体与按 id 写温度的能力，worker 相应降级）。
- `core/mesh_system.py::MeshSystem`（SPlisHSPlasH/CPU）与 `core/taichi_mesh_system.py::TaichiMeshSystem`（GPU DFSPH）。共同纪律：**对外一律用稳定 `particleId`，不用行号**；Taichi 每 60 帧抽查一次 pid 是否为 `0..n−1` 的置换；物理异常直接上抛（决策 D4）。
- `renderer/opengl_renderer.py::OpenGLRenderer`：`initialize(ctx)`、`update_mesh_data`、`update_particles`、`update_particle_colors`、`fill_new_particle_colors(n_old, n_new)`、`update_static_solids(positions, radii, flame_rgb, burning)`、`update_gas_bubbles(positions, radii)`、`reset_particles()`（重置场景用）、`convert_ph_to_color()`、`convert_concentration_to_color(values, log_scale)`、`render(width, height)`、`request_depth_exposure()`（鼠标反投影用）、`cleanup()`。GL 写入只发生在渲染线程，worker 传来的都是副本。
- `utils/config.py::CONFIG`：单位换算 `METERS_PER_UNIT = 0.1`、`TIME_SCALE = sqrt(0.1)`、`DEFAULT_TIME_STEP = 0.005 × TIME_SCALE ≈ 1.581 ms`、`PARTICLE_RADIUS = 0.01`、`CONTAINER_SIZE = (0.8, 1.2, 0.8)`、相机默认值（`reset_camera_view()` 用它们，别硬写数字）。

### 6.6 `conservation_audit.py` — 元素守恒审计

**用途**：回答"整杯里的 Na/C/Cl… 有没有凭空多出来或消失"。`期望 = 基线 + Σ投放 − Σ排出`，`实际 = Σ 各库存`，差值就是漂移。只读，绝不改仿真状态；审计自身出错只记 error 日志，不打断 `step()`。

**口径**：不审 H、O、Charge（水、蒸发、空气氧的交换没有逐元素边界账）。蔗糖/淀粉拟组分换回真实 C。水相量 = Σ活跃粒子 `浓度 × 每粒子水体积 × (1−蒸发比例)`，与 `_chem_cell_water_liters` 同口径，不依赖 SelectedOutput。库存分项：`aqueous / pending_solution / solid / residue / gas_bubbles / gas_film / liquid_fuel / headspace`（密封时）。

**接入点**（`CoupledSimulation`）：
- 账本 `conservation_ledger` 总是记：`place_solid` / `place_gas` / `seed_particle_chemistry` 记输入；开口容器排气按物种记在 `VesselModel.vented_gas_by_species`，对账时当输出。
- 重新播种覆盖了已有溶质（燃料烧尽的粒子被洗回中性水）记成 `lost:reseed_overwrite`——等式照样成立，但报告里单独亮成"可疑去向"。
- `initialize()` / `reset_state()` / `set_vessel()` 末尾 `rebaseline_conservation(reason)`：新容器自带新空气，账从这里重起。
- `conservation_report(rel_tol=None)` 随时可调（纯读），`report.summary()` 是人读的表；开了 `PHREEGUI_CONSERVATION_AUDIT` 时结果进 `stats["conservation_audit"]`，同一组问题只 warning 一次。

**加新库存/新边界时**：新的 Python 侧库存必须加进 `store_snapshot()`，新的"离开烧杯"路径必须记输出，否则审计会（正确地）报漂移。测试见 `test_conservation_audit.py`（真机两条标 `slow`，只要 PhreeqcRM，不要 taichi）。

---

## 7. 跨模块契约（这些最容易在重构时被无意打破）

### 7.1 线程与信号

实测：worker 的槽**在主线程的事件循环里执行**（`worker.thread()` 是仿真线程，但 `QThread.currentThread()` 是主线程），所以默认 `AutoConnection` 会判成"同线程"而走 Direct。

| 方向 | 信号 | 连接类型 | 为什么 |
|---|---|---|---|
| 界面 → worker | 全部 22 个 `worker_*_requested` | **显式 Queued** | 不能依赖默认推断 |
| 界面 → worker | `worker_cleanup_requested` | BlockingQueued | 要等定时器真停掉才退线程 |
| worker → 界面 | `static_solids_updated`、`gas_bubbles_updated`、`reset_completed` | **显式 Queued** | ack 必须排在清空帧之后；Direct 会让 ack 在 `reset_all()` 里面就地跑，界面归完零立刻被在途帧画回去（`test_reset_acceptance.py::TestAckArrivesAfterTheScreenIsCleared` 就是这条的负例） |
| worker → 界面 | 其余 12 个数据信号（`particles_updated`、`inventory_updated`、`particle_flame_updated`、`simulation_updated`、`simulation_initialized`、`status_message`…） | 仍是默认 Auto（本机解析成 Direct） | **已知残留**，见 §9 |
| 渲染控件 → worker | `particles_requested`、`substance_requested` | Queued | 鼠标线程不改状态 |

新增信号时请照这张表显式写连接类型，别留 `AutoConnection`。

### 7.2 时间与单位

物理单位是"模拟单位"（`METERS_PER_UNIT = 0.1`），化学一律用**米/升/摩尔**。名义物理步长 `CONFIG.DEFAULT_TIME_STEP ≈ 1.581 ms`，每 UI 帧 3 个物理子步、帧间隔 16 ms ⇒ 仿真比 ≈ **0.296× 实时**（换算"观看秒 = 仿真秒 ÷ 0.296"）。化学时间两种口径：`chem_real_time=True` 时 `chem_dt` = 距上次化学步累计的真实物理时间；`False` 时用界面设定的固定值。**任何"为什么慢/为什么快"的判断都要先落到这套口径上**，否则会得出"燃速差一个数量级"这类其实来自观看速度的结论。

### 7.3 PhreeqcRM 硬规矩

1. 一个进程只有一条化学初始化路径；`live_rm_count()` 与 `rm_creation_ledger()` 用来钉这条。
2. `CreateMapping` 之前不得读写浓度（会段错误）→ 一律 `require_rm_mapped()`。
3. 组分名只能来自 `require_components(rm)`；顺序变了整套列号就错。
4. 浓度数组是 **component-major**；`SelectedOutput` 是**列主序**，两者都是踩过的坑。
5. 固/气库存没有直接 setter：只能"重建 EQ/GAS 块 + `InitialEquilibriumPhases2Module` / `InitialGasPhases2Module` 重指"；清零只能指向空块（`_EMPTY_EQ_BLOCK_INDEX = 2000000`、`_EMPTY_GAS_BLOCK_INDEX = 3000000`），`-1` 分配与 `SetGasCompMoles(...,0)` 都清不动气相。
6. 稀疏映射会重建 reaction module，**映射之后必须重发全部相分配**（`_reapply_phase_assignments`）。

### 7.4 pid 纪律

`行号 ≠ 粒子号`。所有跨层引用用稳定 `particleId`（Taichi 的行序会变；早期按"粒子数增量"识别新粒子就是为此出的 bug）。化学数组按 id 索引（`_ensure_solution_rows(n_rows)` 扩到 `id+1` 行）。

### 7.5 失败与诚实

`experiment_failed(reason)` 只发一次（`_report_failure_if_needed`），一旦 `failure_reason` 非空，`step()` 只报状态不再推进。日志/统计必须说真话：`chemical_step` 反映 RunCells 是否真收敛；"未参与本步化学的单元"其值为 `NaN`/0 而**不是**库存值；`get_particle_ph()` 拿不到就返回 `None`，不猜。

---

## 8. 测试地图

17 个 `test_*.py`，实测 test 函数 **403 个**，与 `pytest` 报告的 `403 passed` 一致（数字对不上就说明有人加了空断言或漏跑文件）。

| 文件 | 覆盖 | 备注 |
|---|---|---|
| `test_coupling.py` | 耦合内核：映射、聚合、相分配生命周期、扩散、pH 契约 | 78 test，最大的一个 |
| `test_combustion.py` | 燃料登记、单元燃烧、热解、顶空燃烧、耦合接线 | 含"氧化剂在燃料旁是被还原而非热裂解" |
| `test_fire.py` / `test_fire_coupling.py` | 火头本身 / 火头穿 sim 的接线与焰色输出 | |
| `test_phase_transitions.py` | 分解、H₂O₂、析气、挥发、耦合接线、气泡生成 | |
| `test_sublimation_and_sugars.py` | 碘升华、显色、糖登记 | |
| `test_reaction_kinetics.py` / `test_precipitation.py` | 化学式计量、溶解/传质 / 析出成核与注入提交 | |
| `test_gas_combination.py` | 化合动力学与耦合接线 | |
| `test_thermal_model.py` / `test_vessel_model.py` / `test_water_activity.py` | 蒸汽表与温度场 / 容器与爆裂 / 水活度收敛修复 | |
| `test_reset_state.py` | `CoupledSimulation.reset_state()` 单元级（含真 rm） | 设计文档 §3.2-B/§3.4 |
| `test_clear_all.py` | 两后端 `clear_all()` + 渲染器 `reset_particles()` | 设计文档 §3.2-C/D |
| `test_solid_particles.py` | 静止固体投放与落沙（不起 Taichi 运行时） | |
| `test_substance_library.py` | YAML 校验与回填；断言 `apply_at_startup()` 返回 `True`（它吞异常，只断言不炸会假绿） | |
| `test_gui_worker_settings.py` | 控件→worker 设置、重置 ack 次序、**模块拆分守卫** | 守卫用 AST 判等，反向验过有牙 |
| `test_reset_acceptance.py`（`slow`） | 整机验收 A3/A4/A5：真后端 + 真 GUI + headless | **必须子进程隔离**跑 |

**写测试的两条纪律**（都是踩出来的）：① 信号 spy 记的是**发射**不是**投递**，判据必须读被测系统的当下状态（`test_reset_acceptance` 的 `order` 探针在修复前后一模一样，分不出好坏）；② 断言要有牙——改完代码把被测行为反过来改一遍，测试必须确定性 FAILED。

---

## 9. 已知残留与坑（按会被撞到的概率排）

1. **12 个 worker→界面数据信号仍是 `AutoConnection`**（本机解析成 Direct）。结果类已经显式 Queued 了，数据类还没。设计文档 §8.6 说要"拆面板时顺手收"，但连接表全在没搬的 `setup_simulation_thread()` 里，P4 一行没动。改的时候判据照 `test_reset_acceptance` 的负例写法。
2. **`worker.heater_power_w` 在整机验收里偶发**（加载下的事件投递时序抖动）。已用 A/B 证明**不是拆分带来的回归**：P4 之前的树也出现过，单跑 3 次全绿，全量连跑两次 `403 passed`；桩化探针证明下发链发出的正是 `[(1234.0,1.0,False),(300.0,1.0,False),(300.0,1.0,False)]`。撞到先重跑，别当新 bug 追。
3. **`pytest` 绿 ≠ 仿真正确**：多数化学断言在 mock 层，真正证明"化学算了"的只有 `slow` 用例和 `verify.py` 的 60 帧冒烟（实测 `frame=60 n_particles=27 化学步 5 次 chem_time=0.095 s`）。
4. **设计文档 §8.1 的行号表已过期**（按 5325 行的旧树写的），P2/P3/P4 之后行范围全变了；每次拆分前要重测行范围再更新那张表。
5. `chemical_warnings.log` 在项目根（已被 `.gitignore` 忽略），是耦合层的日志出口；删除需要用户授权。
6. `.venv` 里的 PhreeqcRM 是**仓库外打过补丁的多线程构建**（仓库里没有安装记录，重装依赖会静默失效）；换回 PyPI 原版必须把 `DEFAULT_NTHREADS` 改回 1。
7. `phreeqc.dat` 仍在仓库里（测试与历史用），运行时已统一到 `phreeqc_merged.dat`；`phreeqc_config.py` 里那句旧文案待改（裁决 6，任务 #37）。
8. **溶解进液相的元素随浓度按比例丢失（守恒审计实测，未修）**：NaCl 在单元里约 0.12 mol/L 时 Na/Cl 少 0.2%，1.2 mol/L 少 1.9%，4.5 mol/L 少 7%；只在溶解期间增长、溶完即停。与 NaCl 溶液体积膨胀吻合，疑为 `GetConcentrations` 的 mol/L 以"每升溶液"计，而回写/注入按"单元水体积（porosity）"换算摩尔。`test_conservation_audit.py::test_concentrated_salt_dissolution_is_conserved` 以 `expectedFailure` 钉住它，修好后会变成 unexpected success。
9. 拆分的下一步不是继续搬行数：主文件 1938 行里剩的是装配、槽、`UiState`、信号表和 `_capture/_restore` 成套读写。要再减必须先裁决"槽要不要跟着面板走"，那是协议改动，不在"纯移动"的许可范围内。后续顺序（裁决 7）：投放台账与移除（#38）→ 文档收口（#37）→ 撤销（#39，最后、按无限时间预算研究）。

---

## 10. 怎么维护这份文档

- **改了什么就改哪节**：加/删模块 → §3 目录地图 + §6 的表；加信号 → §7.1 那张表（连接类型必须写）；加设备设置 → §4.2 的 `SETTING_FIELDS` 与 §4.1 信号清单；加物质参数 → §6.3；加后端 → §6.5 的鸭子类型名单。
- **接口表怎么重新生成**（不靠手抄）：在项目根跑

```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -c "
import ast, io
for p in ['gui/simulation_worker.py', 'coupled_simulation.py']:      # 换成你要看的文件
    tree = ast.parse(io.open(p, encoding='utf-8').read())
    print('#', p)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            print('def %s(%s)' % (n.name, ast.unparse(n.args)))
        elif isinstance(n, ast.ClassDef):
            print('class %s   # L%d' % (n.name, n.lineno))
            for s in n.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    print('    %s(%s)' % (s.name, ast.unparse(s.args)))
"
```

实测跑 `gui/simulation_worker.py` + `coupled_simulation.py` 出 177 行清单，够核对本文 §4.2 与 §5 的签名有没有过期（用 `ast.unparse(n.args)` 而不是 `ast.unparse(n)`，否则每个方法前面会挂一串 `@Slot()` 装饰器，读三行才看到一个名字）。

- **别在这里写"打算做什么"**，那是设计文档与任务清单的事；这份只写"现在是什么、接口长什么样、改了会撞谁"。
- 更新完请重跑 §2 的自检并把行数/测试条数改成实测值（§开头那行的日期也要改）。
