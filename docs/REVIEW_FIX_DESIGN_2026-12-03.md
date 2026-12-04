# PhreeGUI 审查复核与修复设计

> 对象：`D:\PythonProject\PhreeGUI`（当前工作树，HEAD `27baf46`，未提交改动 91 项）
> 依据：`CODE_REVIEW_2026-12-03.md`（评审的是 `E:\PhreeGUI-master` 快照）
> 性质：**设计文档，不含任何代码改动**。本文件是本轮唯一的落盘产物。
> 方法：逐条对照当前源码复核评审结论；行号一律以当前工作树为准（评审行号已整体漂移）。

---

## 0. 结论

1. **三个 P0 在当前仓库全部成立**，且比评审描述的更严重一点：重置不仅不回退，还只是"让界面显示 0"。
2. 评审的 12 条 P1 中：**8 条成立、3 条已部分过时、1 条需改写**（见 §1.2）。过时的主要是 `pytest`、`.git`、`utils.DATABASE_PATHS` 三项——仓库在评审之后已经动过。
3. **真正重置的可行方案**：worker 线程内原子 `reset_all()` + 完成 ack；PhreeqcRM **复用不重建**；用空平衡相块强制清相；CPU / Taichi 各补一个 `clear_all()`；GUI 按钮改为单一状态机。工作量约 3–4 人日。
4. **回退拆成两个不同语义**：`撤销`（LIFO、严格等价于"从未投放"，仅在未推进时可用）与 `移除`（移除剩余物，允许不可逆，随时可用）。评审提出的 checkpoint 快照方案不适合做"撤销"（理由见 §2.3），只适合做重置。
5. **拆分 5325 行主程序可行且值得做**：`QOpenGLWrapper`（464 行）可无痛提取；`SimulationWorker`（2107 行）在把 19 处 `main_window.` 引用换成注入依赖后可独立；面板代码再拆 ~1100 行。分四步走，主文件可降到 ~1600 行，总工作量 6–8 人日，风险可控。
6. 当前工作树有 91 项未提交改动，**任何重构开始前必须先提交或建分支**，否则拆分 diff 与在制品混在一起无法回滚。

---

## 1. 评审逐条复核（当前仓库）

### 1.1 P0 三条

| # | 评审结论 | 当前状态 | 当前证据 |
|---|---|---|---|
| P0-1 投放不可撤销 | 成立 | 全仓库无 `undo` / `remove_particle` / `delete_particle` 的生产实现；投放只 append | `coupled_chemistry_physics_gui.py:1095` `add_particles_request`、`:1252` `place_substance_request`，无返回值/回执/台账主键 |
| P0-2 无法删除特定单元 | 成立 | `inventory_table` 仍为 4 列只读表（相态/物质/总量/单位），无右键菜单、无行级操作 | `coupled_chemistry_physics_gui.py:3581-3584`；全量清空仅 `:4876` 的 `setRowCount(0)` |
| P0-3 重置不回退 | 成立，且范围更大 | `reset_simulation()` 只做 `stop + 清标签/表格/分布图`，**从不通知 worker**；worker 无任何 reset 槽 | `coupled_chemistry_physics_gui.py:4841-4880`；worker 类 `:331-2437` 内检索 `reset` 只命中 `_reset_chem_clock`（化学时钟），无 `reset_all`/`reset_requested` |

补充（评审未写、但同属 P0-3 状态机）：

- `reset_btn` 在 `start_simulation()` 里被禁用（`:4805`），在 `stop_simulation()` 里启用（`:4831`），`toggle_pause()`（`:4810`）完全不碰它。结果是**暂停中不能重置**，只有"完全停止"后才能点，而"完全停止"本身也不回退。
- `reset_simulation()` 会硬写 `frame_label/particle_label = "0"`（`:4846-4852`），但下一次 `on_simulation_update` 又把真实值刷回来——界面在重置后的一瞬间"撒谎"。

### 1.2 P1 十二条（当前事实）

| # | 评审断言 | 当前事实 | 状态 |
|---|---|---|---|
| 1 | 4 篇 SSFR 文档各给一套参数 | `SSFR_BLUR_SIGMA=3.0`、`SSFR_DEPTH_SIGMA=0.04`、`SIGMA_A=1.1`、`SPEC_POWER=30.0`、世界半径 `PARTICLE_RADIUS*1.2≈0.012` | **成立**（`config.py:178-197`） |
| 2 | 厚度篇说 MRT 单 pass，双边篇说改独立 Pass | 未逐字重读两篇，但两篇并存且无 `superseded` 标记 | 成立（文档治理层面） |
| 3 | "奇数次滤波多一次 1×1 拷贝"是核心修复 | `SSFR_FILTER_INTERVALS=[1,1,2,2,4,4]` 恒偶数 → 该分支不可达 | **成立**（`config.py:178`） |
| 4 | `_save_depth_texture()` 无参调用 | 签名仍为 `(self, name)` | **成立**（`opengl_renderer.py:1667`） |
| 5 | `--scene acid_base` 静默失效 | `findText(args.scene)` 搜中文显示名，key 恒查不到 | **成立**（`run_modular_system.py:64-67`） |
| 6 | "每次点击 5 个 / 三种液体 / 超限自动截断" | 默认 8 个（可调）；液体类型由场景/物质库扩展；容量不足 `raise RuntimeError`（D4） | **成立**（`gui:4029-4030`、`gui:1123-1127`） |
| 7 | 基线 "2 failed, 73 passed"；无 pytest | `.venv` 内 **pytest 9.2.0**；当前收集 **296 tests, 1 error**（错误来自 `SPlisHSPlasH/extern/pybind/tests` 的外部测试）；`requirements.txt` 仍无 pytest | **部分过时**：pytest 有了，但"测试不可在新环境复现"仍成立 |
| 8 | 交付物没有 `.git` | 当前仓库**有** `.git`（HEAD `27baf46`），但工作树 **91 项**未提交 | **过时**：无 git 不成立；WIP 混乱成立 |
| 9 | 跨线程共享 MeshSystem 未修 | 鼠标只发 Signal；`add_particles_request`/`place_substance_request` 由 worker 线程排队执行 | **已修**（评审自己列为"已修"） |
| 10 | 数据库三个真源 | `utils.py:34-46` 已改为转发 `phreeqc_config`，第三个真源**已消除**；但 `phreeqc_config.py:1017` 的错误文案仍写"唯一真源是仓库根 phreeqc.dat"，与 `find_phreeqc_database()`（merged 优先，`:205-217`）矛盾 | **部分修复**：代码收敛了，文案没收敛 |
| 11 | 引用的 `prompt.txt` / `test_ssfr_fix.py` / `test_gui_fix.py` / `.old/*` 不存在 | 前三个仍不存在（4 篇 md 仍在引用）；`.old/` 目录**现在存在** | **部分过时** |
| 12 | README_en "Python 3.8+"；用户手册 moderngl 可选 | `README_en.md:18` 仍写 3.8+；`README.md:30-32` 写的是 win_amd64 + CPython 3.12 wheel | **成立** |

### 1.3 P2 复核

| 项 | 当前事实 |
|---|---|
| 假锁 | 不止一把锁：`mesh_system.py:322-327` 的 `_physics_lock`、`_physics_thread`、`_physics_running`、`_physics_result_ready`、`_physics_budget_ms` **全部只有定义、零引用**（全仓库检索，仅定义行命中） |
| 巨型类/方法内类 | `SimulationWorker` 331–2437（2107 行）；`CoupledSimulationMainWindow` 2450–5289（2840 行）；`QOpenGLWrapper` 仍定义在 `create_right_panel` 方法体内（4009–4472，464 行）。但评审说的 `parent().parent()` 已不存在，类内只依赖构造参数 `renderer`/`mesh_system` |
| 测试体系 | 无 `pytest.ini`/`pyproject.toml`/CI；`requirements.txt` 无 pytest；收集期被 vendored 的 `SPlisHSPlasH/extern/pybind/tests` 打断（1 collection error） |
| cwd 污染 | `chemical_warnings.log` 当前 **151.5 MiB**（158,897,176 B）；另有两个 `coupled_simulation.*` 输出留在仓库根；日志无轮转 |
| 死代码 | `utils.py:48` `INITIAL_SOLUTIONS`、`:180` `assign_initial_solutions()`、`:71` `initialize_phreeqcrm()` 均无生产调用方（仅 `.old/` 归档代码引用） |
| 行号漂移 | 评审的 `reset_simulation:4125`、`inventory_table:2926`、`QOpenGLWrapper:3321` 在当前树分别为 `4841`、`3581`、`4009`。**以文档行号为准的验收/修复都会找错位置** |

---

## 2. P0 总设计：补上"反向路径"

### 2.1 五个操作语义（先定词，再写码）

| 操作 | 语义 | 对物理引擎 | 对化学状态 | 对时间/热学 | 何时可用 |
|---|---|---|---|---|---|
| 暂停 | 停表，保留一切 | 不动 | 不动 | 不动 | 运行中 |
| 停止 | 停表 + 保留进度（现状） | 不动 | 不动 | 不动 | 运行/暂停 |
| **重置** | 回到"初始化完成、尚未投放、t=0" | 清空全部用户粒子 | 清空全部粒子/单元/固气库存 | 时间/热学/火头全部归零 | 任意状态（运行/暂停时弹确认） |
| **撤销** | 反演**最近一次投放**，等价于"从未投放" | LIFO 截断该批粒子 | 清除该批按 id 的化学行 | 要求投放后未推进（见 §4.1） | 仅当 `frame_count` 未变 |
| **移除** | 定向删除某次投放的**剩余物**（不可逆） | 删除该批粒子/静止颗粒 | 扣除该批剩余库存；已反应部分追不回 | 不回退 | 任意状态 |

**硬规则**：撤销与移除必须是两个入口、两套文案。把"移除剩余物"叫"撤销"就是新的假成功信号（D4 所禁止的那类）。

### 2.2 三个不能碰的不变量

1. **D1**：启动/重置后场必须是"无粒子 + 中性水平衡背景"，不允许残留任何粒子或相库存。
2. **D3**：化学状态按稳定 `particleId` 索引。任何重排/重编号都必须伴随显式重映射，否则硬失败。
3. **D7**：全进程只允许一个 `PhreeqcRM` 活实例。重置**只能复用**，不能销毁重建，也不能新建第二实例。

### 2.3 为什么评审的 checkpoint 方案不适合做"撤销"

评审建议每次投放前压一份 `(ids, solutions, cell_ids, fluid_types)` 快照、撤销时整体恢复。逐条评估：

1. **快照按 max_id 分配**。Taichi 后端的流体 id 从墙粒子数 `_n_boundary≈61936` 起（`taichi_mesh_system.py:271,419`），`_ensure_solution_rows` 按 `max_id+1` 分配（`coupled_simulation.py:1968`）。一份快照光 solutions 就是 61936×n_comps×8 B ≈ 2.5 MB 起步，20 层 50 MB 起。评审按 20000 粒子估的 16 MB 只适用于 CPU 后端。
2. **更关键的是语义**：快照能恢复的只有 Python 侧数组。以下状态**不可回退**：
   - PhreeqcRM 内部已执行的相平衡/动力学积分（EQ 块库存、气相摩尔）；
   - `accumulated_chem_dt`、热学场、火头、气泡位置与已逸出气体；
   - `rm` 已登记的组分/SELECTED_OUTPUT 列（只增不减）。
   恢复数组后再跑一步，`SetConcentrations` 会用"旧浓度"覆盖 rm，但相库存仍按 rm 自己的账走——**恢复出来的状态不是历史状态**。
3. checkpoint 能正确服务的场景是"回到投放前"，而"回到 t=0"就是**重置**。把它用于撤销，等于把重置包装成撤销，语义更混乱。

**结论**：撤销走"LIFO 截断 + 未推进门槛"（§4），重置走"全量清空 + 背景重建"（§3）。

---

## 3. P0-3 真正重置：详细设计

### 3.1 契约（用户可观察）

> 重置 = 在 worker 线程内原子地销毁当前所有粒子、固/气库存与化学/热学/火头状态，把物理、化学、渲染恢复为"刚完成 initialize、尚未投放"的状态；PhreeqcRM 实例与数据库不重建。UI 在收到完成 ack 之后才显示 0，任何时刻不得先归零后清场。
>
> 裁决 3/4 补两条：**设备设置（加热器/容器/燃烧/火焰/浓度等）一并恢复代码默认值**（不只是清运行状态），**相机复位**（复用 `reset_camera_view`）。这两项都在 GUI 侧、ack 之后执行，worker 只负责把 rm 侧镜像按默认值重新下发一遍。

### 3.2 状态清点表（重置必须覆盖的全部状态）

#### A. `SimulationWorker`（`gui:331-2437`）

| 状态 | 重置动作 |
|---|---|
| `simulation_timer` | `stop()` |
| `is_running` / `is_paused` | `False` |
| `_failure_reported` | `False` |
| `ph_accounting` | 全键归零 |
| `_solid_batches` / `_bubbles` / `_pending_bubble_clusters` | `clear()` |
| `_bubble_serial` | `0` |
| 设置镜像（`liquid_molarity`、`solid_grain_radius_m`、heater/vessel/combustion/fire、速度、子步、化学步参数、分布指标） | **恢复为代码默认值**（裁决 3：重置=全恢复默认），随后按默认值重新下发一次 `_apply_chem_settings()` 与 heater/vessel/combustion/fire 参数。注意镜像本身不是真源：worker 里的值只有 GUI 再推一遍才会变 |

#### B. `CoupledSimulation`（`coupled_simulation.py:292-509`）

| 状态 | 重置动作 |
|---|---|
| `_particle_solutions` / `_particle_solution_ready` / `_particle_cell_ids` / `_row_ids` | 置 `None`（释放内存；下次播种重建） |
| `_fluid_type_by_id` / `_liquid_fuel_fraction` | 置 `None` |
| `chem_field` | `reset_cell_assignments()`；`reaction_dt=0`；`phreeqc_conc` 清零（下一步全量写） |
| `_initial_equilibrium_conc` / `pure_water_cells` | 重算（RunCells 瞬时平衡，见 §3.4） |
| `_chem_mapped_mask` / `_chem_mapped_frame` / `_chem_step_executed` | `None` / `-1` / `False` |
| `frame_count` / `accumulated_chem_dt` / `_physics_time_since_chem` | `0` |
| `_solid_phase_moles` / `_gas_comp_moles` / `_solid_kinetics` / `_residue_moles` / `_pending_solution_moles` | 每单元 `{}` |
| `_pending_phase_cells` / `_pending_gas_cells` / `_gas_kinetic_cells` | `clear()` |
| `_equilibrium_phase_assignment` / `_gas_phase_assignment` | 全 `-1`，随后按 §3.4 强制清相 |
| `_gas_transfer_area` | 归零 |
| `_phase_molar_mass_g` / `_fire_burning_keys` / `_water_activity_by_cell` | 清空 / 清空 / 全 1 |
| `_combustion_heat_w` / `_oxidizer_heat_w` / `_oxidizer_o2_used_mol` / `_last_vapor_moles` / `_decomposition_heat_w` / `_h2o2_heat_w` / `_last_phase_transition_stats` | 归零/重置 |
| `thermal` / `vessel` / `fire` | `thermal.reset()`（`:373`）、`vessel.reset()`（`:243`）、`fire.reset()`（`:318`）；三个 `reset()` 都只清状态、保留各自配置（加热器/开口/蔓延参数），设备参数按裁决 3 由 GUI 在 ack 之后重新下发**代码默认值** |
| `combustion` | 无状态；其参数同样按裁决 3 由 GUI 重新下发默认值 |
| `gas_film.species_moles` / `_gas_film_seeded` | 每单元 `{}` / `False`（下一帧按大气重新铺氧） |
| `headspace_pressure_bar` / `failure_reason` | 由 `vessel.reset()` 后的值重取 / `None` |
| `_registered_substances` / `_next_solid_block` / `_next_gas_block` / `n_comps` / `comp_names` | **保留**（rm 侧只增不减，计数器保持单调） |

#### C. 物理后端

| 后端 | 重置动作 |
|---|---|
| Taichi | 按 **pid** 挑出墙行（`pid < _n_boundary`）交给新内核 `ps.compact_particles(src_of_dst)` 压紧到 `[0,_n_boundary)` 并写回 `particle_num`；`ps.fluid_particle_num=0`；`_static_count=0`；`static_particle_count=0`；`_static_pid_mask[:]=False`；`_static_row_by_pid.clear()`；`_fluid_type_by_id[:]=0`；`current_frame=0`；`last_mesh_update=-MC_MESH_UPDATE_INTERVAL`；`_dev_n=-1`；`_v_max=0`/`_cfl_age=8`（否则清掉的高速粒子留下的 max|v| 会继续压低 CFL 步长）；`sync_particle_data()` 后断言 `current_particle_num==0 && static_particle_count==0`。实测（`test_clear_all.py`，真 CUDA 后端，`_n_boundary`=14976）：投放 8 流体 + 5 静止固体、**先跑两步物理**再清空，返回 13、`particle_num` 退回 14976、墙粒子位置逐位不变、重新投放的 id 从 `_n_boundary` 重新开始 |
| CPU | `fm.setNumActiveParticles0(0)` → `fm.reset()`（把邻域点集 resize 到 0）→ `performNeighborhoodSearch()` → `sync_particle_data()`；`_skip_physics_count=0`；`current_frame=0`；`last_mesh_update` 复位 |

> 注意：**不能靠"把 `particle_num` 切回 `_n_boundary`"清空**。`add_particles` 确实把用户粒子追加在墙段之后，但 `solver.step()` 开头就调 `ps.initialize_particle_system()` → `counting_sort` 按网格格重排**全部**行，一帧之后用户粒子的行号已经散进墙段里。实测（投 27 个、跑 5 步）：把 `particle_num` 从 15003 切到 14976 之后 `sync_particle_data()` 仍导出 27 个流体——砍掉的是 27 行随机（多半是墙）行，留下的正是那 27 个用户粒子；未跑物理步时截断"碰巧"正确。所以判据只能用 pid（`pid < _n_boundary` 就是墙，pid 穿过每一次 sort 都不变）。**绝不能只把 `fluid_particle_num` 置 0**——`sync_particle_data` 是按 `material_fluid` 过滤导出的（`taichi:766`），流体行还在数组里就仍会被导出、仍会被渲染。

#### D. 渲染器

| 状态 | 动作 |
|---|---|
| `particle_count` / `colored_particle_count` | **两个都要归零**。现在 `update_particles(empty)` 只清前者（`opengl_renderer.py:919`）；后者残留会让重置后新粒子沿用旧颜色（`fill_new_particle_colors` 的 `n > colored` 门槛失效）。新增 `reset_particles()` 一并清 |
| `solid_positions/radii/flame/burning`、`gas_positions/radii` | 空数组 |
| 网格/深度相关标志 | `last_mesh_update` 强制过期（若走 MC 网格路径）；SSFR 路径无需处理 |

#### E. GUI（主线程，在 ack 之后执行）

`frame_label`、`particle_label`、`chem_step_label`、`chem_time_label`、温度/压力/燃烧/火焰/容器标签、`concentration_viz`、`last_ph_data`、`last_particle_field`、`_flame_rgb/_flame_mask`、`_phase_totals`、`inventory_table` 行数、`inventory_summary`、色标、`_pressure_warn/_vessel_burst_shown/_fire_warn`。**相机复位**（裁决 4：重置连同视角一起回到默认，直接复用 `reset_camera_view`，`coupled_chemistry_physics_gui.py:4893`；本条推翻了本文档早期的"相机不复位"推荐）。设备滑块/输入框也在这一刻回到代码默认值（裁决 3），且必须在 ack 之后改，避免旧帧信号把 UI 又刷回去。

### 3.3 线程模型与信号顺序（最容易写错的地方）

推荐：**异步请求 + 完成 ack**，不用 `BlockingQueuedConnection`。

```
GUI 线程                                   worker 线程
──────────                                 ────────────
reset_simulation()
  ├─ 弹确认（运行/暂停时）
  ├─ ui_state = RESETTING（全按钮禁用）
  ├─ worker_reset_requested.emit() ───────► reset_all()
  │                                           ├─ 停 timer
  │                                           ├─ clear_all()（物理）
  │                                           ├─ coupled_sim.reset_state()（化学/热学）
  │                                           ├─ 发空 particles/static/bubbles/inventory
  │                                           └─ reset_completed.emit(ok, msg) ──┐
  │                                                                               │
  └─ on_reset_completed(ok, msg) ◄───────────────────────────────────────────────┘
        ├─ 再发一次空数据到 renderer（幂等兜底）
        ├─ 清全部 GUI 标签/表格/分布图
        ├─ ui_state = EMPTY
        └─ 状态栏"已重置"
```

**三个必须写进代码注释的坑**：

1. **FIFO 顺序**：worker 在重置前可能已经排了几个 `particles_updated`/`simulation_updated`。同线程→同接收者的 queued 信号按发射顺序投递，所以这些旧信号一定在 `reset_completed` 之前到达。**因此 UI 归零必须放在 `on_reset_completed` 里，而不是 emit 之后立刻做**——否则旧帧数据会把刚清零的标签/渲染又刷回去。
2. **不要用 `BlockingQueuedConnection`**：worker 正在跑一帧（物理 3 子步 + 化学 RunCells）时，GUI 会整段冻结，低配机上可感知。若坚持阻塞式，至少加"重置中"遮罩，并接受冻结。
3. **ack 之前 worker 可能没有 `coupled_sim`**（启动初始化定时器还没跑完）：`reset_all` 必须允许 `coupled_sim is None`，只清物理 + GUI + ack，不得抛异常。

**看门狗**：GUI 侧起一个 8 s 单次定时器；超时则提示"重置超时（worker 正忙），请重试"，恢复按钮状态但不假装成功。`reset_completed` 到达后取消。

实测修正（2026-12-03，实现后才发现，设计时这条坑写浅了）：**上面第 1 条的 FIFO 保证只在"两条信号都用 queued"时成立**，而 `reset_completed` 若沿用默认连接类型，在这台机器上根本不是 queued。

- 实测这台机器的线程事实：`simulation_worker` 的 `QObject` 归属确实是 `simulation_thread`（`worker.thread() is thread`、`thread.isRunning()` 为真），**但它的槽是在主线程的事件循环里执行的**——槽里读 `QThread.currentThread()` 得到的是主线程、`threading.current_thread().name` 是 `MainThread`；对照探针（把 worker 移到真线程后再发同一发）读出来是 `Dummy-1`。既然发射方（GUI）和执行方（worker 槽）都在主线程，`AutoConnection` 就判成"同线程"走 **Direct**。
- 后果：`reset_completed` 在 `reset_all()` 内部就地执行，此刻补发的空帧还躺在队列里没投递 → 界面先归零、紧接着被在途的旧帧刷回去。设计里那句"旧信号一定排在 `reset_completed` 之前"因此不成立——它排在前面的是**发射**，投递顺序被连接类型改写了。
- 修法只有一处：`setup_simulation_thread` 里把 `reset_completed` 显式连成 `Qt.QueuedConnection`（代码注释已写）。**任何"worker→GUI 的完成/结果信号"都必须显式写连接类型**，不能靠默认推断。
- 反过来说，"按发射次序断言"抓不到这个 bug：`test_reset_acceptance.py` 里那串 lambda 探针一律 Direct、记的就是发射次序，修复前后（乃至把连接改回 `DirectConnection` 的负例）序列一模一样。有牙的判据是现场读数——收到 ack 那一刻与再排空 300 ms 之后，界面是不是空的。实测负例（Direct）确定性挂两条：`界面读数归零 … 库存行数=1`、`再排空 300 ms 后仍是空场 … 库存=1`；改回 Queued 后全过。

### 3.4 PhreeqcRM 的复位（复用实例，只清状态）

在 `CoupledSimulation.reset_state()` 内、物理清空之后执行：

1. `require_rm_mapped(rm, "reset_state")`（映射在应用启动 `initialize_grid_distribution` 时已建立，`phreeqc_config.py:894`；此处只做护栏）。
2. 确保"空平衡相块"与"空气相块"已在 rm 中定义（两者都可同号重复 `RunString`，实测见下）：
   - `EQUILIBRIUM_PHASES _EMPTY_EQ_BLOCK_INDEX` / `END`；
   - `GAS_PHASE _EMPTY_GAS_BLOCK_INDEX` / `END`（新增常量，与空 EQ 块对称）。
3. 全单元强制指向两个空块：
   - `InitialEquilibriumPhases2Module([_EMPTY_EQ_BLOCK_INDEX] * n_cells)`；
   - `InitialGasPhases2Module([_EMPTY_GAS_BLOCK_INDEX] * n_cells)`。
   **不要用 `[-1]*n`** —— 实测清不动气相（下表）。
4. `SetTime(0.0)`；`SetTimeStep(0.0)`；`SetConcentrations(_create_initial_concentration_array_for_phreeqcrm())`；`RunCells()`。
5. 用 `GetConcentrations()` 重算 `_initial_equilibrium_conc` 与 `pure_water_cells`（等价于把 `_initialize_particle_chemistry` 的"单元场"部分抽成 `_reset_cell_field_to_background()` 复用；粒子部分因 0 粒子自然跳过）。
6. `accumulated_chem_dt=0` 后，下一步化学步的 `rm.SetTime(accumulated_chem_dt)`（`coupled_simulation.py:3656`）自然从 0 起算。
7. 重置还要清 `_pending_phase_cells` / `_pending_gas_cells` / `_gas_kinetic_cells` / `_reapply` 缓存：`_reapply_phase_assignments`（`:1952`）会跳过 `_gas_kinetic_cells` 里的单元，残留的 key 会让重置后的第一次下发漏掉这些单元。

**必须保留**：

- `rm` 实例本身（D7，销毁重建会触发"第二个活实例"守卫，且 `_register_rm` 台账不允许）；
- `n_comps` / `comp_names` / `_registered_substances`（组分与 SELECTED_OUTPUT 列只增不减，删不掉也不必删）；
- `_next_solid_block` / `_next_gas_block`（**不要**归零：块号在 rm 内部已定义过，回退号段可能撞上历史块）。

**探针已实测（2026-12-04，`_scratch_reset_probe.py` + `_scratch_reset_probe.log`，4 单元 / 真 `phreeqc_merged.dat` / Sylvite+O2(g)，ALL PASS）**：

| 问题 | 实测结论 |
|---|---|
| 空 `EQUILIBRIUM_PHASES 2000000` 同号重复定义 | **可用**：连发三次 `RunString` 返回 `[0,0,0]`、`err=''`。每次 reset 重发一次是安全的。 |
| 空 EQ 块真的清固相？ | **可用**：`Sylvite 1.8790e+01 → 0.0000e+00` mol。 |
| `InitialGasPhases2Module([-1]*n)` 清空气相？ | **不可用**：`status=0`、`RunCells=0`，`g_O2(g)` 仍 `2.5311e-03` mol；第二次 `RunCells` 仍不动（无延迟生效）。第二轮 GUI 真机路径同样结论（`2.8475e-05` 分毫未动）。 |
| `SetGasCompMoles([0.0]*n)` 清空气相？ | **不可用**：返回 0，但下一次 `RunCells` 从水相氧库里再生 `1.0469e-07` mol，且伴随成串 `WARNING: 1 delta equal NaN`。 |
| 空 `GAS_PHASE` 块清空气相？ | **可用**：零摩尔块（只写 `-fixed_volume`）与纯空块（连 `-fixed_volume` 都不写）都把 `g_O2` 清到 `0.0000e+00`。差别只在 `GetGasPhaseVolume`：零摩尔块保留 0.756 L 空腔，纯空块读回 `0.0`。生产按单元记气相体积 → 用纯空块。 |
| 只刷浓度（不显式清相）够不够？ | **不够**：`SetTime+SetConcentrations+RunCells` 后 `Sylvite` 仍 `1.7579e+01`、`g_O2` 仍 `2.5311e-03`。重置**必须**显式清相。 |
| 复用 rm 的重置是否一次性？ | **不是**：重置序列返回码全 0，固/气精确 0，`pH 6.9974`；重置后重新投放得到与首次逐位相同的 `Sylvite=1.8790e+01`、`g_O2=1.2876e-03`；连按两次重置仍全 0 + 中性 pH。 |
| 重置后浓度口径 | 溶质组分（中性水里本是 0）精确 `0.000e+00`；`H/O` 只有 `1.58e-04` 相对偏差（PHREEQC 把过定的 `H=2·O` 微调到电荷平衡，属正常）。验收断言按"溶质精确 0 + 水量相对 <1e-3"写，不要用单一绝对阈值。<br>**`Charge` 必须单独用绝对阈值**：它是电中性残差而不是组分，数值随组分表在 `2.2e-22`（启动/二次重置）与 `-2.7e-16`（第一次重置，此时已被投放撑出 C/Cl/K 组分）之间跳，按相对判会报 `1.36e-3` 的假失败。实测见 `_scratch_reset_charge.py`。 |

另外两条接线顺序也是本轮实测到的（少一步就 `exit(127)`，写 `reset_state` 时同样适用）：

- `CreateMapping` 之前必须逐单元 `InitialPhreeqcCell2Module(1, [i])`，否则 `RunCells` 报 `Solutions not defined for these cells` 直接 abort（生产在 `phreeqc_config.py:876-877` 已这么做，重置沿用同一实例所以不需要重做）。
- 注册新相会扩组分表（`Sylvite` 带进 `K`、`Cl`），此后任何 `SetConcentrations` 都必须按 `GetComponents()` 重建数组，不能复用注册前那份。


### 3.5 两后端新增 API

```python
# MeshSystem / TaichiMeshSystem 都要实现
def clear_all(self) -> None: ...
def truncate_particles(self, n_active: int) -> None: ...   # 为撤销准备（§4.4）
```

- **Taichi `clear_all`**：按 §3.2-C 逐项执行。墙粒子计数 `_n_boundary` 只在 `__init__` 建立一次（`:271`），重置不改它。
- **CPU `clear_all`**：`fm.setNumActiveParticles0(0)`；`fm.reset()`（`FluidModel::reset` 内部会 `resize_point_set(...,0)` 并把 id 重写成行号，`mesh_system.py:816-820` 的注释已记录这一行为）；再 `performNeighborhoodSearch()` + `sync_particle_data()`。CPU 后端没有静止固体（`add_static_particles` 直接硬失败，`:886-897`），无需清静态。
- **Taichi 的坑**：不要为重置去"删粒子数组"——Taichi 没有 remove API；重置的一次性动作是按 pid 把墙行压紧（改 `particle_num` 只是结果），而不是逐粒子删除。行号每帧被 `counting_sort` 打乱，任何"截断尾部行段"的做法只在没跑过物理步时才碰巧正确。

### 3.6 GUI 状态机（单一真源）

引入 `UiState` 枚举 + `_apply_ui_state()`，按钮状态**只在这一个函数里改**，删除 `start/stop/toggle_pause` 里的零散 `setEnabled`。

| 状态 | 开始 | 暂停/继续 | 停止 | 重置 |
|---|---|---|---|---|
| `EMPTY`（启动完成/刚重置） | ✅ | ✗ | ✗ | ✗（无内容可重置） |
| `RUNNING` | ✗ | ✅（"暂停"） | ✅ | ✅（确认框） |
| `PAUSED` | ✗ | ✅（"继续"） | ✅ | ✅（确认框） |
| `STOPPED`（有进度） | ✅（继续跑） | ✗ | ✗ | ✅ |
| `RESETTING` | ✗ | ✗ | ✗ | ✗ |

实现要点：

- `is_running/is_paused/reset_btn.isEnabled()` 三处手工同步（现状）全部删除，改由 `ui_state` 派生。
- 运行中点重置 → `QMessageBox.question`："将清空当前所有粒子与化学状态，且不可撤销。继续？"
- 重置成功后进 `EMPTY`；若启动初始化尚未完成，进 `EMPTY` 但开始按钮保持禁用，待 `on_simulation_initialized(True)` 再启用（现有逻辑 `:4660-4672` 保留）。

落地实况（已实现）：

- 状态枚举多一个 `NOT_READY`，专门表示"化学/物理还在初始化"，比"EMPTY 但开始按钮额外禁用"更直白：`NOT_READY / EMPTY / RUNNING / PAUSED / STOPPED / RESETTING`，全部由 `CoupledSimulationMainWindow._apply_ui_state()` 一处派生（`_set_ui_state()` 是唯一入口），`init_ui()` 建完四个按钮当场铺一次 `NOT_READY`（全灭）。
- 主窗口的 `is_running`/`is_paused` 已删除——它们只被写、没人读（真正在用的是 worker 自己的同名副本）。
- `stop_simulation()` 不会把 `NOT_READY` 抬成 `STOPPED`：初始化失败时"开始/重置"仍不该给点。
- `on_simulation_initialized(True)` 只在 `NOT_READY` 时切 `EMPTY`，不会覆盖已经在跑/已重置的状态。
- 重置失败或超时的 ack 落 `STOPPED`（现场还在、"重置"仍可再点一次重试），成功才落 `EMPTY`。
- 运行中确认判据改用 `ui_state in (RUNNING, PAUSED)`，不再间接读 `stop_btn.isEnabled()`。
- 裁决 3 的设备恢复落在 `_restore_device_controls()`（逐只控件回默认）之后调 `_resend_device_settings()`：**成对控件**（加热开关 + 功率 + 区域、点火开关 + 阈值）逐只回位时，先回位的那一只会拿同伴还没回位的旧值立刻推一发——实测队列里出现过 `1234 W` 这种"半新半旧"的组合，worker 短暂停在错误功率上。整批按成套默认重发一遍，保证"队列里最后一发是对的"。同一函数也被开机补发路径复用（`setup_simulation_thread`），所以"默认值该怎么下发"只有一份真源。
- 开机补发之后再抓 `capture_default_settings` 快照（连接与发射都排在补发之后），实测基线是补发后的成套值（`physics_substeps=4`、`heater_power_w=300.0`、`vessel_mode='open'`、`chem_step_ratio=3`），不会把"补发前的裸默认"当成重置目标。
- 回归：`test_gui_worker_settings.py::test_button_states_derive_from_ui_state_only`（六个状态 × 四个按钮的派生表）、`test_failed_init_does_not_light_up_start`。

### 3.7 验收（A3/A4/A5，修正评审的 A4）

| 编号 | 断言 |
|---|---|
| A3 | 投放 8 粒子 + 推进 5 帧 → 重置 → `mesh.current_particle_num==0`；`coupled_sim.frame_count==0`；`accumulated_chem_dt==0`；`_particle_solutions is None`；`renderer.particle_count==0` 且 `colored_particle_count==0`；所有固/气库存为空；`inventory_table.rowCount()==0` |
| A4 | 重置 → 再投放 → 步进一帧：无异常；粒子 id **唯一且从 `_n_boundary` 重新连续分配**。**Taichi 下 `_n_boundary` 实测 = 14976（评审写的 ≈61936 不对），不是从 0**；CPU 下从 0 开始。注意 `mesh.particle_ids` 是按引擎行序压紧导出的，行序每帧被 `counting_sort` 打乱，所以"单调"只能对**排序后的 id 集合**成立，不能对导出顺序断言 |
| A5 | 任意时刻 `particle_label` 的文本 == `mesh.current_particle_num` == 最近一帧 `stats["n_particles"]`。建议在 `on_simulation_update` 里加一条 dev 断言，先把现状的偏差暴露出来 |

测试落点（已落地）：

- `test_gui_worker_settings.py`（headless、stub mesh/rm，秒级）：worker 清场顺序与 ack、`coupled_sim` 缺席时仍可重置、后端失败 ack 带 False 且不推空帧、默认基线跟随界面补发；界面侧"旧帧先于 ack 也不把数字刷回去"、失败 ack 保留现场、看门狗超时不装成功、worker 未就绪时拒绝请求。
- `test_clear_all.py`（真 CUDA / 真 SPlisHSPlasH，`@slow`）：清空后行数退回 `_n_boundary`、墙粒子位置逐位不变、**先跑两步物理再清空**的回归、重投放 id 从 `_n_boundary` 重新开始、CPU 侧以引擎自己的 `numActiveParticles()` 为准。
- `test_reset_acceptance.py`（完整主窗口 + 真 CUDA + 真 PhreeqcRM，`@slow`，实测 7.4 s）：A3（引擎/化学/渲染/库存/相机/按钮全清）、A4（重置后再投放再步进，id 从 14976 重新连续）、A5（标签 == 引擎 == `stats`），外加"每一项 worker 镜像与每一个控件都回到开机快照"和"本用例拧过的控件必须都在恢复清单里"（防清单漏项造成假绿）。**整段 GUI 流程跑在子进程里**：`phreeqc_config._register_rm` 守卫"本进程只允许一条化学初始化路径"，而顶层 QWidget 会把 窗口 → worker → coupled_sim → rm 整条链一直留活，同进程跑会让后续 `test_water_activity.py`/`test_reset_state.py` 的自建 rm 被拒（实测 4 failed + 1 error）。子进程 dump 测量 JSON、父进程逐条断言，既守住 rm 台账又保住逐条用例名。
- 同文件新增 `TestAckArrivesAfterTheScreenIsCleared`（钉住 §3.3 实测修正）：`test_screen_is_empty_the_moment_the_ack_lands`（收到 ack 那一刻渲染计数/标签/库存行必须已是空）、`test_scene_stays_empty_after_the_queue_drains`（ack 后再排空 300 ms 仍是空场）、`test_device_settings_settle_on_the_coherent_default`（排空后 worker 的加热功率与开关停在成套默认，抓成对控件的半旧组合）。三条判据全部读**现场**而非信号发射次序，理由见 §3.3 最后一条。负例实测：把 `reset_completed` 改回 `Qt.DirectConnection` 后确定性 2 条 FAIL（库存残留 1 行），改回 Queued 后 `ALL PASS`；`pytest test_reset_acceptance.py test_reset_state.py test_clear_all.py test_gui_worker_settings.py` = 68 passed，全量 = 398 passed，`scripts/verify.py` = ALL PASS。

仍未覆盖：`test_reset_returns_to_initial_background`（重置后把 `_initial_equilibrium_conc` 与启动值逐项对照，pH≈6.997 量级）——需要真 PhreeqcRM 的化学读数比对，目前只有探针级证据。

### 3.8 工作量

| 项 | 人日 |
|---|---|
| `CoupledSimulation.reset_state()` + 背景重建抽取 | 1.0 |
| Taichi `clear_all` + CPU `clear_all` | 0.5 |
| worker `reset_all` + 信号 + 看门狗 | 0.5 |
| GUI 状态机重构 | 0.5 |
| 测试与真机验证 | 1.0 |
| 合计 | **3–4** |

---

## 4. P0-1 撤销：设计

### 4.1 语义与可用条件

**撤销 = 反演最近一次投放，且结果必须与"这次投放从未发生"等价。** 因此设硬门槛：

```
可撤销 ⇔ 该投放之后 mesh.current_frame 与 coupled_sim.frame_count 均未变化
        且 accumulated_chem_dt 未变化
        且该投放不是"点火"（spark 无投放物，不可反演）
```

一旦推进过任何一帧（物理或化学），"撤销"按钮置灰，提示：

> 投放后仿真已推进，无法无损撤销。可"移除该投放（不可逆）"或"重置"。

理由见 §2.3：已发生的 RunCells、相溶解、热学与气泡迁移不可反演。**宁可拒绝，也不给假撤销。**

### 4.2 投放台账（P0-1 与 P0-2 的共同地基）

在 worker 内新增 append-only 台账（`_solid_batches` 已有雏形，`gui:1390-1413`，但只覆盖固体且无主键）：

```python
@dataclass(frozen=True)
class PlacementRecord:
    placement_id: int          # 单调递增
    kind: str                  # "fluid" | "solid" | "gas" | "spark"
    frame: int                 # coupled_sim.frame_count
    chem_time: float           # accumulated_chem_dt
    pids: tuple[int, ...]      # 流体/静止颗粒的稳定 id
    fluid_type: int | None
    substance_key: str
    phase_name: str | None
    moles: float
    cell_moles: dict[int, float]
    bubble_ids: tuple[int, ...]
    position: tuple[float, float, float]
```

- `add_particles_request` / `place_substance_request` 成功后**只追加**，失败不记。
- 记录不可变；"移除"不改历史，另记 `removed_at_frame`。
- 这条台账同时是 P0-2 的"投放记录"数据源（§5.1）。

### 4.3 撤销实现（单批 LIFO）

```
undo_last_placement():
  1. rec = 台账中最后一个 kind != "spark" 且未移除的记录
  2. 校验 §4.1 门槛；不满足 → 返回明确拒绝原因
  3. 按 kind 分支：
     fluid → mesh.truncate_particles(rec.pids[0])   # 该批在尾部
             coupled_sim.discard_particle_ids(rec.pids)
     solid → mesh.truncate_static(rec.pids)         # Taichi：静止行在尾部
             coupled_sim.remove_solid_batch(rec)    # 扣回 remaining + kinetics + pending
     gas   → worker._bubbles 移除对应 bubble_ids
             coupled_sim.remove_gas_cells(rec.cell_moles)  # 扣回剩余气相
  4. 若 rec 是台账最后一项：pop；否则标记 removed（中间项只能"移除"不能"撤销"）
  5. emit 空/更新后的 static_solids、bubbles、particles
  6. 返回 UndoReport(removed_particles, removed_moles, message)
```

**化学侧 `discard_particle_ids(ids)`**（新增）：

- `_particle_solutions[ids] = 0`；`_particle_solution_ready[ids] = False`；`_particle_cell_ids[ids] = -1`；
- `_fluid_type_by_id[ids] = 0`；`_liquid_fuel_fraction[ids] = 0`；`fire.clear_ids(ids)`（新增，清 `_ignited/_kindling`）；
- 重算 `_update_particle_mapping()`（0 粒子时映射为空）；
- 不触碰 rm（该批从未参与 RunCells，门槛保证）。

### 4.4 两后端的"截断"原语

**Taichi（主后端）**

```python
def truncate_particles(self, first_pid: int) -> None:
    # 前提：first_pid 之后的流体行就是待删批次，且其后没有更新的投放
    ps.particle_num[None] = first_pid
    ps.fluid_particle_num = int(ps.fluid_particle_num) - n_removed
    sync_particle_data()
```

- 不需要 `_next_pid`：`add_particles` 用 `first = particle_num` 取号，截断后号段会被复用。复用是安全的，前提是 §4.3 的 `discard_particle_ids` 把所有按 id 的状态清干净（solutions/ready/cell/fluid_type/fuel/fire）。这一点必须写进注释。
- 固体批次同理：静止行在尾部时 `particle_num = first_static_pid`，`_static_count -= k`。

**CPU（回退后端）**

- 截断保留粒子的当前位置必须走"快照→position0→reset→回写速度"（与 `add_particles:800-833` 同一机制），否则 `fm.reset()` 会把保留粒子拉回上一次投放时的 `position0`。步骤：
  1. 快照 `pos/vel[0:n]`；
  2. `pos0[:n] = pos[:n]`；
  3. `setNumActiveParticles0(n)`；`fm.reset()`；
  4. `vel[:n] = vel_snapshot`；
  5. `performNeighborhoodSearch()`；`sync_particle_data()`。

### 4.5 不可回退项（必须在 UI 文案里说清）

- rm 内已执行的化学计量（被撤销批次从未参与化学 → 无此项）；
- 已登记的物质组分/SELECTED_OUTPUT 列（`_ensure_substance_components` 的副作用，保留无害）；
- 若门槛被绕过（未来放宽），已溶解固体、已逸出气体、已燃烧燃料均不可追回。

### 4.6 UI

- 快捷键 `Ctrl+Z`（仅 `EMPTY`/`STOPPED` 且门槛满足时生效）；
- 左侧控制区新增"撤销上一次投放"按钮，与"重置"分开；
- 投放时状态栏回显：`已投放 · 第 N 次 · 可撤销`；任一帧推进后改为 `已投放 · 第 N 次 · 已推进，不可撤销`。

### 4.7 验收（A1/A2）

| 编号 | 断言 |
|---|---|
| A1 | 投放 8 粒子 → 撤销 → 粒子数、solutions 行、frame、accumulated_chem_dt 均回到投放前；再投放的 id 与撤销前一致（Taichi 允许 id 复用） |
| A2 | 撤销后其余粒子的 solutions/cell_ids **逐位不变**（numpy `array_equal`）；固/气批次的 remaining 逐位恢复 |

---

## 5. P0-2 删除特定单元：设计

### 5.1 先补可观测性（删除的前置条件）

当前界面**看不出"哪个粒子属于哪次投放、哪个化学单元"**。先做两件事：

1. **投放记录页签**（监控页新增 `QTableWidget`，数据源 = §4.2 台账）：列 = 序号 / 帧 / 类型 / 物质 / 数量(mol) / 粒子数 / 状态（可撤销 / 已推进 / 已移除）/ 操作。
2. **选中联动**：选中一行 → 3D 视图高亮该批粒子 + 其所属化学单元（按 cell 给网格描边或提高该 cell 粒子的亮度）。实现放在 `opengl_widget`，输入是 `(pids, cells)`，不引入新的渲染通道。

> 没有这两步就做删除，等于让用户"闭眼删"。

### 5.2 删除语义按相态

| 相态 | 物理动作 | 化学动作 | 不可追回 |
|---|---|---|---|
| 液体 | 删除该批 pid 对应粒子 | `discard_particle_ids` | 无（该批粒子已参与过的 RunCells 结果留在其他粒子的聚合里，属共享状态） |
| 固体 | 删除 static 颗粒（Taichi） | 扣回该批 `remaining`（inventory + kinetics + pending 标记） | 已溶解摩尔数 |
| 气体 | 删除 bubble 记录 | 扣回 bubble `remaining_components` 对应 cell 库存 | 已逸出/已反应摩尔数 |
| 点火 | — | — | 整体不可移除（只能重置） |

删除报告必须回报三行数：`移除粒子数 / 移除剩余摩尔数 / 不可追回摩尔数`。

### 5.3 任意删除的实现（重建 + 重映射）

CPU 的 id=行号、Taichi 的 pid=行号分配都决定了**不能在数组中间直接删行**。v1 用"重建 + 重映射"：

```
remove_placement(placement_id):
  1. 收集存活集合：所有未移除批次的 (位置, 类型, 流体/静止)
  2. mesh.clear_all()
  3. 按原顺序重新 add_particles / add_static_particles
     → 得到 old_pid → new_pid 双射
  4. coupled_sim.remap_particle_ids(mapping)   # solutions/ready/cell/fluid_type/fuel/fire 全部换行
  5. worker._solid_batches 的 ids/pos_by_pid/vel_by_pid 同步换键
  6. 标记该批次 removed；重发渲染数据
```

- 代价 O(N)，一次点击一次；20000 粒子量级可接受。
- **必须显式重映射**（D3）：漏掉任何一个按 id 索引的数组都会张冠李戴。建议实现完加一个 `_assert_id_consistency()`（行数 == max_id+1、ready 与 solutions 行数一致、fire 容量足够）。
- Taichi 若未来要省这次重建，可在 `particle_system.py` 加一个 compaction kernel（保留 pid、把存活行前移），但那是优化，不是 v1 必需。
- 固体重建需要把每批的 `boundary_radius` 存进台账（当前 `_solid_batches` 没存，`gui:1364-1367` 用完即丢）——这是实现前必须补的数据。

### 5.4 验收

| 编号 | 断言 |
|---|---|
| A2-a | 删除中间某批液体：其余粒子 id 全换但 solutions/cell_ids 跟随重映射正确（按物质浓度抽查逐位相等） |
| A2-b | 删除固体：只剩该批 remaining=0 的项被清；其他批次 remaining 逐位不变 |
| A2-c | 删除气体：气泡数、cell 气相库存按 remaining 精确扣减；已逸出部分出现在"不可追回"报告里 |
| A5 | 删除后台账、inventory 表、3D 视图三者一致 |

### 5.5 工作量

| 项 | 人日 |
|---|---|
| 台账 + 投放记录页签 + 选中高亮 | 1.5–2 |
| `discard_particle_ids` / `remove_solid_batch` / `remove_gas_cells` | 1 |
| 重建 + 重映射（两后端） | 2–3 |
| 测试 | 1 |
| 合计 | **5–7**（其中"删除任意批次"占大头，可先交付"删除最后一批 + 移除剩余物"） |

---

## 6. P1 设计：文档与代码契约治理

### 6.1 三条硬规则

1. 每篇 `.md` 头部必须有：`> 状态：current（对齐代码 2026-12-XX, HEAD xxxxxxx）` 或 `> 状态：superseded by <file>`。
2. **参数只写变量名，不抄数字**（如"见 `config.py:SSFR_BLUR_SIGMA`"）。抄数字必漂移，这是 SSFR 四篇互相矛盾的根因。
3. 任何"已修复"结论必须附一条**可执行**的复核命令与期望输出，否则按"未修复"处理。

### 6.2 目录收口

- 新建 `docs/INDEX.md`：12 篇 root md 逐篇标注状态、对齐日期、负责人。
- 6 篇过程叙述（`GUI_FLASH_FIX_SUMMARY`、`SSFR_OPTIMIZATION_APPLIED`、`SSFR_RENDERER_FIX`、`SSFR_THICKNESS_UPGRADE_SUMMARY`、`SSFR_BILATERAL_OPTIMIZATION_SUMMARY`、`DEPTH_TEXTURE_SAVE_GUIDE`）合并进 `CHANGELOG.md`，原文移入 `docs/archive/`。
- 4 篇 SSFR 合成一篇 `docs/SSFR_PARAMS.md`，参数用表格引用 `config.py` 变量名。
- `HANDOVER_2026-11-14.md` 头部加"历史档案"声明，不再当现状说明书。

### 6.3 十二条逐条处置

| # | 处置 |
|---|---|
| 1 | 4 篇 SSFR 合并；参数改为引用 `config.py` |
| 2 | 以代码为准重写"MRT/独立 Pass"描述（先读代码再下结论，不要选一篇抄） |
| 3 | 删除"奇数次滤波"修复叙述（分支不可达），或把 `SSFR_FILTER_INTERVALS` 改成奇数并给出实测收益——二选一 |
| 4 | 文档改 `_save_depth_texture(name)` |
| 5 | 修代码：`scenario_combo.addItem(name, key)` + `findData(key)`；或删文档中的 `--scene` 宣传 |
| 6 | 文档改为"默认 8、可调 1–20000、容量不足硬失败" |
| 7 | 补 `requirements-dev.txt` + `pytest.ini`（§7.2），把"296 collected"写进 README 验证段 |
| 8 | 文档删除"无 git"历史；补"工作树必须干净才能重构"的纪律 |
| 9 | 文档标注该竞态已修，并写明"所有权移交 worker，不得改回直接调用" |
| 10 | 改 `phreeqc_config.py:1017` 文案为 `find_phreeqc_database()` 的实际结果；`phreeqc_merged.dat` 是运行时真源、`phreeqc.dat` 是骨架/测试基线（见 §6.4） |
| 11 | 删除对 `prompt.txt` / `test_ssfr_fix.py` / `test_gui_fix.py` 的引用；`.old/` 引用保留但标注"归档，不参与构建" |
| 12 | README_en 改"CPython 3.12 x64 wheel；其他平台自行编译或设 `DEFAULT_NTHREADS=1`"；moderngl/taichi/phreeqcrm 标注为硬依赖 |

### 6.4 数据库单一真源（收口方案）

现状是正确的，只剩文案脏：

- `find_phreeqc_database()`（`phreeqc_config.py:205-217`）：`phreeqc_merged.dat` → `phreeqc.dat`（error 日志）→ 系统路径（error 日志）。**保留**。
- `utils.py:34-46`：`DATABASE_PATHS` 已改为从 `phreeqc_config` 派生。**保留**（第三个真源已消除）。
- 需要改的只有：`phreeqc_config.py:1017` 的错误文案；`utils.py` 上方可能残留的"双真相"注释（`:33-38` 已写修复说明，核对后保留一段即可）。
- 测试侧：所有测试必须经 `find_phreeqc_database()` 取库，禁止硬写 `phreeqc.dat`（否则又回到"运行时 merged、pytest 骨架"的双源）。

### 6.5 工作量

文档收口 1.5–2 人日；数据库文案 0.5 人日。

---

## 7. P2 设计：工程基座

### 7.1 并发策略收口

- 删除 `_physics_lock`、`_physics_thread`、`_physics_running`、`_physics_result_ready`、`_physics_budget_ms`（`mesh_system.py:322-327`，全部零引用）。
- 在 `MeshSystem` 与 `SimulationWorker` 类注释各写一句：**"并发策略 = 所有权移交 worker 线程，不使用锁"**。
- 禁止后人"照锁加 acquire"：加锁会让 worker 内的 `add_particles` 阻塞主线程 `paintGL`，与现有模型互斥。

### 7.2 测试可执行化

1. 新增 `pytest.ini`：

```ini
[pytest]
testpaths = .
norecursedirs = .venv .old SPlisHSPlasH __pycache__ modular_mesh_system/core/sph_taichi/__pycache__
addopts = -q
```

这一步把当前的 `1 collection error` 消掉（错误来自 vendored 的 `SPlisHSPlasH/extern/pybind/tests`，不是本项目代码）。

2. 新增 `requirements-dev.txt`：`pytest>=8`、`pytest-timeout`。
3. `scripts/verify.ps1`（或 Makefile）三件套：
   - 导入自检（`python -c "import coupled_chemistry_physics_gui"`）；
   - `python -m pytest`（期望 296 收集、0 error）；
   - 60 帧 headless 冒烟（无 GUI，stub mesh）。
4. 两个红测试（空单元 `0.0` vs `-1.0` 哨兵）先定契约再改断言——评审说得对，"不要为了变绿改断言"。

### 7.3 输出目录与日志（当前最脏的一处）

实证：`chemical_warnings.log` 已 **151.5 MiB**（本仓库根），`coupled_simulation.chem.txt` 7 KB、`coupled_simulation.log.txt` 0 B。`phreeqc_config.py:83` 的 `FileHandler("chemical_warnings.log")` 用相对路径，随 cwd 漂移，且无轮转。

方案：

- 新增单一配置 `output_dir`：默认 `%LOCALAPPDATA%\PhreeGUI\`，环境变量 `PHREEGUI_OUTPUT_DIR` 覆盖；
- 所有输出从它派生：`SetFilePrefix(str(output_dir / "coupled_simulation"))`、日志、`DEPTH_SAVE_PATH`；
- 日志改 `RotatingFileHandler(maxBytes=32*1024*1024, backupCount=3)`；
- 删除所有 `chdir`；仓库根不再产生运行时文件（现有 3 个文件加进 `.gitignore` 并删除）。

### 7.4 死代码

- 删除 `utils.INITIAL_SOLUTIONS`、`utils.assign_initial_solutions()`、`utils.initialize_phreeqcrm()`（生产零调用，仅 `.old/` 引用；`.old/` 不参与构建）。
- 删除后跑一遍 `pytest` 确认无 import 断裂。

### 7.5 `--scene`

`run_modular_system.py:64-67` 改 `findData(args.scene)`（配合 §6.3 第 5 条的 `userData=key`），或从文档删除该参数。二选一，不要保留"静默失效"。

### 7.6 工作量

| 项 | 人日 |
|---|---|
| pytest.ini + requirements-dev + verify 脚本 | 0.5 |
| 输出目录 + 日志轮转 + 清仓库根 | 1 |
| 死代码/假锁/--scene | 0.5 |
| CI（可选） | 0.5 |
| 合计 | **2–3** |

---

## 8. 拆分 5325 行主程序：可行性评估

### 8.1 量化现状

| 块 | 行范围 | 行数 | 备注 |
|---|---|---|---|
| 模块头/工具 | 1–330 | 330 | `_force_utf8_streams`、`ChemicalScenario`、`ChemistryVisualizationWidget`（150–330，181 行） |
| `SimulationWorker` | 331–2437 | **2107** | 63 个方法；19 处 `main_window` 引用（2 处取 `rm`、11 处直接取 `mesh_system`、其余为 `hasattr`/`None` 检查） |
| `MolaritySpinBox` | 2438–2449 | 12 | 可随面板走 |
| `CoupledSimulationMainWindow` | 2450–5289 | **2840** | 71 个方法 |
| ├ 物质库 dock | 2709–2936 | 228 | 纯 UI + 信号 |
| ├ 左侧面板（控制/场景/化学/监控） | 2937–3955 | **1019** | `create_control_tab` 289、`create_monitoring_tab` 203、化学页 224、物质处理 96 |
| ├ 右侧面板 | 3990–4494 | 505 | 其中 `QOpenGLWrapper` 4009–4472 = **464 行** |
| ├ 线程装配 | 4537–4659 | 123 | 信号连接表，天然适合做 composition root |
| └ 槽函数 | 4660–5289 | 630 | 运行控制/场景/数据槽 |
| `main()` | 5290–5325 | 36 | 可移到 `app.py` |

对比：`coupled_simulation.py` 4632 行、`opengl_renderer.py` 1898 行、`phreeqc_config.py` 1045 行、`mesh_system.py` 936、`taichi_mesh_system.py` 875。

### 8.2 依赖审计（决定拆分顺序）

1. **`QOpenGLWrapper`（464 行）已具备无痛提取条件**：
   - 构造函数只吃 `renderer, mesh_system`（`gui:4016`）；
   - 只定义 3 个信号：`particles_requested`、`substance_requested`、`substance_key_changed`；
   - 类内无 `main_window`、无 `parent().parent()`；只用模块级 `np/math/CONFIG/substances/logger`，全部可随文件迁移。
2. **`SimulationWorker`（2107 行）只差一层依赖注入**：
   - 19 处 `main_window` 引用全部是 `mesh_system` 与 `rm`（`:465,491,516-517,554,596,600,621,1105,1266,1568,1720,1940,2098`）；
   - 主窗口创建顺序已保证注入可行：`init_ui()` 建 `mesh_system`（`:4005`）→ `initialize_chemistry_system()` 建 `rm`（`:4512`）→ `setup_simulation_thread()`（`:4537`）；
   - 构造改 `SimulationWorker(mesh_system=..., rm=...)`，内部 `self.main_window` 全删；`test_gui_worker_settings.py` 通过 `gui.SimulationWorker` 引用，主模块保留一行 re-export 即可不破测试。
3. **面板**：各 `create_*` 方法只依赖 `self` 上的控件引用与信号，可用"builder 函数收 `window` 参数"或独立 `QWidget` 子类，逐步迁出；`MolaritySpinBox` 随之。
4. **主窗口剩下的核心**：`__init__` 装配、`setup_simulation_thread` 信号表、约 630 行槽函数（数据→UI 的胶水）。这 ~800 行留作 composition root 是合理的。

### 8.3 分阶段方案

> 前置 Phase 0：**先提交/建分支**（当前 91 项未提交），加 `pytest.ini` 与冒烟脚本，记录"改动前基线"。没有基线就不拆。

| 阶段 | 产物 | 主文件行数 | 验证 | 风险 |
|---|---|---|---|---|
| **P1 重置先行** | §3 的 `reset_all`/`clear_all`/状态机，**原地改**（不拆） | ~5350 | A3/A4/A5 + 手动冒烟 | 低；先修 P0 再做结构，避免拆完又改 |
| **P2 提取 wrapper** | `gui/opengl_widget.py`（464 行）；`create_right_panel` 只留 `import` + 实例化 + 连接 | ~4870 | 点击/拖拽/滚轮/选物质/持续生成；3 个信号仍通 | 低；纯移动，无逻辑改动 |
| **P3 提取 worker** | `gui/simulation_worker.py`（2107 行）；构造注入 `mesh_system`/`rm`；主模块 `from ... import SimulationWorker` re-export | ~2770 | `test_gui_worker_settings.py` 全绿 + 真机启动/点击/暂停/重置 | 中；信号定义与 `moveToThread` 顺序不能动；`main_window` 漏改会在运行期才炸 |
| **P4 拆面板** | `gui/panels/{substance_dock,control_tab,monitoring_tab,chemistry_tab,right_panel}.py`、`gui/widgets/`（约 1100–1300 行迁出） | **~1500–1700** | 每个页签逐项冒烟；参数联动（浓度滑块/场景切换/晶粒半径） | 中；控件引用多，按"整页签迁移"而非"按方法迁移"降低漏改 |
| **P5 撤销/移除落地** | 在 P3 之后的 `worker.py` + `coupled_sim` 新增模块里实现（§4/§5） | 不变 | A1/A2 | 中；涉及两后端与 id 重映射 |
| **P6（可选）** | `coupled_simulation.py` 拆 `chem_field.py` / `phase_inventory.py` / `thermal_glue.py` | — | 化学测试 + 真机 | 高；建议放到最后，非必须 |

**顺序理由**：先修 P0-3（局部、收益最大）→ 提 wrapper（零逻辑风险、验证拆分流程）→ 提 worker（依赖注入已就绪）→ 拆面板（低风险但琐碎）→ 最后做撤销/移除（需要新模块承载）。不要把"拆分"和"功能"混在同一个 PR。

### 8.4 拆分后目录（建议）

```
gui/
  __init__.py
  main_window.py          # CoupledSimulationMainWindow（装配 + 槽）
  simulation_worker.py    # SimulationWorker
  opengl_widget.py        # QOpenGLWidget 子类（原 QOpenGLWrapper）
  panels/
    substance_dock.py
    control_tab.py
    chemistry_tab.py
    monitoring_tab.py
    right_panel.py
  widgets/
    molarity_spinbox.py
    concentration_viz.py  # 原 ChemistryVisualizationWidget
coupled_chemistry_physics_gui.py   # 入口薄壳：main() + re-export（兼容测试/run_modular_system）
```

### 8.5 拆分纪律（防止拆出回归）

1. **一步一个 PR，纯移动不夹带逻辑改动**；移动后 diff 应只有缩进/import/`self.` 前缀变化。
2. 每个阶段结束跑：`pytest`、60 帧冒烟、手动五连（启动→点击→暂停→继续→重置→关闭）。
3. Qt 类迁移时 `Signal` 必须留在类体内；`moveToThread` 之前完成所有 `connect`（现状 `setup_simulation_thread:4537-4659` 的顺序照搬）。
4. **不要**为了拆分引入 mediator/event bus；现有信号就是总线。
5. `main_window` 引用替换成注入后，加 `assert self.mesh_system is not None` 之类护栏，让漏改在构造期就炸，而不是运行到点击时才炸。

P2（wrapper）落地实况（2026-12-04 已做）：

- `QOpenGLWrapper` 当时**不是顶层类，而是嵌在 `create_right_panel()` 里的方法内嵌套类**（旧行 4193-4645，缩进 12 空格），§8.1 那张表把它写成"右侧面板里的 464 行"低估了形态。做法：整块反缩进 12 空格搬到 `gui/opengl_widget.py`，主文件在顶部那个 `try: ... MODULAR_MESH_AVAILABLE = True` 的保护块里 `from gui.opengl_widget import QOpenGLWrapper`——网格系统导不进来时仍旧走"3D渲染模块不可用"的占位面板，降级路径一字未动。
- **纯移动是可证的**：把搬走的 453 行与新旧两处分别 parse 成 AST 比对，`ast.dump` 输出逐字节相同（各 90064 字符）。这不是"我看了一下没改"，是机器判等。
- 类体内那段讲"三个 `_initialize_*_chemistry` 方法为何被删"的历史注释跟着类一起走了——它讲的是化学播种的来历，留在面板装配函数里只会变成孤儿注释。
- 新增回归 `test_gui_worker_settings.py::TestModuleSplitKeepsOneDefinition`：钉"主文件用的类 `is` 新模块里那个对象"+"主文件源码里不得再出现 `class QOpenGLWrapper`"+"行数 < 5400"。三条都验过有牙（把类替换成另一个对象后确定性 FAILED）。
- 结果：主文件 5713 → **5248 行**，`gui/opengl_widget.py` 502 行；全量 `pytest` 398 passed、整机验收 `test_reset_acceptance.py` ALL PASS、`scripts/verify.py` ALL PASS。**注意 §8.1 的行数表是按拆分前的 5325 行写的，已经过期**，P3/P4 开工前应重测行范围（见 §6 文档治理）。

P3（worker）落地实况（2026-12-04 已做）：

- `SimulationWorker` 搬到 `gui/simulation_worker.py`（**2294 行**），主文件 5248 → **2989 行**。这一步**不是纯移动**：worker 原本靠 `self.main_window` 反向抓依赖，必须换成构造注入，所以 P2 那种"`ast.dump` 逐字节判等"在这里先天做不到，判等方式改成"结构 + 归一后判等"（见下）。
- **机器判等（探针 `_scratch_w34_astdiff.py` / `_scratch_w34_normdiff.py`，提交前删除）**：类体方法 66 → 68 个且次序保持，新增的只有 `_current_rm`、`_require_mesh` 两个 helper；31 个类变量的 AST 逐字节相同；把"依赖取法"做同义归一（旧 `self.main_window.mesh_system` / 新 `self.mesh_system` 与 `self._require_mesh(...)` 记作同一个记号，旧 `getattr(窗口,'rm',None)` / 新 `self._current_rm()` 同理）之后，**66 个老方法里 58 个方法体 AST 逐字节相同**，剩下 8 个逐个 diff 全部落在依赖取法那几行：`__init__`（签名换成 `mesh_system=` / `rm_provider=`），`_setup_phreeqcrm_for_coupled_sim`、`initialize_simulation`、`reset_all`、`_simulation_step`、`lazy_initialize_simulation`、`start_simulation`、`add_particles_request`（后者的 `raise RuntimeError('网格系统未初始化，无法添加粒子')` 上移进 `_require_mesh("无法添加粒子")`，文案一字未改）。没有任何一处在移动之外改了算法。
- **注入形状与 §8.2 的预言不同，这里是记账点**：§8.2 写的是 `SimulationWorker(mesh_system=..., rm=...)`，实际是 `SimulationWorker(mesh_system=..., rm_provider=lambda: ...)`。原因：19 处 `main_window` 引用里 17 处只是绕路要 `mesh_system`（构造期就有），另外 2 处要 `rm`，而 `rm` 要等 `initialize_chemistry_system()` 才创建——构造那一刻它是 `None`，存对象会缓存出一个过期的 `None`，所以给的是"现在能把 PhreeqcRM 给我吗"的可调用对象，每次用重新问一次（旧代码每次 `getattr(窗口, 'rm', None)` 就是这个语义）。物理后端用 `_require_mesh(doing)` 护栏，漏注入在第一次真用到时炸出"网格系统未初始化…"，不拖到点击时才炸。
- 顺手收掉的一处重复：主文件里那四段"可选导入 + 失败降级"的 `try/except` 抽成 `gui/deps.py`（**68 行**），主窗口和 worker 共用同一批降级规则，不会再各拆一份就走偏。**一个行为差异明确记账**：以前某段导入失败时，那几个名字在主模块里压根不存在（访问即 `NameError`）；现在是 `None`。这个差异只在"依赖装不上"的降级路径上可见，正常路径无影响。
- **事故一次（教训值得留在文档里）**：第一次搬类体时，两个 helper 用 `# 异步执行相关` 这条注释当插入锚点，结果注释在 `__init__` 体内，helper 连带 `return self.mesh_system` 把 `__init__` 尾巴截断，后半段（`pending_initialization` / `initialization_timer` / `_default_settings`）全成死代码 —— 现象是 `AttributeError: 'SimulationWorker' object has no attribute 'initialization_timer'`，整机验收卡在"化学系统没就绪"（180 s 超时），`pytest` 14 failed + 14 errors。搬类体时锚点要用**下一个 `def` 行**，不要用注释。修好后用 AST 复核 `__init__` 覆盖 73–174 行、三个字段都在。
- 测试侧同步：`test_coupling.py` / `test_phase_transitions.py` / `test_solid_particles.py` / `test_gui_worker_settings.py` 里的假主窗口 `SimpleNamespace(mesh_system=...)` 直接改成 `mesh_system=...`（不再需要假窗口这层壳），MethodType 绑定名单里补 `_require_mesh`。新增 3 条守卫测试钉住"类只在新模块里定义一次、主文件用的是同一个对象、worker 源码里不得再出现 `self.main_window`、可选导入只住在 `gui/deps.py`"，每条都做过反向验证（把类换掉/名字塞回去会确定性 FAILED）。
- 副作用一个，翻日志的人会撞上：`logger = logging.getLogger(__name__)`，日志行前缀从 `coupled_chemistry_physics_gui` 变成 `gui.simulation_worker`。
- 结果：主文件 **2989 行**，`gui/simulation_worker.py` 2294 行 + `gui/deps.py` 68 行；全量 `pytest` **401 passed**（比 P2 时多 3 条 = 新增守卫测试）、`test_reset_acceptance.py` **ALL PASS**、`scripts/verify.py` **ALL PASS**。
- **P4 顺手要收的残留**：worker→界面的数据信号（`particles_updated`、`inventory_updated`、`particle_flame_updated`、`simulation_updated`、`simulation_initialized`、`status_message`）仍是默认 `AutoConnection`，本机实测解析成 Direct；只有 `static_solids_updated`、`gas_bubbles_updated`、`reset_completed` 三个是显式 Queued（§3.3 实测修正那条）。拆面板会把信号连接表搬动，届时一并处理。

P4（面板）落地实况（2026-12-04 已做）：

- 拆出 **8 个模块 + 2 个包 `__init__`**（合计 1308 行），主文件 2989 → **1938 行**（`wc -l`）。迁出的是 11 段模块级/方法级代码共 **1090 行原文**，行号范围逐条记在每个新模块的文件 docstring 里：
  | 新模块 | 行数 | 搬出去的东西（主文件原行号） |
  |---|---|---|
  | `gui/widgets/concentration_viz.py` | 197 | `ChemistryVisualizationWidget`（123-302，180 行） |
  | `gui/widgets/molarity_spinbox.py` | 20 | `MolaritySpinBox`（305-314，10 行） |
  | `gui/panels/substance_dock.py` | 207 | `create_substance_dock`（625-755）+ `create_concentration_group`（1456-1485）+ `SUBSTANCE_PHASE_TABS` 常量 |
  | `gui/panels/control_tab.py` | 324 | `create_control_tab`（932-1225，294 行，最大的一块） |
  | `gui/panels/chemistry_tab.py` | 103 | `create_chemistry_tab`（1263-1344） |
  | `gui/panels/left_panel.py` | 142 | `create_left_panel`（853-930）+ `create_scenario_tab`（1227-1261） |
  | `gui/panels/monitoring_tab.py` | 207 | `create_monitoring_tab`（1492-1671） |
  | `gui/panels/right_panel.py` | 97 | `create_right_panel`（1912-1948）+ `create_placeholder_panel`（1878-1910） |
- **判等方式第三式**（P2 是"纯移动 → `ast.dump` 逐字节"，P3 是"注入同义归一后判等"，P4 两者都不适用，因为方法变了形状）：先做**文本级改名**（`\bself\b`→`window`、`self.create_x()`→`build_x(window)`、`def create_x(`→`def build_x(`，注释与字符串原样保留），再和**AST 级同改名**（`RenameSelf` 访问器）的原文做 `ast.dump` 比对，**11 段全部逐字节相同**。这条路能抓出字符串被改坏，因为 `Constant` 节点进 AST；`RenameSelf` 必须重写 `Call` 节点（把 `func` 换成 `Name(build_x)` 并把实参 `window` 追加进去），只重写 `Attribute` 会把注入的实参丢掉、9 段一起判不等（第一轮实测）。脚本 `_scratch_p4_move.py`（提交前删）任何一段判不等就**整批不落盘**，避免"方法已换成委托、方法体却没搬走"这种半截状态。
- **刻意不做的事：控件不搬家**。`build_control_tab(window)` 造出来的控件仍然挂在主窗口身上（`window.start_btn`、`window.heater_power_spin`…），因为读它们的下游有约 40 处（`_capture_control_settings`、`_restore_device_controls`、`_apply_ui_state`、各槽）。若把控件收进面板对象，这一步就从"移动"变成"改协议"，P2/P3 那种机器判等立刻失效，回归面一下子铺满整个界面层。主窗口只留一行委托（`def create_control_tab(self): return build_control_tab(self)`），**必须保持可 `patch.object`**——`test_gui_worker_settings.py:242/244` 就是在 patch 这些方法名，委托写成别名赋值会把测试静默变成假绿。
- 面板模块**不得反向 import 主模块**（否则 import 环）。`SUBSTANCE_PHASE_TABS` 跟着 `substance_dock.py` 走，主文件反过来 import 回来；`ChemistryVisualizationWidget` 在主文件继续 re-export（`test_gui_worker_settings.py` 按 `gui.ChemistryVisualizationWidget` 取它），`MolaritySpinBox` 没有外部使用者就不留名字。清掉 35 条搬走之后失效的 import。
- 守卫测试两条：P2 那条改成对着 `gui.panels.right_panel` 判等（`right_panel.QOpenGLWrapper is opengl_widget.QOpenGLWrapper`）并把行数阈值从 5400 收紧到 **2100**；新增 `test_panel_builders_live_in_their_own_modules_and_main_only_delegates`，钉"每个 builder 只在自己的模块里定义一次 + 主窗口的委托方法体必须是一条 `return`（先滤掉 docstring 再数语句）+ 面板源码里不得再出现 `def create_xxx` + 面板模块不得 import 主模块（AST 级扫描，不是子串匹配）"。三条都做了反向验证：面板反向 import、委托里多塞一条语句、面板里留一份同名副本，各自确定性 FAILED（前两轮守卫自己先假绿过：一次是子串命中了 docstring，一次是把 docstring 数成一条语句）。
- 副作用记账：`gui/panels/right_panel.py` 自带 `logger = logging.getLogger(__name__)`，占位面板那几行日志前缀从 `coupled_chemistry_physics_gui` 变成 `gui.panels.right_panel`。
- **顺手修掉一个门禁缺陷**（不属于拆分，但挡了路）：`scripts/verify.py::_run` 用 `text=True` 却没给 `encoding`，这台 GBK 机器上 pytest 输出里的非 GBK 字节让 reader 线程抛 `UnicodeDecodeError`，stdout 变 `None`，该步**永远 FAIL**——实测连"403 passed"那次也被判 FAIL。补 `encoding="utf-8", errors="replace"` 后门禁才第一次报出真实的 ALL PASS。这条对任何在本机跑子进程脚本的人通用。
- **§8.6 那条"顺手收 AutoConnection 残留"没做**：这些信号与界面的 `connect` 全在 `setup_simulation_thread` 里，而 P4 按 §8.1 的边界只搬"造控件"、主窗口保留"装配 + 槽"，连接表一行都没动，所以既没有被搬动也没有强制它改的机会。它仍是记账中的残留，改法（结果/完成类信号显式 `QueuedConnection`）留给下一刀，判据照 §3.3 的负例写法。
- 结果：主文件 **1938 行**；全量 `pytest` **403 passed, 2 warnings, 22 subtests passed**（比 P3 时多 2 条 = 新增/改写的守卫）、`scripts/verify.py` **ALL PASS**（含 60 帧真 CUDA + 真 PhreeqcRM 冒烟：`frame=60 n_particles=27 化学步 5 次 chem_time=0.095 s`）。
- **一次偶发要记账**：`test_reset_acceptance.py` 的 `worker.heater_power_w` 断言在全量跑下挂过一次。A/B 证据：P4 前的树 401 passed 0 挂；P4 后整机验收单跑首挂、随后 3 次全绿；P4 全量连跑两次都是 403 passed / exit 0。再用桩化 headless 探针证明下发链本身正确（重置发出 `[(1234.0, 1.0, False), (300.0, 1.0, False), (300.0, 1.0, False)]`，镜像回 300.0，控件 300.0）。结论是**加载下的事件投递时序抖动、P4 之前就存在**，不是拆出来的回归；别把它当新 bug 追。
- **和路线图的差距要明说**：§9 第 5 周的出口标准写的是"主文件 ≤1700 行"，实际 **1938 行**。差额全在 §8.1 表里标注"留在主窗口"的那部分——装配、槽、`UiState`、信号表、`_capture/_restore` 成套读写。要继续减行得先决定"槽是否也跟着面板走"，那是协议改动，不在 P4 的"纯移动"许可范围内。

### 8.6 工作量与收益

| 阶段 | 人日 |
|---|---|
| Phase 0 基线 | 0.5 |
| P2 wrapper | 0.5–1 |
| P3 worker | 2–3 |
| P4 面板 | 3–4 |
| 合计（不含 P1/P5 功能） | **6–8.5** |

收益：主文件 5325 → ~1600 行；worker/wrapper 可单测；P0 修复与后续功能不再在 5000 行文件里"盲改"；代码评审可按模块进行。

---

## 9. 路线图（建议顺序）

| 周 | 内容 | 出口标准 |
|---|---|---|
| 第 1 周 | Phase 0 基线 + P0-3 重置（§3） | A3/A4/A5 通过；重置后能正常再投放再跑 |
| 第 2 周 | P2 wrapper + P3 worker 提取 | 主文件 ≤2800 行；`test_gui_worker_settings` 全绿；真机五连通过 |
| 第 3 周 | 台账 + 撤销（§4）+ 投放记录页签 | A1/A2 通过；Ctrl+Z 可用 |
| 第 4 周 | 移除/删除（§5）+ P1 文档收口启动 | A2-a/b/c 通过；`docs/INDEX.md` 上线 |
| 第 5 周 | P4 面板拆分 + P2 工程基座（§7） | 主文件 ≤1700 行；`pytest.ini` 0 error；日志轮转生效 |
| 可选 | P6 `coupled_simulation` 拆分 | 化学测试全绿 |

总计约 **20–25 人日**（关键路径是重置 + 任意删除的重映射）。

---

## 10. 需要用户裁决的问题

1. **撤销在"已推进"后的语义**：按本设计严格拒绝（推荐），还是允许"移除剩余物"并明确标注不可逆？（影响 §4 工作量 2 人日）
2. **CPU 后端的能力上限**：接受"CPU 只支持 LIFO 撤销 + 重建式删除"（推荐），还是 CPU 不提供删除？
3. **重置是否保留设备配置**：保留加热器/容器/燃烧/火焰/浓度设置，只清"杯中物"（推荐）；还是连设置一起恢复默认？
4. **重置后相机**：保持当前视角（推荐）还是复位？现有 `reset_camera_view` 独立可用。
5. **任意删除的 pid 重排**：接受"重建后 pid 全变、内部显式重映射"（推荐，实现简单）；还是要求 pid 永久稳定（需要在 Taichi 侧写 compaction kernel，工作量 +2–3 人日）？
6. **`phreeqc_merged.dat` 的定位**：确认"运行时唯一真源 = merged；`phreeqc.dat` 仅骨架/测试基线"（推荐），并据此改 `phreeqc_config.py:1017` 文案。
7. **拆分节奏**：是否接受"先修 P0-3，再拆 wrapper/worker，最后做删除"的排期（推荐）；还是要求先完成全部拆分再修 P0？
8. **环境写入**：`output_dir` 默认放 `%LOCALAPPDATA%\PhreeGUI`（推荐）还是放项目内 `output/`？

---

## 11. 附录

### A. 复核命令（PowerShell，全部可在 5 分钟内跑完）

```powershell
# 1) 三个 P0 的零命中证据
Get-ChildItem -Recurse -Filter *.py | Where-Object { $_.FullName -notmatch '\\.venv\\|\\.old\\|SPlisHSPlasH' } |
  Select-String -Pattern 'def undo|remove_particle|delete_particle|worker_reset_requested'   # 期望：无输出

# 2) 重置只清 UI
Select-String -Path coupled_chemistry_physics_gui.py -Pattern 'def reset_simulation' -Context 0,40

# 3) 死字段
Select-String -Path modular_mesh_system\core\mesh_system.py -Pattern '_physics_lock|_physics_thread|_physics_result_ready'

# 4) 测试基线
.\.venv\Scripts\python.exe -m pytest --collect-only -q     # 当前：296 tests collected, 1 error（vendored 路径）

# 5) 工作树
git status --porcelain | Measure-Object -Line                # 当前：91

# 6) 日志体积
Get-Item chemical_warnings.log | Select-Object Length        # 当前：158,897,176

# 7) 数据库文案与解析顺序
Select-String -Path phreeqc_config.py -Pattern 'REPO_MERGED_DATABASE_PATH|唯一真源是仓库根'
```

### B. 验收测试草案（只描述断言，不落代码）

```python
# test_reset_worker.py（headless, stub）
def test_reset_all_clears_and_acks(worker_with_stubs):
    worker_with_stubs.reset_all()
    assert worker_with_stubs.is_running is False
    assert worker_with_stubs._solid_batches == []
    assert worker_with_stubs.mesh.clear_all_called == 1
    assert worker_with_stubs.coupled_sim.reset_state_called == 1
    # 空信号 + ack 的发射顺序
    assert worker_with_stubs.emissions[-1][0] == "reset_completed"

def test_reset_all_tolerates_missing_coupled_sim(worker_without_sim):
    worker_without_sim.coupled_sim = None
    worker_without_sim.reset_all()          # 不得抛异常
    assert worker_without_sim.emissions[-1][0] == "reset_completed"

def test_ui_ignores_stale_frames_before_ack(window):
    window._on_particles_updated(np.ones((8, 3)))   # 模拟重置前旧帧
    window._on_reset_completed(True, "")
    assert window.particle_label.text() == "0"
    assert window.opengl_renderer.particle_count == 0

# conftest 里提供 pytest.mark.slow 的真机集成用例（taichi + rm）
def test_reset_returns_to_initial_background(fresh_sim):
    fresh_sim.add_particles(np.zeros((8, 3)) + 0.01, fluid_type=1)
    for _ in range(5):
        fresh_sim.step()
    fresh_sim.reset()
    assert fresh_sim.particle_count() == 0
    assert fresh_sim.frame == 0
    assert fresh_sim.accumulated_chem_dt == 0.0
    assert fresh_sim._particle_solutions is None
    fresh_sim.step()                        # 不得复活旧粒子
    assert fresh_sim.particle_count() == 0
```

### C. 关键行号索引（当前工作树）

| 主题 | 位置 |
|---|---|
| Worker 类 | `coupled_chemistry_physics_gui.py:331-2437` |
| 投放槽 | `:1095`（流体）、`:1252`（物质） |
| 固体批次台账雏形 | `:1390-1413` |
| 重置按钮 | `:3036` |
| 库存表 | `:3581-3584` |
| 嵌套 wrapper | `:4009-4472`（实例化 `:4478`） |
| 线程装配 | `:4537-4659` |
| 主窗口按钮逻辑 | `:4791`（开始）、`:4810`（暂停）、`:4817`（停止）、`:4841`（重置） |
| 粒子渲染回调 | `:5140` |
| ChemField 清空 | `coupled_simulation.py:211` |
| 状态清单 | `coupled_simulation.py:292-509` |
| 化学时钟 | `coupled_simulation.py:1626` |
| 相块清空常量 | `coupled_simulation.py:63`、`:1778-1870` |
| 背景平衡初始化 | `coupled_simulation.py:2147` |
| `initialize()` | `coupled_simulation.py:2263` |
| `step()` | `coupled_simulation.py:4388` |
| 化学步时间口径 | `coupled_simulation.py:3656` |
| 假锁/死字段 | `mesh_system.py:322-327` |
| CPU 加粒子快照 | `mesh_system.py:800-843` |
| CPU 静硬失败 | `mesh_system.py:886-897` |
| Taichi 墙计数 | `taichi_mesh_system.py:271` |
| Taichi 同步/导出 | `taichi_mesh_system.py:732-815` |
| Renderer 空处理 | `opengl_renderer.py:909-923` |
| 数据库解析 | `phreeqc_config.py:205-217` |
| 数据库错误文案（待改） | `phreeqc_config.py:1017` |
| `--scene` | `run_modular_system.py:64-67` |

### D. 值得保留的做法（重构时不要丢）

- D4 硬失败而非静默降级（容量不足直接 raise，`gui:1123-1127`）；
- "未参与化学的单元置 NaN 而不是 0"（避免把"没算"画成 pH=0）；
- 身份契约 D3 与 `id≠行号即硬失败` 护栏（`mesh_system.py:562-578`）；
- 注释承载决策（D1–D9）；
- GBK 控制台守卫（`_force_utf8_streams`，`gui:49`）；
- README 敢写"双后端数值不会逐位一致"。

---

**一句话总结**：三个 P0 是同一个"只实现正向、不实现反向"的设计缺口；重置用"worker 原子 reset + 复用 rm + 空相块清相 + ack 后归零 UI"，撤销用"LIFO 截断 + 未推进门槛"，删除用"台账可观测 + 重建重映射"；主程序拆分先从 464 行 wrapper 和注入依赖后的 worker 动手，最后拆面板。所有动作的顺序是：**先修重置 → 再拆结构 → 再做撤销/删除 → 最后收文档**。
