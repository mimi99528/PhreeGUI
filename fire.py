"""火焰层：火花点火、粒子/单元之间的延烧、燃烧态着色。

分工（与 combustion.py 的边界）：
  - combustion.py 管"烧掉多少燃料、放多少热、生成什么产物"（计量与速率）；
  - fire.py 管"谁着了、火怎样传到下一颗、着火的东西画成什么颜色"。
  放热只由 combustion 记一次，fire 不再另加一份热量：燃烧放热已经进了所在
  单元的温度场，周边升温由 thermal_model 的传导继续做。火再"自己加热邻居"
  等于把同一份 ΔHc 算两遍。

为什么必须有"火头状态"这一层：温度场被钳在 [-20, 300] °C（水的沸点以上按
沸腾平台处理，见 thermal_model），而乙醇自燃点 363 °C、氢 585 °C、氨 651 °C
都在这个上限之外。只看单元温度，火花点着之后的火永远传不出去。真实火焰
恰恰不是这么工作的：火焰前沿是几毫米尺度的本地火源，靠辐射与热回流把远
低于自燃点的邻近燃料点着 —— 点燃 ≠ 自燃。

延烧速度是演示参数（不是层流火焰速度）：
  火头与邻居相距 d，邻居的预热进度按
      进度速率 = 延烧速度 / d
  累加，进度满 1 就着火。于是火焰前沿以用户设定的速度走过燃料面：邻居越远
  点得越慢，速度设 0 就是不蔓延。火花不看温度，半径内的燃料直接着火。

焰色（用户要看到"烧起来是什么颜色"）：
  颜色 = 燃料自身火焰色（黑体色 × 该燃料的焰色底） + 溶液里金属离子的发射谱；
  亮度与白化程度随火焰温度上升。火焰温度 = 燃料绝热火焰温度 × 0.45…1.0，
  系数随所在单元温度从环境温线性升到点火温度（预热越足，越接近绝热温度）。
  温度场上限只有 300 °C，画面上"火有多 hot"只能靠这个换算还原。
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

import combustion

# ── 演示尺度 ──
DEFAULT_SPREAD_SPEED_M_S = 0.020     # 20 mm/s：液面火焰蔓延的工程经验量级
DEFAULT_REACH_M = 0.012              # 火焰能够到多远 ≈ 6 颗粒子半径
DEFAULT_SPARK_RADIUS_M = 0.030       # 一次火花的点火半径
# 重叠或同一点的粒子不能给出无限快的引燃，距离下限取 0.1 mm。
MIN_GAP_M = 1.0e-4
# 火花只是引燃事件，闪光留存这么久就消失（纯视觉，不影响燃烧）。
SPARK_LIFETIME_S = 0.35
# 环境温（°C）：焰色的温度系数从这条线起算。
AMBIENT_C = 25.0
# 焰色白化区间（°C）：低于下限是暗红余烬，高于上限基本烧白。
VISIBLE_FLAME_MIN_C = 700.0
WHITE_FLAME_C = 2000.0
# 离子发射的总强度上限：焰色最多把火焰本色压到 1/(1+上限) 的份量。
MAX_ION_WEIGHT = 4.0
# 单一饱和离子（w→1）就该在画面上占主导，所以把权重放大 3 倍再封顶：
# 0.3 的"刚好看得见"和 1.0 的"浓到饱和"之间必须拉开足够对比，否则
# 钠盐和纯水烧起来一个颜色，用户看不出色差是真的没差别还是模型没做。
ION_GAIN = 3.0
# 邻居哈希：|格子索引| < 2048 时 key 不会碰撞（仿真域只有几厘米）。
BUCKET_SPAN = 4096
BUCKET_OFFSET = BUCKET_SPAN // 2

WHITE = np.ones(3, dtype=np.float64)


# ----------------------------------------------------------------------
# 焰色：离子发射谱 + 黑体温度
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class IonEmission:
    """一种金属离子的焰色登记项。

    element 用 PHREEQC 的组分名（'Na'、'Cu' …），耦合层于是可以直接按组分
    列取该粒子溶液里的摩尔浓度，不需要再做名字换算。
    half_molal 是"半强度浓度"mol/kgw：焰色不是浓度越高分量越线性变强，
    低浓度就饱和的元素（钠）阈值给得小，肉眼要很浓才看得见的（钾）给得大。
    """

    element: str
    label: str
    rgb: Tuple[float, float, float]
    half_molal: float
    note: str = ""


# 焰色反应的标准颜色（钠黄、钾紫、锂红、钙砖橙、锶洋红、钡黄绿、铜蓝绿、
# 镁白、硼绿）。RGB 是这些焰色在屏幕上的近似值；half_molal 是演示用的可见度
# 阈值：钠只要毫摩尔级就压过其他颜色，钾要几十毫摩尔才看得出来。
FLAME_EMISSIONS: Dict[str, IonEmission] = {
    e.element: e for e in (
        IonEmission("Na", "钠黄", (1.00, 0.78, 0.16), 3.0e-3,
                    "589 nm 双线，最强焰色，会掩盖钾紫"),
        IonEmission("K", "钾紫", (0.62, 0.40, 0.90), 2.0e-2,
                    "要透过钠黄才看得见，所以阈值最高"),
        IonEmission("Li", "锂红", (0.95, 0.20, 0.24), 1.0e-2),
        IonEmission("Sr", "锶洋红", (1.00, 0.20, 0.45), 1.0e-2),
        IonEmission("Ca", "钙砖橙", (0.98, 0.45, 0.15), 1.0e-2),
        IonEmission("Ba", "钡黄绿", (0.55, 0.85, 0.25), 1.5e-2),
        IonEmission("Cu", "铜蓝绿", (0.20, 0.85, 0.70), 8.0e-3),
        IonEmission("Mg", "镁白", (1.00, 1.00, 0.97), 2.0e-2),
        IonEmission("B", "硼绿", (0.35, 0.90, 0.45), 2.0e-2),
    )
}


def blackbody_rgb(temperature_k: float) -> np.ndarray:
    """黑体辐射近似色（Tanner Helland 拟合），返回 (3,) 0..1。

    1000 K 附近暗红、1500 K 橙黄、2500 K 接近白 —— 这正是"炉火纯青"的颜色
    顺序，用它当火焰底色比手挑 RGB 更讲道理。
    """
    t = min(max(float(temperature_k) / 100.0, 10.0), 400.0)
    if t <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(t) - 161.1177806986
        blue = 0.0 if t <= 19.0 else (
            138.5177312231 * math.log(t - 10.0) - 305.0447927307)
    else:
        red = 329.698727446 * (t - 60.0) ** -0.1332047592
        green = 288.1221695283 * (t - 60.0) ** -0.0755148492
        blue = 255.0
    out = np.array([red, green, blue], dtype=np.float64) / 255.0
    return np.clip(out, 0.0, 1.0)


def preheat_ratio(fuel: combustion.FuelSpec, cell_temp_c: float) -> float:
    """燃料的"预热充分度" 0..1：环境温为 0，到达自燃点为 1。

    火焰温度和燃料本色的可见度都用这一个系数：冷燃料被火花点着时，画面
    该是暗红余烬（黑体辐射为主）；预热到位后，才谈得上"氢气是蓝的"这类
    燃料本色。
    """
    span = max(1.0, float(fuel.ignition_c) - AMBIENT_C)
    return min(max((float(cell_temp_c) - AMBIENT_C) / span, 0.0), 1.0)


def flame_temperature_c(fuel: combustion.FuelSpec,
                        cell_temp_c: float) -> float:
    """该燃料在温度为 cell_temp_c 的单元里燃烧时的火焰温度（°C）。

    系数 0.45→1.0 随单元温度从环境温线性升到该燃料的点火温度：冷的燃料被
    火花点着时火焰偏暗红，预热充分的燃料接近绝热火焰温度。这是演示换算，
    不做燃烧热力学配平。
    """
    return float(fuel.flame_temp_c) * (0.45 + 0.55 * preheat_ratio(
        fuel, cell_temp_c))


def ion_weights(emissions: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """把离子浓度换算成焰色权重（0..1，饱和型 w = c/(c+half)）。

    只认 FLAME_EMISSIONS 里登记过的元素；非有限/非正的浓度按 0 处理。
    """
    weights: Dict[str, float] = {}
    if not emissions:
        return weights
    for name, raw in emissions.items():
        spec = FLAME_EMISSIONS.get(str(name))
        if spec is None:
            continue
        conc = float(raw)
        if not math.isfinite(conc) or conc <= 0.0:
            continue
        weights[spec.element] = conc / (conc + spec.half_molal)
    return weights


def flame_rgb(fuel: combustion.FuelSpec, cell_temp_c: float,
              emissions: Optional[Mapping[str, float]] = None) -> np.ndarray:
    """燃烧粒子的显示颜色：燃料本色 + 离子焰色 + 温度白化，返回 (3,) 0..1。"""
    temp_c = flame_temperature_c(fuel, cell_temp_c)
    ratio = preheat_ratio(fuel, cell_temp_c)
    color = blackbody_rgb(temp_c + 273.15)
    if fuel.flame_tint_rgb is not None:
        # 燃料自身的火焰色（氢/甲烷/硫偏蓝、木炭余烬橙红）按预热度混进来：
        # 冷的燃料辐射以黑体红为主，所以刚被火花点着的粒子是红色系；
        # 预热到位才看得出"氢气烧起来是蓝的"这种燃料身份。
        color = ((1.0 - ratio) * color
                 + ratio * np.asarray(fuel.flame_tint_rgb, dtype=np.float64))

    weights = ion_weights(emissions)
    if weights:
        raw_total = sum(weights.values())
        # 加权平均出"这锅离子拼出来的焰色"，再按总强度混进底色。
        mixed = np.zeros(3, dtype=np.float64)
        for element, weight in weights.items():
            mixed += (weight / raw_total) * np.asarray(
                FLAME_EMISSIONS[element].rgb, dtype=np.float64)
        total = min(raw_total * ION_GAIN, MAX_ION_WEIGHT)
        color = (color + total * mixed) / (1.0 + total)

    span = max(1.0, WHITE_FLAME_C - VISIBLE_FLAME_MIN_C)
    hot = min(max((temp_c - VISIBLE_FLAME_MIN_C) / span, 0.0), 1.0)
    color = color + (WHITE - color) * (0.5 * hot ** 1.5)
    color *= 0.70 + 0.40 * hot
    return np.clip(color, 0.0, 1.0)


# ----------------------------------------------------------------------
# 火头状态与延烧
# ----------------------------------------------------------------------
@dataclass
class FireInputs:
    """一帧里火焰层需要的全部数据（由耦合层准备，纯 numpy）。"""

    dt_s: float
    ids: np.ndarray                       # (n,) 液相燃料粒子的稳定 particleId
    positions_m: np.ndarray               # (n,3) 粒子位置，米
    cells: np.ndarray                     # (n,) 粒子所在化学单元
    fuel_keys: np.ndarray                 # (n,) 每粒的燃料 key（FUELS 的键）
    cell_temps_c: np.ndarray              # (n_cells,) 单元温度
    # 单元级燃料（固相 / 气相）key，按化学单元号分组
    cell_fuel_keys: Mapping[int, Sequence[str]]
    cell_centers_m: Optional[np.ndarray] = None   # (n_cells,3) 单元中心，米
    cell_size_m: float = 0.01
    oxygen_ready: bool = True


@dataclass
class FireStepResult:
    burning_particles: int
    burning_cells: Tuple[int, ...]
    newly_ignited_particles: np.ndarray
    newly_ignited_cells: Tuple[int, ...]
    extinguished_particles: int
    extinguished_cells: int
    # 传给 combustion.step 的 burning_keys：火头所在单元的燃料无视温度直接烧
    burning_keys_by_cell: Dict[int, Set[str]]
    oxygen_starved: bool


@dataclass
class SparkResult:
    """一次火花的战果：点着了什么、各多少。"""

    particles: int
    cells: int
    fuel_keys: Tuple[str, ...]


OFFSETS: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


def _grid_parts(positions_m: np.ndarray, size_m: float) -> np.ndarray:
    """位置 → 哈希格子索引（int64, (N,3)），越界钳到 [0, BUCKET_SPAN)。"""
    grid = np.floor(np.asarray(positions_m, dtype=np.float64) / size_m)
    grid = np.clip(grid + BUCKET_OFFSET, 0.0, BUCKET_SPAN - 1.0)
    return grid.astype(np.int64)


def _keys_from_parts(parts: np.ndarray) -> np.ndarray:
    return (parts[:, 0] + parts[:, 1] * BUCKET_SPAN
            + parts[:, 2] * np.int64(BUCKET_SPAN * BUCKET_SPAN))


class FireModel:
    """火头状态机：火花、延烧、熄灭。

    状态按稳定 particleId 记账（与 _liquid_fuel_fraction 同一套下标），单元
    级燃料按化学单元号记账。粒子烧尽、或单元里那种燃料烧完，下一帧就不再
    出现在输入清单里，火头自动熄灭，调用方不需要显式清理。
    """

    def __init__(self,
                 enabled: bool = True,
                 spread_speed_m_s: float = DEFAULT_SPREAD_SPEED_M_S,
                 reach_m: float = DEFAULT_REACH_M,
                 spark_radius_m: float = DEFAULT_SPARK_RADIUS_M):
        self.enabled = bool(enabled)
        self.spread_speed_m_s = 0.0
        self.reach_m = DEFAULT_REACH_M
        self.spark_radius_m = DEFAULT_SPARK_RADIUS_M
        self.set_spread_speed(spread_speed_m_s)
        self.set_reach(reach_m)
        self.set_spark_radius(spark_radius_m)
        self._capacity = 0
        self._ignited = np.zeros(0, dtype=bool)
        self._kindling = np.zeros(0, dtype=np.float64)
        self._burning_cell_keys: Dict[int, Set[str]] = {}
        self._cell_kindling: Dict[int, float] = {}
        # 火花闪光：[位置米 (3,), 剩余寿命秒]。纯视觉，不参与燃烧判定。
        self._sparks: List[List[object]] = []

    # ── 参数 ──
    def set_spread_speed(self, speed_m_s: float) -> None:
        value = float(speed_m_s)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"延烧速度非法: {speed_m_s!r}")
        self.spread_speed_m_s = value

    def set_reach(self, reach_m: float) -> None:
        value = float(reach_m)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"火焰半径非法: {reach_m!r}")
        self.reach_m = value

    def set_spark_radius(self, radius_m: float) -> None:
        value = float(radius_m)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"火花半径非法: {radius_m!r}")
        self.spark_radius_m = value

    # ── 状态查询 ──
    def ensure_capacity(self, min_ids: int) -> None:
        need = int(min_ids)
        if need <= self._capacity:
            return
        grown_from = self._capacity
        self._ignited = np.resize(self._ignited, need)
        self._kindling = np.resize(self._kindling, need)
        # np.resize 把旧内容循环复制进新增段，不清零就会凭空冒出火头
        self._ignited[grown_from:] = False
        self._kindling[grown_from:] = 0.0
        self._capacity = need

    def reset(self) -> None:
        self._ignited[:] = False
        self._kindling[:] = 0.0
        self._burning_cell_keys.clear()
        self._cell_kindling.clear()
        self._sparks.clear()

    def is_burning(self, pid: int) -> bool:
        pid = int(pid)
        return 0 <= pid < self._capacity and bool(self._ignited[pid])

    def burning_ids(self) -> np.ndarray:
        return np.flatnonzero(self._ignited[:self._capacity])

    def burning_mask(self, ids: np.ndarray) -> np.ndarray:
        """按给定 particleId 顺序返回"正在燃烧"掩码，供渲染/着色取用。"""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size == 0:
            return np.zeros(0, dtype=bool)
        self.ensure_capacity(int(ids.max()) + 1)
        return np.array(self._ignited[ids], dtype=bool, copy=True)

    def burning_cell_list(self) -> Tuple[int, ...]:
        return tuple(sorted(self._burning_cell_keys))

    def spark_flashes(self) -> List[Tuple[np.ndarray, float]]:
        """当前还亮着的火花：(位置米 (3,), 剩余寿命比例 0..1)。"""
        return [(np.asarray(pos, dtype=np.float64),
                 float(left) / SPARK_LIFETIME_S)
                for pos, left in self._sparks if float(left) > 0.0]

    def burning_keys_by_cell(
            self, ids: Optional[np.ndarray] = None,
            cells: Optional[np.ndarray] = None,
            fuel_keys: Optional[np.ndarray] = None) -> Dict[int, Set[str]]:
        """火头清单 {单元: 该单元正在燃烧的燃料 key}。"""
        out: Dict[int, Set[str]] = {}
        for cell, keys in self._burning_cell_keys.items():
            out.setdefault(int(cell), set()).update(keys)
        if ids is None or cells is None or fuel_keys is None:
            return out
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size == 0:
            return out
        self.ensure_capacity(int(ids.max()) + 1)
        mask = self._ignited[ids]
        if not np.any(mask):
            return out
        for cell, key in zip(np.asarray(cells)[mask],
                             np.asarray(fuel_keys)[mask]):
            out.setdefault(int(cell), set()).add(str(key))
        return out

    # ── 事件：火花 ──
    def spark(self, inputs: FireInputs, center_m) -> SparkResult:
        """在 center_m（米）打一个火花：半径内的燃料直接着火，不看温度。

        火花是明火引燃，不是把整块燃料加热到自燃点 —— 这正是"点燃 ≠ 自燃"，
        所以 25 °C 的乙醇也能被点着（酒精灯本来就这么工作）。
        """
        center = np.asarray(center_m, dtype=np.float64).reshape(3)
        radius = self.spark_radius_m
        ids = np.asarray(inputs.ids, dtype=np.int64)
        if ids.size:
            self.ensure_capacity(int(ids.max()) + 1)
        lit_keys: Set[str] = set()
        count = 0
        if ids.size:
            positions = np.asarray(inputs.positions_m, dtype=np.float64)
            dist = np.linalg.norm(positions - center[None, :], axis=1)
            hit = dist <= radius
            if np.any(hit):
                self._ignited[ids[hit]] = True
                self._kindling[ids[hit]] = 0.0
                count = int(hit.sum())
                lit_keys.update(str(k)
                                for k in np.asarray(inputs.fuel_keys)[hit])
        cell_hits = self._cells_in_radius(inputs.cell_fuel_keys,
                                          inputs.cell_centers_m,
                                          center, radius)
        cell_count = self._ignite_cells(cell_hits, inputs.cell_fuel_keys)
        lit_keys.update(key for cell in cell_hits
                        for key in self._burning_cell_keys.get(cell, ()))
        self._sparks.append([center.copy(), SPARK_LIFETIME_S])
        return SparkResult(particles=count, cells=cell_count,
                           fuel_keys=tuple(sorted(lit_keys)))

    @staticmethod
    def _cells_in_radius(cell_fuel_keys: Mapping[int, Sequence[str]],
                         centers_m: Optional[np.ndarray],
                         center: np.ndarray, radius_m: float) -> List[int]:
        """燃料单元（固/气）中心落在火花半径内的那些单元。

        液相燃料粒子已按粒子逐个判过，这里只补固相/气相库存 —— 它们在化学
        侧只有单元归属，没有逐粒位置（静止固体颗粒的可视位置在 GUI 的落沙
        账本里，燃烧判定不该依赖那份视图）。
        """
        if centers_m is None:
            return []
        fuel_cells = [int(c) for c, keys in cell_fuel_keys.items()
                      if len(tuple(keys)) > 0]
        if not fuel_cells:
            return []
        arr = np.asarray(centers_m, dtype=np.float64)
        idx = [c for c in fuel_cells if 0 <= c < arr.shape[0]]
        if not idx:
            return []
        dist = np.linalg.norm(arr[idx] - center[None, :], axis=1)
        return [c for c, d in zip(idx, dist) if d <= radius_m]

    def _ignite_cells(self, cells: Sequence[int],
                      cell_fuel_keys: Mapping[int, Sequence[str]]) -> int:
        """把这些单元里现存的燃料登记为正在燃烧，返回新着火的单元数。"""
        fresh = 0
        for cell in cells:
            cell = int(cell)
            keys = {str(k) for k in cell_fuel_keys.get(cell, ())}
            if not keys:
                continue
            before = self._burning_cell_keys.get(cell)
            if not before:
                fresh += 1
            self._burning_cell_keys[cell] = (
                set(before) | keys) if before else set(keys)
            self._cell_kindling[cell] = 0.0
        return fresh

    # ── 推进 ──
    def step(self, inputs: FireInputs) -> FireStepResult:
        dt = float(inputs.dt_s)
        if not math.isfinite(dt) or dt <= 0.0:
            return FireStepResult(
                burning_particles=int(self._ignited[:self._capacity].sum()),
                burning_cells=self.burning_cell_list(),
                newly_ignited_particles=np.zeros(0, dtype=np.int64),
                newly_ignited_cells=(), extinguished_particles=0,
                extinguished_cells=0,
                burning_keys_by_cell=self.burning_keys_by_cell(),
                oxygen_starved=False)

        ids = np.asarray(inputs.ids, dtype=np.int64)
        if ids.size:
            self.ensure_capacity(int(ids.max()) + 1)
        cells = np.asarray(inputs.cells, dtype=np.int64)
        fuel_keys = np.asarray(inputs.fuel_keys).astype(str)
        cell_fuel_keys = {
            int(c): {str(k) for k in keys if str(k)}
            for c, keys in inputs.cell_fuel_keys.items()
            if len(tuple(keys)) > 0
        }

        extinguished_particles = self._drop_dead_particles(ids)
        extinguished_cells = self._drop_dead_cell_fuels(cell_fuel_keys)

        if not bool(inputs.oxygen_ready):
            # 火没有氧就活不了：开放容器按无限空气算，密封容器氧烧完即熄火。
            extinguished_particles += int(self._ignited[:self._capacity].sum())
            extinguished_cells += len(self._burning_cell_keys)
            self.reset()
            self._decay_sparks(dt)
            return FireStepResult(
                0, (), np.zeros(0, dtype=np.int64), (),
                extinguished_particles, extinguished_cells, {}, True)

        new_ids = np.zeros(0, dtype=np.int64)
        new_cells: Tuple[int, ...] = ()
        if self.enabled and self.spread_speed_m_s > 0.0:
            new_ids, new_cells = self._spread(
                dt, ids, inputs, cells, fuel_keys, cell_fuel_keys)

        self._decay_sparks(dt)
        return FireStepResult(
            burning_particles=int(self._ignited[ids].sum()) if ids.size else 0,
            burning_cells=self.burning_cell_list(),
            newly_ignited_particles=new_ids,
            newly_ignited_cells=new_cells,
            extinguished_particles=extinguished_particles,
            extinguished_cells=extinguished_cells,
            burning_keys_by_cell=self.burning_keys_by_cell(
                ids, cells, fuel_keys),
            oxygen_starved=False)

    def _drop_dead_particles(self, ids: np.ndarray) -> int:
        """燃料烧尽（不再出现在本帧清单里）的火头熄灭。"""
        burning = self.burning_ids()
        if burning.size == 0:
            return 0
        alive = np.isin(burning, ids)
        if alive.all():
            return 0
        dead = burning[~alive]
        self._ignited[dead] = False
        self._kindling[dead] = 0.0
        return int(dead.size)

    def _drop_dead_cell_fuels(
            self, cell_fuel_keys: Mapping[int, Set[str]]) -> int:
        """单元里那种燃料烧完就把对应火头摘掉。

        只摘对应 key：同一单元里木炭烧完了但硫还在烧，不能整格熄灭。
        """
        gone_cells = 0
        for cell in sorted(self._burning_cell_keys):
            keys = self._burning_cell_keys[cell] & cell_fuel_keys.get(
                cell, set())
            if keys:
                self._burning_cell_keys[cell] = keys
                continue
            del self._burning_cell_keys[cell]
            self._cell_kindling.pop(cell, None)
            gone_cells += 1
        return gone_cells

    def _spread(self, dt: float, ids: np.ndarray, inputs: FireInputs,
                cells: np.ndarray, fuel_keys: np.ndarray,
                cell_fuel_keys: Mapping[int, Set[str]]
                ) -> Tuple[np.ndarray, Tuple[int, ...]]:
        """按 d/v 的预热进度把火传给邻居。"""
        positions = np.asarray(inputs.positions_m, dtype=np.float64)
        reach = self.reach_m
        speed = self.spread_speed_m_s
        centers = inputs.cell_centers_m

        src_rows = (np.flatnonzero(self._ignited[ids])
                    if ids.size else np.zeros(0, dtype=np.int64))
        src_cells = np.asarray(sorted(self._burning_cell_keys), dtype=np.int64)
        if src_rows.size == 0 and src_cells.size == 0:
            return np.zeros(0, dtype=np.int64), ()

        # 火源位置 = 燃烧粒子的位置 + 燃烧单元的中心。source_self 记下每个
        # 粒子火源对应的候选行号（单元火源记 -1），用来排掉"自己点自己"——
        # 两种火源拼在一个数组里，不能拿它们在拼接后的下标直接比。
        sources: List[np.ndarray] = []
        self_rows: List[np.ndarray] = []
        if src_rows.size and positions.size:
            sources.append(positions[src_rows])
            self_rows.append(src_rows)
        if src_cells.size and centers is not None:
            arr = np.asarray(centers, dtype=np.float64)
            ok = src_cells[(src_cells >= 0) & (src_cells < arr.shape[0])]
            if ok.size:
                sources.append(arr[ok])
                self_rows.append(np.full(ok.size, -1, dtype=np.int64))
        if not sources:
            return np.zeros(0, dtype=np.int64), ()
        source_pos = np.concatenate(sources, axis=0)
        source_self = np.concatenate(self_rows, axis=0)

        new_ids = np.zeros(0, dtype=np.int64)
        if ids.size and positions.size:
            new_ids = self._kindle_particles(
                dt, speed, reach, source_pos, source_self, ids, positions)
        new_cells: Tuple[int, ...] = ()
        if cell_fuel_keys and centers is not None:
            new_cells = self._kindle_cells(
                dt, speed, reach, source_pos, cell_fuel_keys,
                np.asarray(centers, dtype=np.float64))
        return new_ids, new_cells

    def _kindle_particles(self, dt: float, speed: float, reach: float,
                          source_pos: np.ndarray, source_self: np.ndarray,
                          ids: np.ndarray,
                          positions_m: np.ndarray) -> np.ndarray:
        """火源 → 燃料粒子的引燃累计（哈希分桶找邻居，不做 O(N²)）。"""
        bucket = max(reach, MIN_GAP_M)
        keys = _keys_from_parts(_grid_parts(positions_m, bucket))
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        uniq, starts = np.unique(sorted_keys, return_index=True)
        ends = np.append(starts[1:], order.size)
        buckets = {int(k): order[s:e]
                   for k, s, e in zip(uniq, starts, ends)}

        src_parts = _grid_parts(source_pos, bucket)
        tgt_rows: List[np.ndarray] = []
        src_rows: List[np.ndarray] = []
        for off in OFFSETS:
            shifted = src_parts + np.asarray(off, dtype=np.int64)[None, :]
            shifted_keys = _keys_from_parts(shifted)
            # 同一个源格子的所有火源共用一份邻居行号：repeat/tile 一次做完，
            # 比逐个火源查表快一个量级。
            group, group_start = np.unique(
                shifted_keys, return_index=True)
            group_bounds = np.append(group_start[1:], shifted_keys.size)
            for key, begin, end in zip(group, group_start, group_bounds):
                rows = buckets.get(int(key))
                if rows is None or rows.size == 0:
                    continue
                sel = np.arange(begin, end)
                src_rows.append(np.repeat(sel, rows.size))
                tgt_rows.append(np.tile(rows, sel.size))
        if not tgt_rows:
            return np.zeros(0, dtype=np.int64)

        src_arr = np.concatenate(src_rows)
        tgt_arr = np.concatenate(tgt_rows)
        delta = positions_m[tgt_arr] - source_pos[src_arr]
        dist = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        # 排掉"正在燃烧的粒子点自己"；单元火源的 source_self 是 -1，不会误伤
        keep = (dist <= reach) & (source_self[src_arr] != tgt_arr)
        if not np.any(keep):
            return np.zeros(0, dtype=np.int64)
        rate = speed / np.maximum(dist[keep], MIN_GAP_M)
        np.add.at(self._kindling, ids[tgt_arr[keep]], rate * dt)

        ready = (~self._ignited[ids]) & (self._kindling[ids] >= 1.0)
        if not np.any(ready):
            return np.zeros(0, dtype=np.int64)
        self._ignited[ids[ready]] = True
        self._kindling[ids[ready]] = 0.0
        return ids[ready].copy()

    def _kindle_cells(self, dt: float, speed: float, reach: float,
                      source_pos: np.ndarray,
                      cell_fuel_keys: Mapping[int, Set[str]],
                      centers_m: np.ndarray) -> Tuple[int, ...]:
        """火源 → 有燃料单元的引燃累计。

        化学网格只有一千格，全扫一遍的分块距离比再搭一套哈希便宜，
        分块是为了让内存上限固定在几百个火源 × 一千个单元。
        """
        cells = np.asarray(sorted(cell_fuel_keys), dtype=np.int64)
        cells = cells[(cells >= 0) & (cells < centers_m.shape[0])]
        if cells.size == 0 or source_pos.size == 0:
            return ()
        gains = np.zeros(cells.size, dtype=np.float64)
        target = centers_m[cells]
        chunk = 256
        for begin in range(0, source_pos.shape[0], chunk):
            src = source_pos[begin:begin + chunk]
            delta = target[None, :, :] - src[:, None, :]
            dist = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
            gains += np.sum(np.where(
                dist <= reach,
                speed / np.maximum(dist, MIN_GAP_M), 0.0), axis=0) * dt

        lit: List[int] = []
        for row, raw_cell in enumerate(cells):
            cell = int(raw_cell)
            if cell in self._burning_cell_keys:
                continue
            current = float(self._cell_kindling.get(cell, 0.0)) + gains[row]
            if current >= 1.0:
                self._ignite_cells((cell,), cell_fuel_keys)
                lit.append(cell)
            else:
                self._cell_kindling[cell] = current
        return tuple(lit)

    def _decay_sparks(self, dt: float) -> None:
        if not self._sparks:
            return
        alive: List[List[object]] = []
        for row in self._sparks:
            row[1] = float(row[1]) - dt
            if float(row[1]) > 0.0:
                alive.append(row)
        self._sparks = alive
