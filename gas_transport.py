"""单元间气体输运与局域氧池（参照 CFD 局部输运思路的极简化版本）。

为什么先不做真正的局部加密：PHREEQC 只吃均匀网格（PhreeqcRM 的 nx=ny=nz 在
GUI 里写死 10，RunCells 不接受不等体积细化），细化只能在"纯物理层"里做，
且绝不能往化学库存里写。本模块因此在**同一张 10×10×10 网格**上做气体输运：
它已经能把"全局无限氧 + 先热先得"换成"氧得扩散过来才烧得旺、烧完自灭"，
而不引入任何网格映射风险。后续若要加 1 mm 子块，替换本类的 `_diffuse`
一步即可，对外的按单元取氧/扣氧接口不变。

与既有气相库存的分工（避免双记账）：
  - `_gas_comp_moles`（耦合层）= PHREEQC 气泡库存，决定溶解/平衡与渲染；
  - 本模块 = 单元**孔隙与近表面**的自由气体薄层，只负责输运与燃烧供氧，
    不进 PHREEQC。燃烧取氧时两边都算总量、先扣薄层再扣气泡库存。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

R_GAS_J_MOL_K = 8.314462618
ATMOSPHERE_BAR = 1.01325
AIR_O2_FRACTION = 0.2095

# 空气中小分子的二元扩散系数量级（25 ℃，m²/s）。O2/N2 约 2e-5，H2 因分子小
# 快 3 倍。这里只用来定"扩散比燃烧快还是慢"这个量级关系，不做精确物种配对。
GAS_DIFFUSION_M2_S: Dict[str, float] = {
    "O2(g)": 2.1e-5,
    "N2(g)": 2.0e-5,
    "CO2(g)": 1.6e-5,
    "H2(g)": 6.5e-5,
    "Cl2(g)": 1.2e-5,
    "HCl(g)": 1.5e-5,
    "NH3(g)": 1.9e-5,
    "I2(g)": 8.0e-6,
    "SO2(g)": 1.2e-5,
    "CH4(g)": 2.1e-5,
    "H2O(g)": 2.6e-5,
}
DEFAULT_GAS_DIFFUSION_M2_S = 2.0e-5

# 每一对单元、每秒最多把"双方较小气体积"的这个份额换一次（数值稳定性封顶，
# 与液相扩散的 _CHEM_DIFFUSION_MAX_FRACTION 同一手法）。真实空气扩散在 mm 格
# 上远比这快，所以封顶几乎不生效，只在极端 dt 下防震荡。
MAX_PAIR_MIXING_FRACTION = 0.25

# 通大气单元的界面更新弛豫时间（s）：表面复新/对流的集总参数。取小值等于
# "通大气的格子瞬间保持空气组成"——敞口烧杯里火焰不该被氧卡死，这是物理事实。
SURFACE_RELAXATION_S = 0.02


def cell_total_gas_moles(volume_l: float, temp_c: float,
                         pressure_bar: float = ATMOSPHERE_BAR) -> float:
    """理想气体：单元气空间在该温度压力下能装多少摩尔（决定摩尔分数）。"""
    vol_l = max(0.0, float(volume_l))
    if vol_l <= 0.0:
        return 0.0
    temp_k = max(1.0, float(temp_c) + 273.15)
    return (float(pressure_bar) * 1.0e5
            * (vol_l * 1.0e-3) / (R_GAS_J_MOL_K * temp_k))


def atmospheric_o2_moles(volume_l: float,
                         temp_c: float = 25.0,
                         pressure_bar: float = ATMOSPHERE_BAR) -> float:
    """同样积的气空间里，空气的 O2 摩尔数（通大气单元的氧上限）。"""
    return cell_total_gas_moles(volume_l, temp_c, pressure_bar) * AIR_O2_FRACTION


def diffusion_coefficient(species: str) -> float:
    return float(GAS_DIFFUSION_M2_S.get(str(species),
                                        DEFAULT_GAS_DIFFUSION_M2_S))


# 火焰自抽风（拔风/烟囱效应）的集总闭合。
# 分子扩散的特征速度只有 D/Δx ≈ 2.1e-5/0.008 ≈ 2.6e-3 m/s，而真实开放火焰
# 靠热烟气上升诱导的补气速度是 1–5 m/s，快两三个数量级。没有这一项，敞口杯
# 里的火焰会被算成"每秒只烧掉本格空气的零头"，慢到看不出火；有了它，冷单元
# 仍然按扩散算（水下/灰烬下的火因此会自灭），烧红的单元则疯狂补气。
THERMAL_DRAFT_START_C = 100.0
# ΔT=500 K 时 ≈1000×，正好落在实测拔风速度的量级上。
THERMAL_DRAFT_PER_K = 2.0
# 单对单元一步最多"互换"的体积份额上限：0.5 = 恰好完全均分，再大就过冲震荡。
MAX_STABLE_MIXING_FRACTION = 0.5


def thermal_draft_factor(temp_c: float) -> float:
    """热烟气抽力放大倍数：常温=1，越热补空气越快。"""
    delta = max(0.0, float(temp_c) - THERMAL_DRAFT_START_C)
    return 1.0 + THERMAL_DRAFT_PER_K * delta


def oxygen_rate_factor(o2_mole_fraction: float,
                       reference_fraction: float = AIR_O2_FRACTION) -> float:
    """燃烧速率的缺氧折减：纯线性，空气=1.0，绝氧=0.0。

    线性而不是平方根/幂律：本模型没有湍流与火焰厚度，线性只表达"氧分压越低
    反应面越饿"这一条单调关系，且能在 pO2→0 时干净地停火（幂律在低氧区斜率
    发散，一步就跳过零）。实测意义见 _scratch_gas_transport_probe.py 的缺氧自灭。
    """
    frac = max(0.0, float(o2_mole_fraction))
    ref = max(1.0e-9, float(reference_fraction))
    return min(1.0, frac / ref)


@dataclass
class CellOxygen:
    """某单元当下可供燃烧使用的氧：摩尔数 + 本地氧分压 + 固体氧化剂里的化合氧。

    燃烧模型要这三个数：
      moles          气相（孔隙薄层 + 气泡）里现成能烧的氧，决定"最多还能烧多少"
      mole_fraction  本地氧分压（相对常压），决定气相这条路"烧得多快"
      solid_o2_moles 本格固体氧化剂还能交出的化合氧（黑火药/硝糖的主通路）。
                     这部分不受气相分压限制——粉末磨在一起就是直接接触，
                     所以 contact_rate 给的是"接触还原"允许的速率因子。
    """
    moles: float = 0.0
    mole_fraction: float = 0.0
    solid_o2_moles: float = 0.0


class GasFilmModel:
    """每单元一份"孔隙/近表面自由气体"薄层：扩散、通大气边界、供氧记账。

    构造只做几何与状态分配；每帧的输入（水体积、通大气掩码、温度）由耦合层
    传入，因为那三者都属于物理/化学层，本模块不越层去猜。
    """

    def __init__(self, n_cells: int, n_per_dim: int,
                 cell_edges_m, surface_relaxation_s: float = SURFACE_RELAXATION_S):
        """`cell_edges_m` = 单元在 x/y/z 三轴上的边长（米）。

        必须按轴给：容器是 8×12×8 cm 的长方体，切成 n×n×n 后格子不是立方体，
        各轴的过流面积与间距都不同（液相扩散也是这么处理的）。
        """
        self.n_cells = int(n_cells)
        self.n_per_dim = int(n_per_dim)
        self.cell_edges_m = np.asarray(cell_edges_m, dtype=np.float64).reshape(3)
        self.cell_volume_l = float(np.prod(self.cell_edges_m) * 1000.0)
        self.surface_relaxation_s = float(surface_relaxation_s)
        # 物种名一律带 "(g)" 后缀，与 _gas_comp_moles / PHREEQC 组分同名，
        # 免得两边各套一套命名再映射出错。
        self.species_moles: List[Dict[str, float]] = [
            {} for _ in range(self.n_cells)]
        self.enabled = True

    # ------------------------------------------------------------------
    # 基础读写
    # ------------------------------------------------------------------
    def add(self, cell: int, species: str, moles: float) -> None:
        amount = float(moles)
        if amount <= 0.0:
            return
        inventory = self.species_moles[int(cell)]
        name = str(species)
        inventory[name] = float(inventory.get(name, 0.0)) + amount

    def moles_of(self, cell: int, species: str) -> float:
        return float(self.species_moles[int(cell)].get(str(species), 0.0))

    def total_moles(self, cell: int) -> float:
        return float(sum(self.species_moles[int(cell)].values()))

    def clear_cell(self, cell: int) -> Dict[str, float]:
        cell = int(cell)
        moved = dict(self.species_moles[cell])
        self.species_moles[cell] = {}
        return moved

    def gas_volume_l(self, water_l: float) -> float:
        """单元里能被气体占据的体积（L）= 格体积 − 水体积。

        固体晶粒占的量级太小（mm 级颗粒在 8 mm 格里远低于水的份额），不计。
        """
        return max(0.0, self.cell_volume_l - max(0.0, float(water_l)))

    def take_oxygen(self, cell: int, moles: float) -> float:
        """从该单元薄层里取走至多 moles 的 O2，返回实际取到的摩尔数。"""
        cell = int(cell)
        want = max(0.0, float(moles))
        if want <= 0.0:
            return 0.0
        inventory = self.species_moles[cell]
        have = float(inventory.get("O2(g)", 0.0))
        taken = min(have, want)
        if taken <= 0.0:
            return 0.0
        left = have - taken
        if left <= 1.0e-15:
            inventory.pop("O2(g)", None)
        else:
            inventory["O2(g)"] = left
        return taken

    def oxygen_state(self, cell: int, water_l: float, temp_c: float,
                     extra_o2_moles: float = 0.0) -> CellOxygen:
        """本单元可燃烧可用的氧 = 薄层 O2 + 气泡库存 O2（后者由调用方给出）。

        摩尔分数按"薄层 + 气泡"总氧对单元气空间的比值算，保证同一个氧源
        不会既在摩尔数里、又在分数里被算两遍。
        """
        cell = int(cell)
        film = self.moles_of(cell, "O2(g)")
        total = film + max(0.0, float(extra_o2_moles))
        gas_l = self.gas_volume_l(water_l)
        capacity = cell_total_gas_moles(gas_l, temp_c)
        if capacity <= 0.0:
            # 单元被水灌满：孔隙里没有气空间，氧只能靠溶解氧（化学层的事）。
            # 摩尔分数记 0 会让燃烧停火，但水下的确烧不动——这正是想要的。
            return CellOxygen(moles=total, mole_fraction=0.0)
        return CellOxygen(moles=total,
                          mole_fraction=min(1.0, total / capacity))

    # ------------------------------------------------------------------
    # 每帧推进
    # ------------------------------------------------------------------
    def step(self, dt: float, water_l: np.ndarray, exposed: np.ndarray,
             temp_c: np.ndarray,
             vent_sink: Optional[Dict[str, float]] = None,
             atmosphere_open: bool = True,
             o2_target_fraction: Optional[float] = None) -> Dict[str, float]:
        """扩散 + 通大气边界弛豫。返回本帧统计（扩散量、排气量）。

        `exposed[cell]` 为真表示该单元上方没有任何水挡着，直接通大气：
        其它气体弛豫到 0（排走），排走的摩尔数累加进 `vent_sink`（调用方拿去
        记容器顶空或排气，`VesselModel.add_gas` 自己按开/闭决定去向）。

        `atmosphere_open` 为真才把 O2 钉到空气值（敞口杯的火焰因此不会被氧
        掐死）。密封容器传 False 并给出 `o2_target_fraction`（顶空的 O2 摩尔
        分数）：薄层与顶空本是同一罐空气的两个视角，于是多余的氧交还顶空、
        不够的从顶空取，两边不会各算一份也不会互相饿死。两者都不给时 O2 完全
        不动——只在扩散层里流动，那是最保守的口径。
        """
        stats = {"gas_diffused_mol": 0.0, "gas_vented_mol": 0.0,
                 "o2_supplied_mol": 0.0, "o2_vented_mol": 0.0,
                 "o2_intake_mol": 0.0}
        dt = float(dt)
        if not self.enabled or not math.isfinite(dt) or dt <= 0.0:
            return stats
        self._diffuse(dt, water_l, temp_c, stats)
        self._relax_exposed(dt, water_l, temp_c, exposed, vent_sink, stats,
                            atmosphere_open, o2_target_fraction)
        return stats

    def _diffuse(self, dt: float, water_l: np.ndarray, temp_c: np.ndarray,
                 stats: Dict[str, float]) -> None:
        """6 邻 Fick 扩散，逐物种独立，摩尔数守恒（抄液相那套低侧配对）。

        气相体积当"溶剂体积"用：水多的格子气空间小、同一摩尔数对应更高浓度，
        于是氧自然往干格子聚——这正是灰烬底下缺氧、火往旁边爬的方向。
        """
        n = self.n_per_dim
        if n < 2:
            return
        gas_l = np.array(
            [self.gas_volume_l(water_l[i]) for i in range(self.n_cells)],
            dtype=np.float64)
        open_cells = gas_l > 0.0
        # 每单元的抽风放大倍数（见 thermal_draft_factor）：冷格恒为 1，纯扩散。
        draft_of = np.array([thermal_draft_factor(float(temp_c[i]))
                             for i in range(self.n_cells)], dtype=np.float64)
        names = set()
        for inventory in self.species_moles:
            names.update(inventory.keys())
        if not names:
            return
        # 立方格边长（m）：先把升换成立方米再开立方。直接对"升"开立方会得到
        # 分米数（1 L^(1/3) = 0.1 m），曾经把 8 mm 格子当成 80 mm 用，
        # 使 A/dx 大了 10 倍、扩散快 10 倍——是 D4c 的实测对表抓出来的。
        # 单元边长按轴各自（米）：容器是长方体，格子不一定是立方体。
        edge = self.cell_edges_m
        area = np.array([edge[1] * edge[2], edge[0] * edge[2],
                         edge[0] * edge[1]], dtype=np.float64)
        idx = np.arange(self.n_cells)
        axes = (
            (1, (idx % n) != n - 1, 0),
            (n, (idx % (n * n)) < n * n - n, 1),
            (n * n, idx < self.n_cells - n * n, 2),
        )
        moved_total = 0.0
        for name in sorted(names):
            moles = np.array(
                [self.species_moles[i].get(name, 0.0)
                 for i in range(self.n_cells)], dtype=np.float64)
            if not np.any(moles > 0.0):
                continue
            d = diffusion_coefficient(name)
            for stride, in_range, axis in axes:
                dx_m = float(edge[axis])
                if dx_m <= 0.0:
                    continue
                # 体积通量 = D·A·dt/Δx（m³ ×1000 → L），与液相扩散同一口径
                flux_l = d * 1000.0 * float(area[axis]) * dt / dx_m
                low = idx[in_range]
                high = low + stride
                pair = (open_cells[low] & open_cells[high]
                        & ((moles[low] > 0.0) | (moles[high] > 0.0)))
                if not np.any(pair):
                    continue
                i, j = low[pair], high[pair]
                vi, vj = gas_l[i], gas_l[j]
                # 火焰所在的一侧自己抽风：通量放大，但互换份额仍封顶在
                # "恰好完全均分"以内，否则显式格式会过冲震荡。
                draft = np.maximum(draft_of[i], draft_of[j])
                transfer = np.minimum(
                    np.full(i.shape, flux_l, dtype=np.float64) * draft,
                    np.minimum(MAX_STABLE_MIXING_FRACTION,
                               MAX_PAIR_MIXING_FRACTION * draft)
                    * np.minimum(vi, vj))
                # 浓度 = mol / 气体积(L)；通量 = 体积 × 浓度差
                dmol = transfer * (moles[i] / vi - moles[j] / vj)
                np.add.at(moles, i, -dmol)
                np.add.at(moles, j, dmol)
                moved_total += float(np.sum(np.abs(dmol)))
            np.clip(moles, 0.0, None, out=moles)
            for i in range(self.n_cells):
                value = float(moles[i])
                if value > 1.0e-15:
                    self.species_moles[i][name] = value
                elif name in self.species_moles[i]:
                    del self.species_moles[i][name]
        # 搬运量（不是净生成）：每对单元的双向通过量之和，用来看前沿推进速度。
        stats["gas_diffused_mol"] = moved_total

    def _relax_exposed(self, dt: float, water_l: np.ndarray,
                       temp_c: np.ndarray, exposed: np.ndarray,
                       vent_sink: Optional[Dict[str, float]],
                       stats: Dict[str, float],
                       atmosphere_open: bool = True,
                       o2_target_fraction: Optional[float] = None) -> None:
        tau = max(1.0e-6, self.surface_relaxation_s)
        base = -math.expm1(-float(dt) / tau)
        for cell in range(self.n_cells):
            if not bool(exposed[cell]):
                continue
            # 烧红的单元拔风猛烈，表面换气比常温快得多；常温格仍按 tau 弛豫。
            fraction = min(1.0, base * thermal_draft_factor(float(temp_c[cell])))
            gas_l = self.gas_volume_l(water_l[cell])
            if gas_l <= 0.0:
                continue
            temp = float(temp_c[cell])
            if atmosphere_open:
                air_o2: Optional[float] = atmospheric_o2_moles(gas_l, temp)
                o2_from_vessel = False
            elif o2_target_fraction is not None:
                # 密封罐：顶空和孔隙薄层是同一罐空气的两个视角，所以目标定成
                # "顶空氧分压 × 本格气空间"。多了交还顶空、少了从顶空补，
                # 两边既不会各记一份氧，也不会让烧红的格子守着满顶空缺氧。
                air_o2 = cell_total_gas_moles(
                    gas_l, temp) * max(0.0, float(o2_target_fraction))
                o2_from_vessel = True
            else:
                # 不知道顶空组成时氧一律不动：宁可少给氧，也不凭空造氧。
                air_o2 = None
                o2_from_vessel = False
            inventory = self.species_moles[cell]
            for name in list(inventory.keys()):
                moles = float(inventory[name])
                if moles <= 0.0:
                    continue
                if name == "O2(g)":
                    if air_o2 is None:
                        continue
                    target = air_o2
                else:
                    target = 0.0
                moved = (moles - target) * fraction
                if moved > 0.0:
                    if name == "O2(g)":
                        # 多余的氧不在薄层里凭空消失：开口杯算排气、密封罐算
                        # 交还顶空，两条路都进 vent_sink，由调用方按开/闭记账。
                        stats["o2_vented_mol"] += moved
                        if vent_sink is not None:
                            vent_sink[name] = float(
                                vent_sink.get(name, 0.0)) + moved
                    elif vent_sink is not None:
                        vent_sink[name] = float(
                            vent_sink.get(name, 0.0)) + moved
                        stats["gas_vented_mol"] += moved
                elif moved < 0.0 and name == "O2(g)":
                    # 补进来的氧：敞口杯来自无限空气；密封罐来自顶空，
                    # 这笔摩尔数必须由调用方向 vessel 扣掉，否则氧被无中生有。
                    if o2_from_vessel:
                        stats["o2_intake_mol"] += -moved
                    else:
                        stats["o2_supplied_mol"] += -moved
                inventory[name] = moles - moved
                if inventory[name] <= 1.0e-15:
                    del inventory[name]
            if "O2(g)" not in inventory and air_o2 and air_o2 > 0.0:
                # 纯 N2/水蒸气单元也要能把氧补回来：通大气单元的 O2 不该归零。
                inventory["O2(g)"] = air_o2 * fraction
                if o2_from_vessel:
                    stats["o2_intake_mol"] += air_o2 * fraction
                else:
                    stats["o2_supplied_mol"] += air_o2 * fraction
