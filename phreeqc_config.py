"""
PHREEQCRM 配置和初始化模块
提供更稳健的化学系统初始化和错误处理
"""

import os
import logging
import math
import weakref
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    from phreeqcrm import PhreeqcRM
    PHREEQC_AVAILABLE = True
except ImportError:
    PHREEQC_AVAILABLE = False
    print("警告: phreeqcrm 模块未安装")

# 物质库（固/液/气三相 → PHREEQC 表示）。只做单向依赖：本模块 import
# substances，substances 不反过来 import 本模块，避免循环。
try:
    import substances as _substances
except ImportError:  # 直接以脚本方式运行、仓库根不在 sys.path 时的兜底
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import substances as _substances

# 配置日志
_chem_logger = logging.getLogger("phreeqc_config")

# ==================== PhreeqcRM 实例唯一性守卫 ====================
# 依据（本轮实测，非推断）：
#   D:\tmp_pg_verify\impl\rm_m*.log      m1–m4：两个存活实例、先 del 再造、
#                                        函数返回后再造，全部 exit 0；
#   D:\tmp_pg_verify\impl\rm2_*.log      c1–c6：1000 单元 / 8 线程 /
#                                        SELECTED_OUTPUT / PrintChemistry(True)
#                                        / CreateMapping 全开，两实例共存 exit 0；
#   D:\tmp_pg_verify\impl\rm3_*.log      线程数不一致（1 与 8）也 exit 0；
#   D:\tmp_pg_verify\impl\raw_raw.log    单实例、未 InitialPhreeqcCell2Module
#                                        且未 CreateMapping，直接 GetConcentrations()
#                                        —— exit 139 段错误；
#   D:\tmp_pg_verify\impl\raw_safe.log    同一步骤但先分配溶液+CreateMapping
#                                        —— exit 0。
# 结论：崩溃与"实例个数"无关，真因是"在未映射的 rm 上读写浓度"。
# 因此这里守两条：
#   (1) 同进程只允许存在一个存活 PhreeqcRM —— 决策 D7 要求化学初始化只有一条
#       路径，多实例本身就是配置错误，必须硬失败而不是继续跑；
#   (2) 任何 GetConcentrations/SetConcentrations/RunCells 之前，必须已经由
#       本模块登记过 CreateMapping —— 否则就是上面那个 139，Python 层抓不到。
_LIVE_RM_REGISTRY = set()  # 元素是 weakref，不延长被管理对象的生命周期

# 【发现 1 实测台账】记录本进程每一次"通过守卫新建的 PhreeqcRM"。
# 用途：端到端跑完后可以如实回答"生产链路到底建了几个 rm、分别由谁建的"，
# 而不是靠读代码猜。台账只增不删（死亡数量由 _LIVE_RM_REGISTRY 反映）。
_RM_CREATIONS = []  # [(where, nxyz, nthreads)]


def rm_creation_ledger():
    """返回本进程历次 rm 创建记录 [(where, nxyz, nthreads), ...]（只读副本）。"""
    return list(_RM_CREATIONS)


def live_rm_count() -> int:
    """当前仍然存活的 PhreeqcRM 实例数（不延长任何对象的生命周期）。"""
    stale = [w for w in _LIVE_RM_REGISTRY if w() is None]
    for w in stale:
        _LIVE_RM_REGISTRY.discard(w)
    return len(_LIVE_RM_REGISTRY)


def _register_rm(rm, where: str, nxyz=None, nthreads=None) -> None:
    """登记一个新建的 PhreeqcRM；若已有存活实例则硬失败。"""
    stale = [w for w in _LIVE_RM_REGISTRY if w() is None]
    for w in stale:
        _LIVE_RM_REGISTRY.discard(w)
    if _LIVE_RM_REGISTRY:
        # 【编号消歧，本轮主动报备】"rm 只能有一条初始化路径"是上一轮旧编号体系
        # 里的 D7，与用户第三轮裁决的 **D7「中性水也必须进化学步」同号不同义**。
        # 原文直接写"决策 D7"会让验收的人以为去改化学步判据能解决它，
        # 所以改成引用领队的收尾条目编号，并显式说明与裁决 D7 无关。
        raise RuntimeError(
            "拒绝创建第二个 PhreeqcRM 实例：本进程已有一个存活的实例，"
            "本次请求来自 %r（nxyz=%r nthreads=%r），已登记 %d 个。"
            "本进程只允许一条化学初始化路径（领队 seq 26 收尾 2 的 rm 台账；"
            "注意：这与用户裁决 D7「中性水也必须进化学步」同号但**无关**）——"
            "两条路径并存就会出现两个"
            "组分集合和两套网格布局。请复用已有的 rm，不要再造一个。"
            "（历次创建记录：%s）"
            % (where, nxyz, nthreads, len(_LIVE_RM_REGISTRY),
               " -> ".join(c[0] for c in _RM_CREATIONS)))
    _LIVE_RM_REGISTRY.add(weakref.ref(rm))
    _RM_CREATIONS.append((where, nxyz, nthreads))


def mark_rm_mapped(rm, where: str) -> None:
    """CreateMapping 成功后打标记，供 require_rm_mapped 校验。"""
    rm._phreeqcrm_mapped_by = where


def require_rm_mapped(rm, where: str) -> None:
    """在读/写浓度或 RunCells 之前确认映射已建立，否则硬失败。

    未映射就调用 GetConcentrations() 是进程级段错误（实测 exit 139，
    raw_raw.log），try/except 拦不住，所以必须在 Python 层提前拦住。

    为什么用自记属性而不是问库：实测 rm.GetBackwardMapping() /
    GetForwardMapping() 在 CreateMapping 之前就已经返回长度 1000、
    distinct=1000 的数组，与映射之后完全同形（D:\\tmp_pg_verify\\impl\\rm_disc.log
    的 BEFORE/AFTER 两行），库里没有可区分的状态可查。
    所以只能由"我们自己调用 CreateMapping 的那一行"来登记。
    对测试里的 Mock rm 而言 getattr 返回真值，本守卫自动退化为通过，
    不会干扰单元测试。
    """
    if rm is None:
        raise RuntimeError("%s 需要 rm，但传进来是 None" % where)
    if not getattr(rm, "_phreeqcrm_mapped_by", None):
        raise RuntimeError(
            "%s 要在未 CreateMapping 的 rm 上读写浓度/跑反应 —— 这会让 "
            "PhreeqcRM 直接段错误退出进程（实测 exit 139，"
            "D:\\tmp_pg_verify\\impl\\raw_raw.log），Python 层捕获不到。"
            "正确顺序：LoadDatabase -> RunString -> FindComponents -> "
            "对每个单元 InitialPhreeqcCell2Module -> Set* 物理参数 -> "
            "CreateMapping -> 之后才允许 GetConcentrations/RunCells。"
            % where)


SELECTED_OUTPUT_SPECIES: Tuple[str, ...] = (
    "H+", "OH-", "Na+", "Cl-", "Ca+2", "SO4-2", "NH4+", "NO3-",
    "CO2", "HCO3-", "CO3-2", "Fe+2", "Fe+3", "O2",
    # 合并库新增物种（碘/银/高锰酸根/有机拟元素）
    "MnO4-", "I-", "I2", "Ag+", "Acetate-", "HAcetate", "Ethanol",
    "Peroxide", "Sucrose", "Starch",
    # 溶解气体挥发要读的未电离形态：NH3(aq)（碱性挥发）、SO2(aq)（S(IV) 挥发）。
    # 不登记进 SELECTED_OUTPUT 就没有对应 m_ 列，挥发循环会静默跳过。
    "NH3", "SO2",
)


def selected_output_species(headings: Sequence[str]) -> List[str]:
    """从 SelectedOutput 标题提取实际可用的 -molalities 物种。"""
    species = []
    for heading in headings:
        heading = str(heading)
        if heading.startswith("m_") and "(mol/kgw)" in heading:
            species.append(heading[2:heading.index("(")])
    return species


# 默认配置参数
# 【c1 注记】DEFAULT_NX/NY/NZ=6 只作为本文件内三个函数的形参默认值存在，
# 生产链路并不使用它们：GUI 构造期 :584 -> initialize_chemistry_system() ->
# create_fully_initialized_phreeqcrm(nx=10, ny=10, nz=10) 显式传 10，
# 与 CoupledSimulation 侧 CHEM_GRID_DIM=10（10^3=1000 单元）对齐。
# 探针实测（D:\tmp_pg_verify\impl\b7a.log）n_cells=1000 也证实了这一点。
# 因此这里填 6 不代表运行时的网格规模；若有人改这几行想调网格，
# 必须同时改 coupled_simulation.CHEM_GRID_DIM，否则 rm 单元数与化学场单元数
# 不一致会直接触发 _initialize_particle_chemistry 的长度校验硬失败。
DEFAULT_NX = 6
DEFAULT_NY = 6
DEFAULT_NZ = 6
DEFAULT_NXYZ = DEFAULT_NX * DEFAULT_NY * DEFAULT_NZ
# PhreeqcRM 的 OpenMP 线程数。【上限 4，不要上调】
# 前提：必须是打过线程补丁的 wheel。原版 0.0.17/0.0.20 在 nt>1 时 RunCells 内
#   SIGSEGV(139)：CreateMapping 改 count_chemistry 后 SetEndCells 只重算均分区间、
#   不搬单元，worker 拿到自己不持有的 cell，Get_solution(j) 返回 NULL，而 release
#   构建把 assert 编译掉了。补丁另修：搬迁归属判据、nthreads>count_chemistry 的
#   非法硬失败、以及 RunCellsThread 全程持 GIL 导致化学串行。
#   补丁 D:\tmp_pg_verify\rm_build\phreeqcrm-thread-fix.v3.patch（3 文件 9 hunk）；
#   原版 0.0.17 备份 D:\tmp_pg_verify\venv_backup_017\（换回原版必须同时改回 1）。
# 本机 16 逻辑核实测（两条路径分开报，别混用）：
#   恒等映射 1000 单元 45.93→14.42ms(3.19×)，216 单元 9.81→4.05ms(2.42×)；
#   GUI 真实稀疏路径（每帧 n_sig 2~97）3.34→2.24ms(1.49×)，nt=2 为 2.20ms，
#   两者在噪声内持平；nt=8 稀疏反而退化到 2.84ms 且 CPU 翻倍。
#   两条路径各 nt 化学末态与 nt=1 均逐位相同（ndiff=0）。
DEFAULT_NTHREADS = 4

# ==================== 数据库路径（决策 D2：唯一真源 = 仓库根数据库文件）====================
# 原状态（已实测确证）：phreeqc_config.DATABASE_PATHS 与 utils.DATABASE_PATHS 是两份
# 互不相同的候选列表，且都按 cwd 解析；运行时两边都命中
# C:\phreeqc\database\phreeqc.dat，而 test_water_activity.py 用的是仓库根的 phreeqc.dat。
# 两个文件差 132 行化学定义（NaF 差 2.14 个 log_k ≈138×、氟石 delta_h/analytic 不同、
# 仓库版多 K+ + F- = KF、启用硝酸根→铵还原），于是"pytest 绿"根本不能代表"仿真用的库对"。
#
# 2026-12-02 起：运行时唯一真源 = 仓库根 phreeqc_merged.dat（由
# _scratch_db_merge.py 以仓库 phreeqc.dat 为骨架，把 LLNL/minteq 的碘、银、
# Mn(+6/+7)、有机酸与项目自定义相合并进来，并已用真 PhreeqcRM 探针验证）。
# 仓库根 phreeqc.dat 保留为骨架/回归基线；系统安装路径仍只是 fallback。
# 测试端必须同样走 find_phreeqc_database()，避免再次出现"测试与运行不同源"。
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_DATABASE_PATH = os.path.join(PROJECT_ROOT, "phreeqc.dat")
REPO_MERGED_DATABASE_PATH = os.path.join(PROJECT_ROOT, "phreeqc_merged.dat")

# 系统安装位置（仅 fallback；不再包含 "../phreeqc.dat" —— 它会随 cwd 漂到上一级目录）
# 注：PITZER.DAT 路线本轮不启用，保留注释以免丢失作者意图。
# "PITZER.DAT",
SYSTEM_DATABASE_PATHS = [
    r"C:\phreeqc\database\phreeqc.dat",
    r"C:\Program Files\USGS\phreeqc\database\phreeqc.dat",
    r"/usr/local/share/phreeqc/phreeqc.dat",
    r"/usr/share/phreeqc/phreeqc.dat",
]


def find_phreeqc_database() -> Optional[str]:
    """返回唯一真源数据库的绝对路径。

    解析顺序（决策 D2）：仓库根 phreeqc_merged.dat → 仓库根 phreeqc.dat
    → 系统安装路径。合并库缺失时退回骨架库并记 error；骨架库不含碘/银/
    高锰酸根/乙酸根等 SELECTED_OUTPUT 物种，实测 RunString 返回 -7，
    启动会硬失败（不是"少几种物质但仍能跑"）。
    找不到时返回 None 并记 error；调用方必须硬失败，不得静默换成别的库。
    """
    if os.path.isfile(REPO_MERGED_DATABASE_PATH):
        path = os.path.abspath(REPO_MERGED_DATABASE_PATH)
        _chem_logger.info("使用仓库合并数据库: %s", path)
        return path

    if os.path.isfile(REPO_DATABASE_PATH):
        path = os.path.abspath(REPO_DATABASE_PATH)
        _chem_logger.error(
            "仓库根 %s 缺失，退回骨架库 %s —— 骨架库缺碘/银/高锰酸根/"
            "乙酸根等 SELECTED_OUTPUT 物种，RunString 会返回 -7，启动将硬失败；"
            "请补回合并库",
            REPO_MERGED_DATABASE_PATH, path)
        return path

    for db_path in SYSTEM_DATABASE_PATHS:
        if os.path.isfile(db_path):
            path = os.path.abspath(db_path)
            _chem_logger.error(
                "仓库根 %s 缺失，退回系统数据库 %s —— "
                "此时测试结果与运行结果不同源，请尽快补回仓库文件",
                REPO_DATABASE_PATH, path)
            return path

    _chem_logger.error(
        "未找到任何 PHREEQC 数据库（仓库根 %s 与系统路径都不存在）", REPO_DATABASE_PATH)
    return None


# ==================== 化学组分的唯一权威（决策 D7）====================
# 实测确证：SetComponentH2O(False) 下 phreeqcrm 0.0.17 + 本数据库
#   rm.GetComponentCount() == 5
#   rm.GetComponents()    == ['H', 'O', 'Charge', 'Cl', 'Na']
# 而旧代码到处硬写 ['H+', 'OH-', 'Na+', 'Cl-']（那是"物种名"，不是"组分名"）。
# 后果：所有 dict.get(comp_name, ...) 全部落到默认分支 → 传给 SetConcentrations
# 的是全零数组（连水都没有）→ PhreeqcRM 报 "Oxygen Mass of oxygen has not
# converged" 后 RunCells 失败并让整个进程 exit(127)。
def require_components(rm) -> List[str]:
    """组分名的唯一入口。拿不到就硬失败，绝不返回猜出来的列表。"""
    if rm is None:
        raise RuntimeError(
            "化学组分必须来自 PhreeqcRM.GetComponents()，但 rm 为 None；"
            "禁止使用任何硬编码组分名。")
    n_comp = int(rm.GetComponentCount())
    names = [str(c) for c in rm.GetComponents()]
    if n_comp == 0 or len(names) != n_comp:
        raise RuntimeError(
            f"PhreeqcRM 组分信息异常: GetComponentCount()={n_comp}, "
            f"len(GetComponents())={len(names)}")
    return names


# 决策 D6：中性水的元素总量（mol/L），键必须是"真实组分名"。
# 55.35 mol/L = 1000/18.015（水的摩尔浓度）；H 元素 = 2 × 55.34 ≈ 110.68。
#
# 【实测补充，本轮新增】H=110.68 比 2×O=110.70 少 0.02 mol/L，这 0.02 在
# PHREEQC 里以溶解氧的形式出现：实测 pH 6.997 / pe 13.94 / O2 5.0e-3 mol/L
# （探针 _probe_chem_species10）。也就是说本表描述的是"含溶解氧的水"。
# 这个值不能随手改成 H=2×O：无氧水实测 pe≈-2 ~ -8，碳酸水会有一半碳被还原
# 成 CH4（_probe_chem_species11），碳酸盐平衡示例直接失真。
# 因此保留 110.68 作为氧化性基线，新液体都在这个基线上叠加；只有"亚铁水"
# 故意用 H=2×O 造无氧环境（见 FERROUS_WATER_COMPOSITION 的注释）。
NEUTRAL_WATER_COMPOSITION = {
    'H': 110.68,
    'O': 55.35,
    'Charge': 0.0,
    'C': 0.0,
    'Cl': 0.0,
    'Fe': 0.0,
    'Na': 0.0,
}

# 源溶液按"元素总量"表达（不是物种名）：PHREEQC 自己从元素总量解物种分布。
# 旧写法把 H+/OH-/Cl-/Na+（物种）和 H/O/Charge（组分）混在一张表里，
# 真实组分查表时 H+/OH-/Cl-/Na+ 三个键永远不命中，只剩 1e-6 微量默认值，
# 于是"pH=3 的盐酸"实际拿到的是 1e-6 的 Cl —— 酸源等于没加。
#
# HCl 1e-3 mol/L ：H +1e-3、Cl +1e-3（电荷由体系自平衡，Charge 记 0）
ACIDIC_WATER_COMPOSITION = {
    'H': 110.68 + 1.0e-3,
    'O': 55.35,
    'Charge': 0.0,
    'C': 0.0,
    'Cl': 1.0e-3,
    'Fe': 0.0,
    'Na': 0.0,
}

# NaOH 1e-3 mol/L ：Na +1e-3、O +1e-3、H +1e-3
ALKALINE_WATER_COMPOSITION = {
    'H': 110.68 + 1.0e-3,
    'O': 55.35 + 1.0e-3,
    'Charge': 0.0,
    'C': 0.0,
    'Cl': 0.0,
    'Fe': 0.0,
    'Na': 1.0e-3,
}

# ── 示例场景用液体（4..7）───────────────────────────────────────────────
# 以下数值全部由 _probe_chem_species10 按生产路径（CreateMapping + RunCells）
# 实测核对过，括号里是实测结果，不是理论估算。

# 4 碳酸水：CO2 1e-3 mol/L。
#   实测 pH 4.68 / pe 16.24；碳形态 CO2 9.82e-4、HCO3- 2.1e-5、CO3-2 5e-11。
#   即"纯 CO2 溶于水"，酸性来自碳酸自身解离，不是外加酸。
CARBONIC_WATER_COMPOSITION = {
    'H': 110.68,
    'O': 55.35,
    'Charge': 0.0,
    'C': 1.0e-3,
    'Cl': 0.0,
    'Fe': 0.0,
    'Na': 0.0,
}

# 5 碳酸氢钠水：NaHCO3 1e-3 mol/L（Na 与 C 各 1e-3）。
#   实测 pH 8.27 / pe 12.63；碳形态 HCO3- 9.82e-4、CO3-2 9.5e-6、CO2 1.1e-5。
#   H 额外 +1e-3 是 HCO3- 自带的那一个氢，不能省（省掉会变成 Na2CO3 的碱性水）。
BICARBONATE_WATER_COMPOSITION = {
    'H': 110.68 + 1.0e-3,
    'O': 55.35,
    'Charge': 0.0,
    'C': 1.0e-3,
    'Cl': 0.0,
    'Fe': 0.0,
    'Na': 1.0e-3,
}

# 6 亚铁水：FeCl2 1e-3 mol/L，故意做成无氧。
#   H 取恰好 2×O=110.70（不留氧），实测 pH 6.29 / pe -1.96 / O2 0，
#   Fe 全部以 Fe2+ 存在（1.0e-3），没有 Fe(OH)3 沉淀。
#   这就是"地下水里的二价铁"：一旦遇到含氧水（液体 7），pe 升到 +17，
#   Fe2+ 被氧化成 Fe3+ 并水解沉淀，溶解态铁降到 ~1e-5（见 6+7 混合实测）。
FERROUS_WATER_COMPOSITION = {
    'H': 110.70,
    'O': 55.35,
    'Charge': 0.0,
    'C': 0.0,
    'Cl': 2.0e-3,
    'Fe': 1.0e-3,
    'Na': 0.0,
}

# 7 曝气水：在中性水基线上把 O 再加 1e-3，多出来的氧以溶解氧存在。
#   实测 pH 7.00 / pe 13.95 / O2 5.5e-3（中性水本身已有 5.0e-3）。
AERATED_WATER_COMPOSITION = {
    'H': 110.68,
    'O': 55.35 + 1.0e-3,
    'Charge': 0.0,
    'C': 0.0,
    'Cl': 0.0,
    'Fe': 0.0,
    'Na': 0.0,
}

WATER_COMPOSITIONS = {
    1: NEUTRAL_WATER_COMPOSITION,
    2: ACIDIC_WATER_COMPOSITION,
    3: ALKALINE_WATER_COMPOSITION,
    4: CARBONIC_WATER_COMPOSITION,
    5: BICARBONATE_WATER_COMPOSITION,
    6: FERROUS_WATER_COMPOSITION,
    7: AERATED_WATER_COMPOSITION,
}
# 【本轮新增】液体 8..12（食盐水 / 硫酸铜 / 稀硫酸 / 氯化铁 / 石灰水）。
# 成分表由 substances.new_liquid_compositions() 提供，口径与上面 1..7 相同：
# 元素总量 mol/L。加进来之后，粒子播种（seed_particle_chemistry）不需要任何
# 改动就能支持这些液体 —— 它只认 WATER_COMPOSITIONS 的键。
WATER_COMPOSITIONS.update(_substances.new_liquid_compositions())

# ==================== 液体浓度（用户可调）====================
# 上面那批表是"默认浓度下的元素总量"，数值都是实测核对过的，不动它们。
# 浓度滑块改的是溶质的摩尔浓度：在默认表上按化学计量补差值，
# 所以 molarity = 默认值时返回的表与原表逐位相同（回归可验）。
#
# 每 mol/L 溶质贡献多少 mol/L 元素，就是它的化学式系数（含结晶水/电离出的氢）：
#   HCl → H 1、Cl 1；H2SO4 → H 2、S 1、O 4；HNO3 → H 1、N 1、O 3
# 上限取"实测 RunCells 仍然收敛"的范围（探针 _scratch_acid_probe.py：
# 三种强酸 1e-6 ~ 10 mol/L 全部 status=0，pH 3.01 / 0.15 / -0.85 逐级对应
# 1e-3 / 1 / 10 mol/L），再往上贴实际试剂浓度。
LIQUID_CONCENTRATIONS: Dict[int, Tuple[Dict[str, float], float, float]] = {
    1: ({}, 0.0, 0.0),                                  # 纯水：没有溶质可调
    2: ({'H': 1.0, 'Cl': 1.0}, 1.0e-3, 12.0),           # 盐酸，浓盐酸约 12 mol/L
    3: ({'Na': 1.0, 'O': 1.0, 'H': 1.0}, 1.0e-3, 10.0),  # 氢氧化钠
    4: ({'C': 1.0, 'O': 2.0}, 1.0e-3, 1.0),              # 碳酸水 CO2
    5: ({'Na': 1.0, 'H': 1.0, 'C': 1.0, 'O': 3.0}, 1.0e-3, 1.2),   # NaHCO3
    6: ({'Fe': 1.0, 'Cl': 2.0}, 1.0e-3, 1.0),            # 氯化亚铁（无氧基线）
    7: ({'O': 2.0}, 5.0e-4, 1.0e-2),                     # 曝气水：按溶解 O2 计
    8: ({'Na': 1.0, 'Cl': 1.0}, 0.1, 6.1),               # 食盐水，溶解度 6.1 mol/L
    9: ({'Cu': 1.0, 'S': 1.0, 'O': 4.0}, 0.1, 1.3),      # 硫酸铜
    10: ({'H': 2.0, 'S': 1.0, 'O': 4.0}, 0.1, 18.0),     # 硫酸，浓硫酸约 18 mol/L
    11: ({'Fe': 1.0, 'Cl': 3.0}, 0.01, 2.0),             # 氯化铁
    12: ({'Ca': 1.0, 'O': 2.0, 'H': 2.0}, 0.02, 0.05),   # 石灰水，常温饱和约 0.02
    13: ({'H': 1.0, 'N': 1.0, 'O': 3.0}, 0.1, 15.0),     # 硝酸，浓硝酸约 15 mol/L
    14: ({'Acetate': 1.0}, 0.1, 2.0),                     # 醋酸（拟元素整分子），浓醋酸约 17 M，取收敛上限
    15: ({'Ethanol': 1.0}, 0.1, 10.0),                    # 乙醇（拟元素整分子）
    16: ({'Peroxide': 1.0}, 0.1, 10.0),                   # 双氧水（拟元素整分子），30% 约 9.8 M
}


def liquid_molarity_bounds(fluid_type: int) -> Tuple[float, float, float]:
    """该液体的 (默认摩尔浓度, 允许上限, 溶质元素计量表)。

    上限为 0 表示这种液体没有溶质可调（只有纯水）。
    """
    try:
        stoich, default_m, max_m = LIQUID_CONCENTRATIONS[int(fluid_type)]
    except KeyError as exc:
        raise KeyError(
            f"流体类型 {fluid_type!r} 没有登记浓度模型；"
            f"可选 {sorted(LIQUID_CONCENTRATIONS)}") from exc
    return float(default_m), float(max_m), dict(stoich)


def liquid_composition(fluid_type: int,
                       molarity: Optional[float] = None) -> Dict[str, float]:
    """按用户设定的摩尔浓度给出元素总量表（mol/L）。

    口径与 WATER_COMPOSITIONS 完全一致（元素总量，不是物种名），只是溶质那一块
    按 (molarity - 默认浓度) × 化学式系数补差值。molarity 缺省或等于默认值时
    返回的表与原表逐位相同。
    """
    fluid_type = int(fluid_type)
    base = WATER_COMPOSITIONS.get(fluid_type)
    if base is None:
        raise KeyError(
            f"流体类型 {fluid_type!r} 没有成分表；"
            f"可选 {sorted(WATER_COMPOSITIONS)}")
    default_m, max_m, stoich = liquid_molarity_bounds(fluid_type)
    table = dict(base)
    if molarity is None:
        return table
    molarity = float(molarity)
    if not math.isfinite(molarity) or molarity < 0.0:
        raise ValueError(f"液体 {fluid_type} 的摩尔浓度非法: {molarity!r} mol/L")
    if not stoich:
        if molarity > 0.0:
            raise ValueError(
                f"流体类型 {fluid_type} 没有溶质，不能设浓度（收到 {molarity} mol/L）")
        return table
    if molarity > max_m:
        raise ValueError(
            f"流体类型 {fluid_type} 的摩尔浓度 {molarity} mol/L 超过上限 {max_m}："
            "再高 PHREEQC 的 state-0 模型已经失真（实测 pH 低于 -0.85），拒绝硬算。")
    delta = molarity - default_m
    if delta == 0.0:
        return table
    for element, per_mol in stoich.items():
        table[element] = float(table.get(element, 0.0)) + delta * float(per_mol)
        if table[element] < 0.0:
            raise ValueError(
                f"流体类型 {fluid_type} 在 {molarity} mol/L 时元素 {element} "
                f"总量会变成 {table[element]:.6g}（默认表里只有 "
                f"{base.get(element, 0.0):.6g}）——该液体的默认浓度就是它的下限。")
    return table


# 液体类型 → 界面显示名。GUI 的 Ctrl+滚轮切换、液体标签都用这一张表，
# 不再在三个地方各写一份 ["水", "酸性溶液", "碱性溶液"]。
FLUID_TYPE_NAMES = {
    1: "水",
    2: "盐酸 (HCl)",
    3: "氢氧化钠溶液 (NaOH)",
    4: "碳酸水 (CO₂)",
    5: "碳酸氢钠水 (NaHCO₃)",
    6: "亚铁水 (Fe²⁺)",
    7: "曝气水 (O₂)",
}
for _liq in _substances.LIQUID_SUBSTANCES:
    if _liq.fluid_type > 7 and _liq.is_placeable:
        FLUID_TYPE_NAMES[_liq.fluid_type] = _liq.name

# 数据库里真实存在的元素/组分名集合。用于区分两类"查不到"：
#   - 元素本来就是 0（例如中性水里没有 Cu）→ 静默按 0.0，这是设计内的；
#   - 名字根本不是组分（例如旧代码写的 'H+'、'Cl-' 物种名）→ error。
# 后者是上一轮 b1/b4 花很大力气才抓出来的错误，必须继续报错。
DATABASE_COMPONENT_NAMES = frozenset({
    'H', 'O', 'Charge', 'C', 'Ca', 'Mg', 'Na', 'K', 'Fe', 'Mn', 'Al',
    'Ba', 'Sr', 'Si', 'Cl', 'S', 'N', 'B', 'P', 'F', 'Li', 'Br', 'Zn',
    'Cd', 'Pb', 'Cu',
    # 合并库新增（phreeqc_merged.dat）：碘、银、Mn(+6/+7) 之外的有机拟元素
    'I', 'Ag', 'Acetate', 'Citrate', 'Formate', 'Tartarate',
    'Ethanol', 'Peroxide', 'Sucrose', 'Starch',
})


def composition_values(comp_names: List[str],
                       table: Dict[str, float],
                       logger=None) -> List[float]:
    """按 comp_names 顺序从任意组分表取值。

    未命中分两种（本轮细化，避免加了固相后每个粒子刷一条 error）：
      - 名字是数据库里真实存在的组分、只是这张成分表没列 → 0.0（静默）；
      - 名字根本不是组分（物种名、拼写错误）→ 0.0 + error，绝不静默。
    """
    values = []
    unknown = []
    for name in comp_names:
        if name in table:
            values.append(float(table[name]))
        else:
            values.append(0.0)
            if name not in DATABASE_COMPONENT_NAMES:
                unknown.append(name)
    if unknown:
        msg = ("组分 %s 不是数据库组分名，已按 0.0 处理；"
               "如果它应当有投入，请用 GetComponents() 给出的名字补全成分表。"
               % (sorted(set(unknown))))
        (logger or _chem_logger).error(msg)
    return values


def neutral_water_values(comp_names: List[str], logger=None) -> List[float]:
    """按 comp_names 顺序取中性水组分含量（决策 D6）。"""
    return composition_values(comp_names, NEUTRAL_WATER_COMPOSITION, logger)


def build_component_major_concentrations(comp_names: List[str],
                                         n_cells: int,
                                         logger=None) -> np.ndarray:
    """构造 PhreeqcRM 输入用的 component-major 一维数组。

    PhreeqcRM 约定（Concentrations2Utility 文档："Array contains n values
    for each component in sequence"）：
        [comp0_cell0, comp0_cell1, ..., comp0_cellN-1, comp1_cell0, ...]
    即组分在外层、单元在内层 —— 长度 = n_comp * n_cells。
    旧实现注释写着 component-major，实际循环是 cell-major（单元在外层），
    两者对同一 API 用了相反的布局；本轮统一到 component-major。
    """
    values = np.asarray(neutral_water_values(comp_names, logger), dtype=np.float64)
    return np.repeat(values, int(n_cells))


# ==================== 固相 / 气相：现场投放的输入构造 ====================
# 实测依据（D:\tmp_pg_verify\substance_probe3.log / probe4b_*.log）：
#   - EQUILIBRIUM_PHASES 的列是 `相名 <目标SI> <摩尔数>`，第二列是目标饱和
#     指数不是摩尔数；放置固体必须写 `相名 0 <moles>`。
#   - 给单元换相组合要用 InitialEquilibriumPhases2Module 指向一个新块，
#     -1 表示该单元不动（probe3：重传 cell2 后 cell0/1 的相量逐位不变）。
#   - 每单元只能指向一个块，所以"同单元多种固体"必须合成一个块。
def initial_equilibrium_block_count() -> int:
    """按需注册固相时保留的 EQUILIBRIUM_PHASES 块号数量。"""
    return len(_substances.all_solid_phase_names())


def initial_gas_block_count() -> int:
    """按需注册气体组分时保留的 GAS_PHASE 块号数量。"""
    return len(_substances.all_gas_component_names())


def build_equilibrium_phases_block_input(block_index: int,
                                         phase_amounts: Sequence[Tuple[str, float]]
                                         ) -> str:
    """构造"一个单元当前固相组合"的输入串（新块）。

    Args:
        block_index: PHREEQC 输入里的块编号（> 注册块数，且会话内不复用）
        phase_amounts: [(相名, 剩余摩尔数), ...]，摩尔数必须是**剩余量**，
            因为块里的数字就是下一轮的初始量。
    """
    idx = int(block_index)
    if idx <= initial_equilibrium_block_count():
        raise ValueError(
            "块号 %d 会覆盖启动注册块（前 %d 个）。"
            % (idx, initial_equilibrium_block_count()))
    lines = ["EQUILIBRIUM_PHASES %d" % idx]
    for name, moles in phase_amounts:
        m = float(moles)
        if not np.isfinite(m) or m < 0.0:
            raise ValueError("相 %r 的摩尔数非法: %r" % (name, moles))
        if m > 0.0:
            lines.append("    %s 0 %r" % (name, m))
    if len(lines) == 1:
        raise ValueError("块 %d 没有任何相（mol>0）" % idx)
    lines.append("END")
    return "\n".join(lines) + "\n"


def build_gas_phase_input(block_index: int, volume_l: float,
                          comp_moles: Sequence[Tuple[str, float]]) -> str:
    """构造 GAS_PHASE 输入块（定体积），供 InitialGasPhases2Module 使用。"""
    idx = int(block_index)
    lines = ["GAS_PHASE %d" % idx, "    -fixed_volume",
             "    -volume %r" % float(volume_l)]
    for comp, moles in comp_moles:
        m = float(moles)
        if not np.isfinite(m) or m < 0.0:
            raise ValueError("气体组分 %r 的摩尔数非法: %r" % (comp, moles))
        lines.append("    %s %r" % (comp, m))
    lines.append("END")
    return "\n".join(lines) + "\n"


def register_substance_components(rm: PhreeqcRM, substance) -> List[str]:
    """只登记该物质实际含有的元素，并返回新追加的组分名。"""
    current = set(require_components(rm))
    blocks: List[str] = []

    if substance.phase == _substances.PHASE_LIQUID:
        composition = WATER_COMPOSITIONS.get(int(substance.fluid_type))
        if composition is None:
            raise ValueError(f"液体 {substance.key!r} 没有成分表")
        elements = [
            name for name, value in composition.items()
            if name not in ("H", "O", "Charge") and float(value) != 0.0
            and name not in current
        ]
        if elements:
            lines = [
                f"SOLUTION {int(substance.fluid_type)}",
                "    units mol/L",
                "    temp 25.0",
                "    pH 7.0 charge",
            ]
            for name in elements:
                input_name = {"S": "S(6)", "Fe": "Fe(2)"}.get(name, name)
                lines.append(f"    {input_name} 1.0e-12")
            lines.append("END")
            blocks.append("\n".join(lines))
    elif substance.phase == _substances.PHASE_SOLID:
        phase_names = _substances.all_solid_phase_names()
        block_index = phase_names.index(substance.phase_name) + 1
        blocks.append(
            f"EQUILIBRIUM_PHASES {block_index}\n"
            f"    {substance.phase_name} 0 1.0e-12\nEND")
    elif substance.phase == _substances.PHASE_GAS:
        gas_names = _substances.all_gas_component_names()
        for name, _ratio in substance.gas_components:
            block_index = gas_names.index(name) + 1
            blocks.append(
                f"GAS_PHASE {block_index}\n"
                "    -fixed_volume\n"
                "    -volume 0.001\n"
                f"    {name} 1.0e-12\nEND")
    else:
        raise ValueError(f"未知物质相态: {substance.phase!r}")

    if not blocks:
        return []
    # 【实测修复：workers 必须为 False】这些块只是给 InitialPhreeqc 里的
    # 注册/分配用的定义（后续由 InitialX2Module 搬到单元），不能在 worker
    # 的 IPhreeqc 里执行：裸 SOLUTION/GAS_PHASE 块没有配套单元，执行后会在
    # worker 状态里留下以"块号"为键的残留（probe：GAS_PHASE 30 → 键 30），
    # 而 worker 的单元状态恰以紧凑序号为键 —— 稀疏映射下紧凑 8/9/10 就是
    # 真实网格单元 100/120/140，残留的气相会溶进这些无关单元
    # （实测 H2O2 单元 pH 1.847、Cl 0.0158，来自错挂的 HCl 块）。
    status = rm.RunString(False, True, True, "\n".join(blocks))
    if status != 0:
        raise RuntimeError(f"登记物质 {substance.key!r} 的元素失败: status={status}")
    rm.FindComponents()
    updated = require_components(rm)
    added = [name for name in updated if name not in current]
    _chem_logger.info(
        "物质 %s 按需登记元素: %s -> %s", substance.key,
        sorted(current), updated)
    return added


def create_robust_phreeqcrm_instance(nxyz: int = DEFAULT_NXYZ, 
                                   nthreads: int = DEFAULT_NTHREADS) -> Optional[PhreeqcRM]:
    """
    创建健壮的PHREEQCRM实例，包含错误处理和配置优化
    
    Args:
        nxyz: 网格单元总数
        nthreads: 线程数
        
    Returns:
        PhreeqcRM实例或None（如果失败）
    """
    if not PHREEQC_AVAILABLE:
        _chem_logger.error("PHREEQCRM不可用")
        return None
        
    try:
        # 创建实例
        rm = PhreeqcRM(nxyz, nthreads)
        # 【发现 1 修复】登记实例唯一性：同进程第二个存活 PhreeqcRM 直接硬失败。
        _register_rm(rm, "phreeqc_config.create_robust_phreeqcrm_instance",
                     nxyz=nxyz, nthreads=nthreads)

        rm.SetComponentH2O(False)  # <-- 移到这里，最优先级
        
        # 基本配置
        rm.SetErrorOn(True)
        rm.SetErrorHandlerMode(1)  # 详细错误模式
        
        # 性能优化设置
        rm.SetRebalanceByCell(True)
        rm.SetRebalanceFraction(0.1)
        rm.SetSpeciesSaveOn(False)
        rm.SetPartitionUZSolids(False)
        
        # 单位设置
        rm.SetUnitsSolution(2)  # mol/L
        # 【本轮新增，实物实测依据】纯相 / 气体的单位用 0 号选项：
        #   option 0（默认）：Mc = Mp × RV；RV = 1 L 时输入摩尔数就是单元摩尔数。
        #   option 1：Mc = Mp × 孔隙度 × RV —— 探针 probe6 实测 P=0.3 时
        #     输入 0.01 mol 的方解石在单元里只有 0.003 mol，差 3.3 倍。
        # 现场新增固相时要求"放了多少摩尔就是多少摩尔"，所以显式选 0。
        # （此前只写过 SetUnitsPPassemblage(1)，但当时全仓没有任何平衡相，
        #   该选项从未生效过，改动不影响已有液体的化学结果。）
        rm.SetUnitsPPassemblage(0)
        rm.SetUnitsGasPhase(0)
        rm.SetUnitsExchange(1)
        
        _chem_logger.info("PHREEQCRM实例创建成功")
        return rm

    except RuntimeError:
        # 单例守卫（_register_rm）抛的是 RuntimeError。若被下面这个
        # 宽 except 吞掉并 return None，调用方会以为"PHREEQC 不可用"，
        # 进而去走第二条初始化路径 —— 那正是决策 D4 禁止的静默降级。
        _chem_logger.error("PHREEQCRM 实例登记被拒绝（进程内已有存活实例）")
        raise
    except Exception as e:
        _chem_logger.error(f"创建PHREEQCRM实例失败: {e}")
        return None

def load_phreeqc_database(rm: PhreeqcRM) -> bool:
    """
    加载PHREEQC数据库
    
    Args:
        rm: PhreeqcRM实例
        
    Returns:
        bool: 是否成功加载
    """
    db_path = find_phreeqc_database()
    if not db_path:
        _chem_logger.error("找不到PHREEQC数据库文件")
        return False
    rm.SetPrintChemistryOn(True, True, True)
    rm.SetFilePrefix("phreeqc")
    try:
        rm.LoadDatabase(db_path)
        _chem_logger.info(f"成功加载数据库: {db_path}")
        return True
    except Exception as e:
        _chem_logger.error(f"加载数据库失败 {db_path}: {e}")
        return False

def setup_default_chemical_system(rm: PhreeqcRM) -> bool:
    """
    设置默认的化学系统（酸碱中和反应）
    
    Args:
        rm: PhreeqcRM实例
        
    Returns:
        bool: 是否成功设置
    """
    # 1. 必须在 FindComponents 之前设置！
    rm.SetComponentH2O(False)
    try:
        solid_phases = _substances.all_solid_phase_names()
        gas_comps = _substances.all_gas_component_names()
        custom_phases = _substances.custom_phase_definitions()

        # 启动只定义水；其他元素在用户实际投放对应物质时再追加。
        input_string = """
        SOLUTION 1
            units mol/L
            temp 25.0
            pH 7.0
            density 1.0
        END

        PHASES
%(custom_phases)s

        SELECTED_OUTPUT 1
            -reset false
            -pH
            -pe
            -water
            -molalities %(species_names)s
            -saturation_indices %(si_names)s
            -equilibrium_phases %(eq_names)s
            -gas %(gas_names)s
            -user_punch true
        END

        USER_PUNCH 1
            -headings aH2O
            -start
            10 PUNCH ACT("H2O")
            -end
        END
        """ % {
            'custom_phases': custom_phases,
            'eq_names': " ".join(solid_phases),
            'si_names': " ".join(solid_phases),
            'gas_names': " ".join(gas_comps),
            'species_names': " ".join(SELECTED_OUTPUT_SPECIES),
        }
        _chem_logger.info(
            "化学输入仅注册中性水；%d 个自定义相定义待按需引用",
            len(custom_phases.split("\n")) // 3 if custom_phases else 0)

        # 运行输入字符串
        status = rm.RunString(True, True, True, input_string)
        if status != 0:
            raise RuntimeError(
                "RunString 返回 %r：SOLUTION/PHASES/EQUILIBRIUM_PHASES/"
                "GAS_PHASE/SELECTED_OUTPUT 定义被 PHREEQC 拒绝。" % (status,))
        # 识别化学组分
        rm.FindComponents()
        
        # 【修复 b1/D7】组分名只能来自 rm；0 个组分是配置错误，不是"用默认值"的理由。
        comps = require_components(rm)
        ncomps = len(comps)
        _chem_logger.info(f"检测到 {ncomps} 个化学组分: {comps}")

        return True
        
    except Exception as e:
        _chem_logger.error(f"设置化学系统失败: {e}")
        return False

def initialize_grid_distribution(rm: PhreeqcRM, nx: int = DEFAULT_NX, 
                               ny: int = DEFAULT_NY, nz: int = DEFAULT_NZ) -> bool:
    """
    初始化网格分布和初始条件
    
    Args:
        rm: PhreeqcRM实例
        nx, ny, nz: 网格维度
        
    Returns:
        bool: 是否成功初始化
    """
    try:
        nxyz = nx * ny * nz

        # 【本轮实测修复：孔隙度必须先于 InitialPhreeqcCell2Module】
        # 单元中的水量 = 孔隙度 × 饱和度 × 代表体积，而这一乘积是在
        # "把初始溶液装进单元"的那一刻定下来的。实测（probe8，用
        # kgw = 溶解摩尔数 / 质量摩尔浓度 反推）：
        #   SetPorosity(0.3) 在 InitialPhreeqcCell2Module **之前** → kgw=0.299
        #   SetPorosity(0.3) 在 InitialPhreeqcCell2Module **之后** → kgw=0.0997
        # 即旧顺序下单元实际跑在默认孔隙度 0.1 上（注释写 0.3，实际 0.1），
        # 每单元水量只有 0.1 L。放置固体后溶解造成的浓度变化会因此放大 3 倍，
        # 所以必须把物理参数整体挪到装载溶液之前。
        rm.SetTimeStep(0.017)  # 17ms
        rm.SetTemperature([25.0] * nxyz)
        rm.SetPressure([1.0] * nxyz)
        rm.SetPorosity([0.3] * nxyz)
        rm.SetSaturationUser([1.0] * nxyz)
        rm.SetRepresentativeVolume([1.0] * nxyz)
        rm.SetComponentH2O(False)

        # 【决策 D8 —— 用户裁决：启动化学场改为全中性】
        # 原来的"空间分布策略"在启动时就把 180 个单元铺成酸性(溶液2)、
        # 80 个铺成碱性(溶液3)，于是 0 粒子时 pH 图层就有 2.04/11.95 的热区
        # （上一轮实测：run11 的"网格化学初值布局完成 … 酸性 180、碱性 80"）。
        # 现在整个场只铺背景溶液（中性），酸/碱只在用户点击生成粒子时
        # 按该粒子的 fluid_type 赋予 —— 唯一入口是
        # CoupledSimulation.seed_particle_chemistry(ids, fluid_type)
        # （coupled_simulation.py:315，组分表 = phreeqc_config.WATER_COMPOSITIONS）。
        # 其它溶液与元素在用户实际投放时按需登记，这里只铺中性水。
        for i in range(nxyz):
            rm.InitialPhreeqcCell2Module(1, [i])

        # 【清理 c3 同类】原先这里是逐单元 print(x, y, z, " acid")，
        # 每次启动往控制台倒 260 行，既不说明结果也拦不住问题。
        # 换成一条汇总 INFO：单元化学初值的布局是"发现 2"的核心事实，
        # 需要用一条可比对的日志记录，而不是 260 行噪音。
        # （只改日志，不改任何 InitialPhreeqcCell2Module 的分配策略。）
        _chem_logger.info(
            "网格化学初值布局完成: %d×%d×%d=%d 单元 —— 全部为背景溶液(溶液1，中性)。"
            "决策 D8：酸/碱不再预铺，只有点击生成粒子时才按 fluid_type 赋酸/碱性。",
            nx, ny, nz, nxyz)

        # 创建映射
        grid2chem = list(range(nxyz))
        # 【c3】原来这里 print(grid2chem) 把 1000 个整数整个打进 stdout，
        # 既不是诊断信息也不可核对，只把日志冲掉。要核对映射请读
        # rm.GetForwardMapping()，不要把上千个元素当日志打印。
        rm.CreateMapping(grid2chem)
        # 【发现 1 修复】登记"此 rm 已建立网格↔化学映射"。
        # 未 CreateMapping 就读 GetConcentrations() 是进程级段错误
        # （实测 raw_raw.log exit 139），Python 层拦不住，只能靠这个标记前置拦截。
        mark_rm_mapped(rm, "phreeqc_config.initialize_grid_distribution")

        # 运行初始平衡
        _chem_logger.info("运行初始化学平衡...")
        status = rm.RunCells()
        if status != 0:
            _chem_logger.warning(f"初始平衡返回状态: {status}")
        
        _chem_logger.info("网格分布初始化完成")
        return True

    except RuntimeError:
        # 守卫类错误必须原样上抛，不能降级成 return False：
        # create_fully_initialized_phreeqcrm 见 False 会 return None，
        # GUI 见 None 就去建第二个 PhreeqcRM（决策 D7 禁止的第三条路）。
        _chem_logger.error("网格分布初始化被守卫拦下，硬失败上抛")
        raise
    except Exception as e:
        _chem_logger.error(f"网格分布初始化失败: {e}")
        return False

def get_chemical_status(rm: PhreeqcRM) -> Dict:
    """
    获取化学系统的当前状态
    
    Args:
        rm: PhreeqcRM实例
        
    Returns:
        dict: 包含系统状态信息的字典
    """
    # 【发现 1 修复】GetConcentrations() 在未 CreateMapping 的 rm 上是
    # 进程级段错误（实测 raw_raw.log exit 139），必须先过守卫。
    require_rm_mapped(rm, "phreeqc_config.get_chemical_status")
    try:
        status = {
            'component_count': rm.GetComponentCount(),
            'components': [str(c) for c in rm.GetComponents()],
            'concentrations': rm.GetConcentrations(),
            'time': rm.GetTime(),
            'time_step': rm.GetTimeStep()
        }

        # SelectedOutput 的一维 API 返回值是列主序，必须先按 API 行列数还原。
        try:
            n_outputs = int(rm.GetSelectedOutputCount())
            headings = [str(h) for h in rm.GetSelectedOutputHeadings()]
            status['selected_output_count'] = 0
            status['selected_output_headings'] = headings
            if n_outputs > 0 and 'pH' in headings:
                so = np.asarray(rm.GetSelectedOutput(), dtype=np.float64)
                n_rows = int(rm.GetSelectedOutputRowCount())
                n_cols = int(rm.GetSelectedOutputColumnCount())
                status['selected_output_count'] = n_cols
                if n_cols != len(headings):
                    raise ValueError(
                        f"SelectedOutput 列数 {n_cols} != 标题数 {len(headings)}")
                if so.ndim == 1:
                    if so.size != n_rows * n_cols:
                        raise ValueError(
                            f"SelectedOutput 长度 {so.size} != {n_rows}×{n_cols}")
                    so = so.reshape((n_cols, n_rows)).T
                elif so.ndim == 2:
                    if so.shape == (n_cols, n_rows):
                        so = so.T
                    elif so.shape != (n_rows, n_cols):
                        raise ValueError(
                            f"SelectedOutput 形状 {so.shape} 与 "
                            f"{n_rows}×{n_cols} 不符")
                else:
                    raise ValueError(f"SelectedOutput 维数非法: {so.ndim}")
                status['ph_data'] = so[:, headings.index('pH')]
            else:
                status['ph_data'] = np.zeros(0, dtype=np.float64)
        except Exception as e:
            _chem_logger.error("读取 SelectedOutput 失败（不是'没有 pH'，是读失败）: %r", e)
            status['ph_data'] = np.zeros(0, dtype=np.float64)

        return status

    except RuntimeError:
        raise
    except Exception as e:
        _chem_logger.error(f"获取化学状态失败: {e}")
        return {}

def create_fully_initialized_phreeqcrm(nx: int = DEFAULT_NX, 
                                    ny: int = DEFAULT_NY, 
                                    nz: int = DEFAULT_NZ,
                                    nthreads: int = DEFAULT_NTHREADS) -> Optional[PhreeqcRM]:
    """
    创建完全初始化的PHREEQCRM实例

    这是一个便利函数，执行完整的初始化流程

    Returns:
        PhreeqcRM实例；任何一步失败都硬失败上抛（决策 D4），不再返回 None。

    【决策 D4 更正】原来这里有三个 `return None` 分支。调用方
    （coupled_chemistry_physics_gui.initialize_chemistry_system）拿到 None 后
    只是把 chem_initialized 置 False 并打一条 error，仿真照旧继续；
    之后 worker 发现 coupled_sim.rm is None，就去 :299 再造第二个 PhreeqcRM。
    一个"返回 None"就同时违反 D4（静默降级）和 D7（只留一条初始化路径），
    所以改成上抛：让失败在启动时就以异常形式暴露出来。
    """
    _chem_logger.info("开始PHREEQCRM完整初始化流程...")

    # 1. 创建实例
    rm = create_robust_phreeqcrm_instance(nx * ny * nz, nthreads)
    if rm is None:
        raise RuntimeError(
            "PHREEQCRM 实例创建失败（nx=%d ny=%d nz=%d nthreads=%d）。"
            "决策 D4：初始化失败必须显式硬失败，不允许退回"
            "\"返回 None 让上层继续跑无化学仿真\"。" % (nx, ny, nz, nthreads))

    # 2. 加载数据库
    if not load_phreeqc_database(rm):
        raise RuntimeError(
            "数据库加载失败，没有任何组分定义，后面的 FindComponents / "
            "RunCells 全部无意义。决策 D2：唯一真源是仓库根 phreeqc.dat "
            "（解析结果=%r），不允许再退回到 InitialPhreeqc 自行定义组件。"
            % (find_phreeqc_database(),))

    # 3. 设置化学系统
    if not setup_default_chemical_system(rm):
        raise RuntimeError("化学系统（SOLUTION / SELECTED_OUTPUT 定义）设置失败")

    # 4. 初始化网格分布
    if not initialize_grid_distribution(rm, nx, ny, nz):
        raise RuntimeError("网格分布初始化失败")

    # 5. 验证状态：读实际值，不读猜测值
    status = get_chemical_status(rm)
    if not status:
        raise RuntimeError("get_chemical_status 返回空字典，说明状态读取本身就失败了")
    n_comps = int(status['component_count'])
    ph = status.get('ph_data')
    _chem_logger.info(
        "最终状态 - 组分数: %d 组分: %s 时间: %r 时间步: %r "
        "SelectedOutput 列数: %d pH 序列长度: %d",
        n_comps, status['components'], status['time'], status['time_step'],
        len(status.get('selected_output_headings', [])),
        0 if ph is None else int(np.asarray(ph).size))

    _chem_logger.info("PHREEQCRM完整初始化成功!")
    return rm

# 便利函数别名
initialize_phreeqcrm = create_fully_initialized_phreeqcrm