"""页面级的构建器：每个页签/面板一个模块，只造控件、不拥有状态。

拆分纪律见 `docs/REVIEW_FIX_DESIGN_2026-12-03.md` §8.5。这里的 `build_xxx(window)`
一律把控件挂在传进来的主窗口身上（`window.start_btn`、`window.heater_power_spin`…），
槽、重置恢复和按钮态派生都留在 `CoupledSimulationMainWindow`，避免出现第二份状态。
"""
