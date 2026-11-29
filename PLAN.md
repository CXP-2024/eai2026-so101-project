# 计划与迭代进度（Embodied AI 2026 — Track 1: LeRobot SO-101）

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。课程原始要求见 [`CHECKLIST.md`](CHECKLIST.md) 和 [`course_materials/`](course_materials/)，详细实测数据与消融分析见 [`EXPERIMENTS.md`](EXPERIMENTS.md)。

## 1. 选题

- **基础部分**：Lift / Stack / Sort 的 Gym 风格仿真环境、脚本专家采集轨迹、仿真中可部署策略（RGB + prompt + 本体感知 → 目标关节位置）、真机评测。
- **自选部分**：**LongSort**（L1–L3 分级），一组按自然语言指令执行的长程双臂多物体重排与叠放任务。高层由云端 VLM 规划并验证可判定子目标，底层执行标准化原子技能。

## 2. 评分结构与已完成现状

| 部分 | 分值 | 当前状态（`Sandrone2` 实测） |
|---|---|---|
| 三个仿真环境 | 3 | **已完成**：Lift / Stack / Sort SAPIEN 3.0 环境对齐畸变内参及真机布局 |
| 三个任务的轨迹采集（> 50%） | 3 | **已超额达标**：Lift 96.0% (120 eps)、Stack 96.0% (120 eps)、Sort 94.0% (120 eps) |
| 仿真策略（RGB+prompt+本体感知, > 50% 满分） | 3 | **已全项跨线达标（50 held-out seeds）**：ACT Lift **98.0%**、Stack **82.0%**、Sort **58.0%**（均优于 SmolVLA 1.5k 微调） |
| 真机评测 | 3 | 待第 14 周统一真机上机测试（`DeployableSO101Policy` 已兼容 `dummy_eval.py`） |
| 文献综述 | 2 | **已完成**：中期报告涵盖 hierarchical VLM / VLA / benchmarks 相关工作 |
| 自选任务与方法 | 6 + 2 bonus | **已完成原型与闭环验证**：LongSort L1–L3（expert 99.3%）+ 320 条演示 + VLM 闭环（L1/L2-OOD 100%, Drop-Recovery 60%） |

## 3. 自选任务：LongSort

| 级别 | 内容 | 原子步数 | 复杂度维度 | 专家基准 (30 seeds) | 闭环 VLM (`n=5`) |
|---|---|---:|---|---:|---:|
| L1 | 双向映射 Sort（含交换区域指令） | 4 | 双臂、指令跟随 | 29/30 (96.7%) | **5/5 (100.0%)** |
| L2 | 4 块双臂按未见“颜色→区域”分拣 | 8 | 长程、双臂、组合 OOD | Train/OOD 100% / 100% | **5/5 (100.0%)** |
| L3 | 4 块分拣后按指令顺序叠塔 | 8 | 长程、组合 OOD、叠放精度 | Train/OOD 100% / 100% | Seen 60% / OOD 20% |
| Drop | 中途强制松爪掉落扰动恢复 | 4+恢复 | 在线错误检测与重规划 | — | **3/5 (60.0%)**（B1–B3 均 0%） |

## 4. 方法要点与工程进展

- [x] **高层 VLM Planner & Verifier（`src/eai_so101/vlm/`）**：配置 `DeepSeek-V4-Flash` 优先探测 + HTTP 429 自动回退 **`GLM-4.5V`**（4.37 s/call，完全不占用 RTX 4070 8 GB 显存）。离线 100% 规划准确、0.960 F1；机械臂坐标系角标叠加带来 **+31.0 pt** 验证 F1 提升。
- [x] **事件触发滑窗监控器（`EventTriggeredMonitor`）**：仅在夹爪闭合后抬升、张爪回撤、动作停顿或超时触发验证，相比 25 步固定轮询把 API 调用由 31.0 次/回合压缩到 **8.2 次**。
- [x] **底层执行器与接口（`src/eai_so101/policies/`）**：
  - 单任务空间 Token ACT 全部 50-seed 突破 58–98%，峰值仅 **163–256 MB** 显存；
  - 完成 `SmolVLA`（`.venv_smolvla`）训练/评测对比及 `LangACT-Atomic` v1（BGE 0.969 坍缩）→ v2（混合 408-d 槽位编码修复左右臂路由）迭代分析；
  - 完成对齐 `dummy_eval.py` 的 `DeployableSO101Policy`（含双臂 `state['arm']` 6 维兼容兜底）。

## 5. 中期报告与下一步计划

- [x] `midterm_report/figures/scene_comparison.png`（实景 vs 畸变仿真对照图）
- [x] `midterm_report/figures/training_and_benchmark.png`、`vlm_and_longsort.png`、`closed_loop_recovery_storyboard.png`
- [x] 脚本专家 50-seed 与 LongSort 30-seed 评测 JSON
- [x] 离线 VLM 原型与在线 B1–B3 vs Ours 闭环及消融实验
- [x] 替换 `midterm_report/main.tex` 中全部实验数据 `\todo{}`（保留作者姓名占位）
- [ ] **下一阶段（12/03 – 01/06）**：
  - 扩展纯神经网络 `LangACT-Atomic` / `SmolVLA` 在 280 条 LongSort 语料上的多epoch训练并替换原始运动原语做全神经端到端 50-seed 评估；
  - 针对 L3 叠塔早退与 `arm_settled` 误触发问题优化监控器门限；
  - 用官方 250 条真机 LeRobot 数据训练与微调 `get_action` 接口并完成真机现场测试及期末提交打包。
