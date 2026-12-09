# eai2026-so101-project

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。

**项目题目：** 面向长程与情景记忆操控任务的闭环视觉提示技能智能体（*Closed-Loop VLM Planning with Visual-Prompted Motor Skills and Episodic Working Memory on SO-101*）。高层由云端视觉语言模型（VLM）完成记忆初始化、结构化规划、区域裁剪定位与边沿事件校验，底层由轻量视觉提示神经技能策略（`PickSkill` / `PlaceSkill`）以 20 Hz（真机 30 Hz）输出兼容课程 `dummy_eval.py` 的目标关节位置信号，满足评测机 **RTX 4070 8 GB VRAM** 部署约束。

> **项目主页：[中文](https://eai2026-so101.github.io/eai2026-so101-project/zh/) · [English](https://eai2026-so101.github.io/eai2026-so101-project/)**（交互式架构图、结果图表与演示视频；源码位于 [`site/`](site/)）。
>
> 完整四阶段运行流程、视觉处理样本示例、全部 VLM 接口 I/O 规范与 10-Seed 对比实验总表见 **[`docs/ARCHITECTURE_AND_RESULTS.md`](docs/ARCHITECTURE_AND_RESULTS.md)**。架构图由 [`site/src/data/architecture.ts`](site/src/data/architecture.ts) 统一生成中英文两版（`cd site && npm run export:svg`），旧版 Draw.io 源文件保留在 [`docs/figures/architecture_overview.drawio`](docs/figures/architecture_overview.drawio)。

---

## 1. 最终系统架构与核心成果总览

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture_overview_zh_dark.svg">
  <img alt="系统总体架构图：阶段 1–4 数据流、云端 VLM 与本地算力分区，以及推进 / 重试 / 重规划闭环" src="docs/figures/architecture_overview_zh_light.svg">
</picture>

<sub>English version: [light](docs/figures/architecture_overview_en_light.svg) · [dark](docs/figures/architecture_overview_en_dark.svg)</sub>

### 核心实测成果
- **Track 1 基础任务（50 Held-Out Seeds，全部越过 50% 课程红线）**：
  - **ACT（Ours）**：仅用 RGB + Prompt + 本体关节角，**Lift `98.0%` (`49/50`)**、**Stack `82.0%` (`41/50`)**、**Sort `58.0%` (`29/50`)**；峰值显存 **`163–256 MB`**，单步推理延迟 **`0.51–0.82 ms`**；
  - **SmolVLA（450M 微调对照，15 Seeds）**：Lift `20.0%` (`3/15`)、Stack `0.0%` (`0/15`)、Sort `0.0%` (`0/15`)，峰值显存 `1,554 MB`，单步耗时 `~17 ms`。
- **统一视觉提示技能智能体（`EmbodiedSkillAgent`，`vp_moe_pick_v5b + vp_moe_place_v3` + 实时 `GLM-4.5V`）**：
  - **`LongSort L2-OOD`（4 块 8 步未见组合分拣，10 Seeds）**：**`8 / 10 (80.0%)`**（胜局均值 `640.9` 步，快于特权脚本专家 `656` 步；对比同容量端到端 `Flat LangACT` `0/10`、分层 VLM + 单体 `LangACT` `0/5`、分层 VLM + 纯语言 `MoE` `1/5`）；
  - **`LongSort L3-OOD`（4 块 8 步未见双区叠塔，10 Seeds）**：标准上限 **`4 / 10 (40.0%)`**，`2.0×` 合理预算 **`5 / 10 (50.0%)`**（对比所有无视觉提示基线 `0%`）；
  - **`SO101-MemBench`（5 维度多模态情景记忆，50 局 10-Seed 统一评测）**：标准上限 **`38 / 50 (76.0%)`**，`2.0×` 合理预算 **`43 / 50 (86.0%, 95% CI [73.8%, 93.0%])`**——其中 `M1_FlashCueSort` `70%`（规则记忆 `10/10`）、`M2_HiddenCupRetrieve` **`90%`**（遮挡多目标追踪实时准确 `10/10`）、`M3_OccludedReturn` **`100%`**（中位误差 `8.4 mm`）、`M4_CountAndStop` **`90%`**、`M5_SimonSaysSequence` **`80%`**（同任务 `M1+M5` 对比无记忆基线 `1/10 = 10.0%`）；
  - **跨全部 7 大长时程与记忆基准（`M1–M5` + `L2/L3-OOD`，`n=70`）单一统一权重合计**：标准上限 **`50 / 70 (71.4%)`**，`2.0×` 合理预算 **`56 / 70 (80.0%)`**。
- **真机 30 Hz 部署模型（官方 50/100/100 示教 + 5 类保标签数据增强）**：
  - `real_act_{lift,stack,sort}_aug_360x480_d384` 在官方 10% 留出集上 `h16 MAE` 为 **`1.58%–2.16%`**（全舵机行程）；光照/阴影/位姿扰动下相比无增强基线 MAE 分别降低 **`-9.3%`（Lift）**与 **`-27.9%`（Sort）**；`RealACTPolicyRunner` 实测 **`82–90 Hz`**（`11.1–12.2 ms/step`），远低于 30 Hz 预算。

---

## 2. 仿真底座与数据集产出

全部仿真轨迹由 [`scripts/collect_trajectories.py`](scripts/collect_trajectories.py) 驱动 **SAPIEN 3.0.3 物理仿真 + 5-DoF 顶视脚本专家** 自动采集并过滤仅保存成功回合：

1. **高保真仿真底座（[`src/eai_so101/envs/base.py`](src/eai_so101/envs/base.py)）**：
   - 物理步频 `240 Hz`、控制频率 `20 Hz`（每步 12 次子步仿真），PhysX 求解器迭代调至 **32 iters** 以消除闭合夹爪时的关节力矩泄漏。
   - 加载官方 SO-101 URDF 时在内存中自动拆分 `gripper_link` 上的 `Wrist_Cam_Mount` 碰撞体，避免夹取 3 cm 方块时固定颌碰撞穿模。
   - 顶视前置相机按课程 `track1_realworld_details.pdf` 标定内参 `FRONT_CAM_MTX` 与径向畸变参数 `FRONT_CAM_DIST` 实时重映射生成 `640×480` 前视图，配套双腕部近景相机。
2. **顶视 5-DoF Pinocchio IK 脚本专家（[`src/eai_so101/experts/`](src/eai_so101/experts/)）**：
   - 使用 Pinocchio 阻尼最小二乘（DLS）逆运动学求解顶视抓取姿态，补偿 3D 打印固定颌几何偏置（张开对准 `23 mm`、夹紧中心 `-15.0 mm` 偏置与放置 `15.0 mm` 补偿）。
3. **多进程采集与视觉提示技能数据扩展**：
   - 基础与长程任务：Track 1 (`lift / stack / sort` 各 120 条) + `LongSort` (`l1 / l2 / l3` 共 280 条)，总计 **640 条** JPEG 打包轨迹（15.4 GB）；
   - 视觉提示技能覆盖集：`skill_coverage`（360 条：边缘工作区、跨中线抓取、双臂接力）、`any_start_skills`（240 条：空中任意起点与失误恢复）、`multi_height_pick`（160 条：叠塔顶块、灰杯顶把手与变高度基座 $z \in [1.6, 7.6\text{ cm}]$）、`full_yaw_pick`（180 条：全平面 `±45°` 偏航抓取）。

---

## 3. 数据目录与 `.npz` 结构

每个任务目录包含一个汇总元信息 `manifest.json` 和若干 `episode_XXXX.npz`。下图为从真实训练文件 `longsort_l2_train/episode_0000.npz` 解码出的同步三视角相机画面与双臂 6-DoF 关节曲线：

![真实数据集多视角画面与关节轨迹解包](docs/figures/dataset_sample_preview.png)

### 单条 `episode_XXXX.npz` 字段说明（双臂 20 Hz 为例）

| 字段名 | Shape / Dtype | 含义 | 是否允许输入可部署策略 |
|---|---|---|---|
| `image_front_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 顶视前置相机帧 | 是（RGB 观测） |
| `image_left_wrist_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 左臂腕部近景帧（单臂任务为 `image_wrist_*`） | 是（RGB 观测） |
| `image_right_wrist_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 右臂腕部近景帧 | 是（RGB 观测） |
| `left_arm` / `right_arm` | `(T, 6) float32` | 6-DoF 当前关节位置（rad）：`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` | 是（本体观测） |
| `action` | `(T, 6)` 或 `(T, 12) float32` | 20 Hz 目标关节位置指令 | 是（监督标签） |
| `prompt` | scalar string | 回合级自然语言总指令 | 是（文本观测） |
| `subtask` / `phase` / `arm` | `(T,) string` | 逐帧原子子目标文本、动作阶段与执行臂标签 | 用于多任务技能训练 / 评测分析 |
| `cube_names` / `cube_positions` | `(N,)` / `(T, N, 3) float32` | 方块 3D 世界坐标真值 | **严禁输入策略**（仅用于离线计算校验真值） |

---

## 4. 四阶段系统模块说明

全部策略与智能体底层均通过 [`DeployableSO101Policy`](src/eai_so101/policies/eval_interface.py) 对齐课程 `dummy_eval.py`（`reset()` / `get_action()` / `get_actions()`）：

1. **阶段 1 — 记忆初始化（[`src/eai_so101/vlm/memory.py`](src/eai_so101/vlm/memory.py)）**：
   - `VisualKeyframeMemory` 对开局前视流执行高斯平滑 ROI 动静分段，缓存连续帧并提取关键帧；
   - VLM 提取 `t=0` 初始坐标、瞬态规则映射与顺序约束；
   - `track_objects_mot` 在连续帧流上以三帧差分、恒速预测、匈牙利 1-to-1 分配、互遮挡对称滑行与局部边界环质心精修追踪移位目标，写入共享 `WorkingMemory`。
2. **阶段 2 — VLM 规划与定位（[`planner.py`](src/eai_so101/vlm/planner.py) / [`skill_agent.py`](src/eai_so101/vlm/skill_agent.py)）**：
   - `VLMPlanner` 基于 `WorkingMemory` 与带区域色条前视图生成结构化 JSON 子目标序列；
   - 在原始 `640×480` 图像上裁剪目标区域并双三次放大 `1.8×` 叠加网格交 VLM 粗定位，再通过局部精修（彩色方块 `±72 px` HSV 质心 / 非彩色目标 `2.5×` 局部放大精定位）与 `free_place_mode="auto"` 空位选择得到高精度 2D `target_xy`；
   - 派发技能前按双臂可达范围与夹爪状态完成动作序列合理化（空夹爪补 `pick`、超可达自动插双臂接力）。
3. **阶段 3 — 视觉提示电机技能（[`motor_skills.py`](src/eai_so101/skills/motor_skills.py) / [`lang_act.py`](src/eai_so101/policies/lang_act.py) / [`visual_prompt.py`](src/eai_so101/policies/visual_prompt.py)）**：
   - 将 `target_xy` 渲染为高对比度品红准星叠加至前视图，与双腕视图、12-DoF 本体关节角及 `408-d` 混合语言槽特征（`384-d BGE + 24-d` 语义槽 FiLM）送入 Transformer ACT；
   - 独立专家 `PickSkill`（`vp_moe_pick_v5b`）与 `PlaceSkill`（`vp_moe_place_v3`）以 `replan_every=32` 闭环执行，配合 14 步余弦插值 `RetractSkill` 平滑回零。
4. **阶段 4 — 闭环监控与恢复（[`monitor.py`](src/eai_so101/vlm/monitor.py) / [`verifier.py`](src/eai_so101/vlm/verifier.py)）**：
   - `EventTriggeredMonitor` 监测夹爪开合边沿、关节静置与超时事件，触发 `VLMVerifier`（2 帧前视 + 活跃臂腕部特写 + 夹爪弧度摘要）；
   - 按优先级执行三分支决策：**推进**（更新 `WorkingMemory` 并直接进入下一步区域裁剪定位）、**重试**（强制重新定位就地重试）或**重规划**（先 `Retract` 回零，再调用 `VLMPlanner.replan()`）。

> 各阶段视觉处理样本（关键帧、三帧差分、多目标追踪、区域裁剪、`±72 px` HSV 精修、`2.5×` 局部放大与 2D 准星渲染）及全部 5 处 VLM 接口输入输出示例详见 [`docs/ARCHITECTURE_AND_RESULTS.md`](docs/ARCHITECTURE_AND_RESULTS.md)。

---

## 5. 仓库目录结构

| 路径 | 内容 |
|---|---|
| [`docs/ARCHITECTURE_AND_RESULTS.md`](docs/ARCHITECTURE_AND_RESULTS.md) | 最终系统架构、四阶段细节、VLM 接口规范、任务设置与 10-Seed 对比实验总表 |
| [`docs/figures/`](docs/figures/) | 架构图 PNG/Draw.io 源文件、三阶段视觉处理样本图、各任务初始状态图与数据集示例图 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | 完整实验记录：Track 1 ACT vs SmolVLA、LongSort 阶梯对照、`SO101-MemBench`、真机增强与复现指令 |
| [`CHECKLIST.md`](CHECKLIST.md) | 课程要求核对清单：时间节点、报告要求、任务定义、评分细则、真机参数 |
| [`PLAN.md`](PLAN.md) | 研究计划与里程碑状态 |
| [`src/eai_so101/envs/`](src/eai_so101/envs/) | Track 1 (`Lift/Stack/Sort`)、`LongSort` (`L1–L3` + `DropWrapper`) 与 `SO101-MemBench` (`M1–M5`) 仿真环境 |
| [`src/eai_so101/experts/`](src/eai_so101/experts/) | 5-DoF 顶视 Pinocchio IK 脚本专家与原子子目标数据采集专家 |
| [`src/eai_so101/skills/`](src/eai_so101/skills/) | 视觉提示电机技能原语封装（`PickSkill`、`PlaceSkill`、`RetractSkill`） |
| [`src/eai_so101/policies/`](src/eai_so101/policies/) | `ACTPolicy`、`LangACTPolicy`、`visual_prompt.py` 与兼容 `dummy_eval` 的真机/仿真统一部署接口 |
| [`src/eai_so101/vlm/`](src/eai_so101/vlm/) | `memory.py`（关键帧分段 + 遮挡多目标追踪）、`planner.py`、`skill_agent.py`、`verifier.py`、`monitor.py`、`client.py` |
| [`scripts/`](scripts/) | 轨迹采集、视觉提示技能训练、真机 30 Hz ACT 训练、`LongSort` & `MemBench` 闭环评测与作图脚本 |
| [`tests/`](tests/) | 核心模块、语义槽分离与遮挡多目标追踪（`tests/test_skills.py`，6 passed）单元测试 |
| [`midterm_report/`](midterm_report/) | 中期报告 `main.tex`（英文 NeurIPS 2026 模板）与配图 |
| [`site/`](site/) | 中英双语项目主页（Astro + React）：交互式架构图、结果图表与演示视频；全部数字集中在 `site/src/data/results.ts`，由组织仓库 [`eai2026-so101/eai2026-so101-project`](https://github.com/eai2026-so101/eai2026-so101-project) 构建并部署到 GitHub Pages（见 [`site/README.md`](site/README.md)） |
| [`course_materials/`](course_materials/) | 课程原件：项目公告、Track 1 真机细节、参考脚本和 SO-101 模型 |

---

## 6. 快速复现与验收命令

```bash
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export HF_HOME=".cache/hf"

# 1. 运行单元测试与全环境/接口验证
PYTHONPATH=src .venv/bin/pytest -q tests/test_core.py tests/test_skills.py
.venv/bin/python scripts/verify_all.py

# 2. 50-seed Track 1 脚本专家与 ACT 策略评测
.venv/bin/python scripts/eval_scripted_expert.py --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task lift --checkpoint outputs/runs/act_lift/best.pt --replan-every 16 --num-episodes 50

# 3. 训练视觉提示统一 Pick/Place 技能（带目录类别均衡采样与 ±5px 准星抖动）
.venv/bin/python scripts/train_lang_act.py --role pick --img-h 360 --img-w 480 --d-model 384 --num-decoder-layers 6 --chunk-size 32 --visual-prompt --vp-jitter-px 5.0 --dir-boosts multi_height_pick=3.0 full_yaw_pick=1.5

# 4. LongSort & SO101-MemBench 10-Seed 闭环评测（需配置环境变量 PARATERA_API_KEY 或密钥文件）
.venv/bin/python scripts/eval_membench.py --suites M1_FlashCueSort M2_HiddenCupRetrieve M3_OccludedReturn M4_CountAndStop M5_SimonSaysSequence --num-episodes 10 --pick-checkpoint outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt --place-checkpoint outputs/runs/vp_moe_place_v3_360x480_d384/best.pt

# 5. 真机 30 Hz ACT 训练（5 类保标签增强）
.venv/bin/python scripts/train_real_act.py --task sort --augment
```

> **语言约定**：仓库技术文档与实验记录使用中文，课程报告使用英文。`course_materials/` 中已屏蔽组队链接与助教联系方式，详见 [`course_materials/README.md`](course_materials/README.md)。
