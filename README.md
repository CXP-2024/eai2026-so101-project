# eai2026-so101-project

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。

**项目题目：** 用可验证子目标做闭环 VLM 规划，完成长程操作任务（*Closed-Loop VLM Planning with Verifiable Subgoals for Long-Horizon Manipulation on SO-101*）。高层由云端视觉语言模型（VLM）分解指令并按事件触发检验子目标，底层输出兼容课程 `dummy_eval.py` 的 20 Hz 目标关节位置控制信号。

## 最新成果摘要（详细数据见 [`EXPERIMENTS.md`](EXPERIMENTS.md)）

- **Track 1 基础仿真与数据（满分达标）**：完成畸变标定前置相机与 32-iter PhysX SO-101 仿真环境；脚本专家在 50-seed 上达到 **Lift 96.0% / Stack 96.0% / Sort 94.0%**，并采集 6 组共计 **640 条** JPEG 打包带子目标标注轨迹（15.4 GB）。
- **可部署 RGB + Prompt + 本体感知策略（50 Held-Out Seeds 全线过线）**：
  - **ACT**（163–256 MB 显存，0.51–0.82 ms/step）：**Lift 98.0% (49/50)**、**Stack 82.0% (41/50)**、**Sort 58.0% (29/50)**；
  - **SmolVLA**（450M 参数，1.55 GB 显存，~17 ms/step，1.5k 步微调对照）：Lift 20.0%（15 seeds），验证了轻量化 ACT 在 RTX 4070 8 GB 下的显著精度与速度优势。
- **VLM 闭环规划/验证与 LongSort L1–L3**：
  - `ParateraVLMClient` 优先探测 `DeepSeek-V4-Flash`（HTTP 429 自动容错回退 `GLM-4.5V`，4.37 s/call）；离线 **100.0% 规划匹配率** 与 **0.960 验证 F1**（视觉区位角标叠加带来 **+31.0 pt** 增益）。
  - 在 LongSort 上，`Ours_closed_loop`（解耦原子原语）在 L1 / L2-Seen / L2-OOD 达 **100% (5/5)**，并在中途掉块微扰（`LongSortDropWrapper`）下实现 **60% (3/5)** 端到端恢复（B1 Flat VLA / B2 Oracle / B3 Open-Loop 均为 0%）；事件触发器相比固定轮询节省 **73.5% API 调用**。

## 目录

| 路径 | 内容 |
|---|---|
| [`CHECKLIST.md`](CHECKLIST.md) | 课程要求核对清单：时间节点、报告要求、任务定义、评分细则、真机参数 |
| [`PLAN.md`](PLAN.md) | 研究计划与最新迭代里程碑状态 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | 完整实验记录：Track 1 ACT vs SmolVLA、VLM 原型/消融、LongSort 闭环与复现指令 |
| [`src/eai_so101/envs/`](src/eai_so101/envs/) | Lift / Stack / Sort 及 LongSort L1–L3 / DropWrapper SAPIEN 仿真环境 |
| [`src/eai_so101/experts/`](src/eai_so101/experts/) | 5-DoF 顶视 Pinocchio IK 脚本专家与 LongSort 反应式原子子目标专家 |
| [`src/eai_so101/policies/`](src/eai_so101/policies/) | ACT、混合语义-槽位 LangACT、闭环分层策略及兼容 `dummy_eval` 的统一接口 |
| [`src/eai_so101/vlm/`](src/eai_so101/vlm/) | Paratera VLM 客户端、规划器、子目标验证器、事件触发监控器 |
| [`scripts/`](scripts/) | 轨迹采集、ACT/LangACT/SmolVLA 训练评测、VLM 基准、LongSort 实验及论文作图脚本 |
| [`tests/`](tests/) | 核心模块与文本编码/回退恢复单元测试 |
| [`midterm_report/`](midterm_report/) | 中期报告 `main.tex`（英文 NeurIPS 2026 模板，<= 2 页）与实测配图 |
| [`course_materials/`](course_materials/) | 课程原件：项目公告、Track 1 真机细节、参考脚本和 SO-101 模型 |

## 快速运行（Linux / SAPIEN 环境）

```bash
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export HF_HOME=".cache/hf"

# 1. 运行单元测试与全环境/接口验证
.venv/bin/pytest -q tests/test_core.py
.venv/bin/python scripts/verify_all.py

# 2. 50-seed 脚本专家与 ACT 策略评测
.venv/bin/python scripts/eval_scripted_expert.py --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task lift --checkpoint outputs/runs/act_lift/best.pt --replan-every 16 --num-episodes 50

# 3. 采集带 RGB 与子目标标签的仿真轨迹
.venv/bin/python scripts/collect_trajectories.py --tasks lift stack sort --target-successes 120 --rt-spp 2 --jpeg-quality 92 --num-workers 4

# 4. LongSort 闭环评测与实验绘图（需在环境变量或 ~/.para_api_key 配置 API key）
.venv/bin/python scripts/eval_longsort_benchmark.py --executor-mode primitive --num-episodes 5 --ablation-episodes 3 --vlm-model DeepSeek-V4-Flash --replan-every 24
.venv/bin/python scripts/make_report_figures.py
```

## 编译报告

1. 把官方的 `neurips_2026.sty` 放到 `midterm_report/main.tex` 旁边，或者把 `midterm_report/`（含 `figures/`）上传到 Overleaf。
2. 用 `pdflatex` 编译（正文控制在 **2 页** 以内，除作者姓名 `\todo{Name A..D}` 外所有实验占位均已替换为实测数据）。

## 语言约定

文档与实验总结使用中文，提交的课程报告（`midterm_report/` 以及后续期末报告）使用英文。

`course_materials/` 里的项目公告屏蔽了组队报名表链接和助教联系方式，其余与原件一致，详见 [`course_materials/README.md`](course_materials/README.md)。
