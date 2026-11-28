# eai2026-so101-project

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。

**暂定题目：** 用可验证子目标做闭环 VLM 规划，完成长程操作任务。高层由云端大模型（VLM）规划并检查子目标，底层由语言条件的 VLA 在双臂 SO-101 上执行。

**自选任务 LongSort：** 在基础任务 Sort 和 Stack 上扩展，物体更多，由指令指定“颜色 → 区域”的对应关系和叠放顺序。

## 目录

| 路径 | 内容 |
|---|---|
| [`CHECKLIST.md`](CHECKLIST.md) | 课程要求核对清单：时间节点、各报告要求、任务定义、评分细则、真机参数 |
| [`PLAN.md`](PLAN.md) | 暂定计划：评分结构、任务设计、方法、对照实验、时间线、待问助教的问题 |
| [`src/eai_so101/`](src/eai_so101/) | Lift / Stack / Sort 的 SAPIEN Gym 仿真环境、5-DoF Pinocchio 顶视 IK 与脚本专家 |
| [`scripts/`](scripts/) | 对比图渲染、多随机种子脚本专家评测、带子任务标签的 RGB 轨迹采集脚本 |
| [`midterm_report/`](midterm_report/) | 中期报告草稿与配图（英文，NeurIPS 2026 模板，12/2 截止） |
| [`course_materials/`](course_materials/) | 课程原件：项目公告、Track 1 真机细节、中期要求截图、参考脚本和 SO-101 模型 |

已完成：Lift / Stack / Sort 仿真环境、5-DoF 脚本专家（50-seed 成功率 96% / 96% / 94%）与子任务标签轨迹采集管线。
进行中 / 尚未开始：策略训练（ACT / SmolVLA）、LongSort L1–L3 扩展、VLM 闭环 planner。

## 快速运行（Linux / SAPIEN 环境）

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .

# 渲染真实 vs 仿真对比图
.venv/bin/python scripts/render_scene_comparison.py

# 跑 50-seed 脚本专家评测（Lift / Stack / Sort）
.venv/bin/python scripts/eval_scripted_expert.py --num-episodes 50

# 采集带 RGB 与子任务标签的仿真轨迹
.venv/bin/python scripts/collect_trajectories.py --target-successes 50
```

## 编译报告

1. 把官方的 `neurips_2026.sty` 放到 `midterm_report/main.tex` 旁边，或者把 `midterm_report/`（含 `figures/`）上传到 Overleaf。
2. 用 `pdflatex` 编译。

红色的 `[TODO: ...]` 是结果占位，提交前必须换成实际跑出来的数据。

## 语言约定

文档用中文，只有要提交的报告（`midterm_report/` 以及之后的期末报告）用英文。

`course_materials/` 里的项目公告屏蔽了组队报名表链接和助教联系方式，其余与原件一致，详见 [`course_materials/README.md`](course_materials/README.md)。
