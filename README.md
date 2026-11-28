# eai2026-so101-project

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。

**暂定题目：** 用可验证子目标做闭环 VLM 规划，完成长程操作任务。高层由云端大模型（VLM）规划并检查子目标，底层由语言条件的 VLA 在双臂 SO-101 上执行。

**自选任务 LongSort：** 在基础任务 Sort 和 Stack 上扩展，物体更多，由指令指定“颜色 → 区域”的对应关系和叠放顺序。

## 目录

| 路径 | 内容 |
|---|---|
| [`CHECKLIST.md`](CHECKLIST.md) | 课程要求核对清单：时间节点、各报告要求、任务定义、评分细则、真机参数 |
| [`PLAN.md`](PLAN.md) | 暂定计划：评分结构、任务设计、方法、对照实验、时间线、待问助教的问题 |
| [`midterm_report/main.tex`](midterm_report/main.tex) | 中期报告草稿（英文，NeurIPS 2026 模板，12/2 截止） |
| [`course_materials/`](course_materials/) | 课程原件：项目公告、Track 1 真机细节、中期要求截图、参考脚本和 SO-101 模型 |

计划中、尚未开始：Lift / Stack / Sort 仿真环境、脚本专家、策略训练、VLM planner。

## 编译报告

1. 把官方的 `neurips_2026.sty` 放到 `midterm_report/main.tex` 旁边，或者两个文件一起上传到 Overleaf。
2. 用 `pdflatex` 编译。

红色的 `[TODO: ...]` 是结果占位，提交前必须换成实际跑出来的数据。

## 语言约定

文档用中文，只有要提交的报告（`midterm_report/` 以及之后的期末报告）用英文。

`course_materials/` 里的项目公告屏蔽了组队报名表链接和助教联系方式，其余与原件一致，详见 [`course_materials/README.md`](course_materials/README.md)。
