# eai2026-so101-project

Course final project for Embodied AI 2026, Track 1 (LeRobot SO-101).

**Topic (tentative):** closed-loop VLM planning with verifiable subgoals for
long-horizon manipulation. A hosted VLM plans and checks subgoals; a
language-conditioned VLA executes them on a dual-arm SO-101 setup. The
self-defined task family, *LongSort*, extends the benchmark Sort and Stack
tasks to more objects, instructed colour-to-zone mappings and ordered stacking.

## Contents

| Path | What |
|---|---|
| [`PLAN.md`](PLAN.md) | Tentative plan (Chinese): scoring, task design, method, baselines, timeline, open questions |
| [`midterm_report/main.tex`](midterm_report/main.tex) | Mid-term report draft (NeurIPS 2026 template, due 2026-12-02) |

Planned (not yet started): simulation environments for Lift / Stack / Sort,
scripted expert, policy training, VLM planner.

## Building the report

Put the official `neurips_2026.sty` next to `midterm_report/main.tex` (or
upload both to Overleaf) and compile with `pdflatex`. Red `[TODO: ...]` marks
are placeholders for results that are not in yet.

Course handouts and reference scripts are not included in this repository.
