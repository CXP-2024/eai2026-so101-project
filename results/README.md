# Raw Evaluation Results Archive (`results/`)

This directory archives all raw per-episode JSON outputs, evaluation logs, and diagnostic visual summaries from the project benchmarks (large model checkpoints and raw trajectory datasets remain excluded via `.gitignore`).

## Directory Guide

- `eval/eval_v5b_final/` — Final unified `EmbodiedSkillAgent` (`vp_moe_pick_v5b + vp_moe_place_v3`) 10-seed evaluation logs & per-episode JSONs (`L2-OOD`, `L3-OOD`, `M1–M5`).
- `eval/eval_mot_m2/` — General occlusion multi-object tracking (`M2_HiddenCupRetrieve`) 10-seed raw results (`9/10` E2E, `10/10` MOT tracking).
- `eval/eval_m6_dynamic_swap/` — `M6_DynamicSwapPair` 10-seed raw results (`m6_10seed_results.json`: `7/10` E2E, `9/10` active-masked MOT, `10/10` external motion detection vs `0/10` static/VLM baselines).
- `eval/baselines_course/` — Course baseline & memoryless baseline raw evaluation outputs.
- `eval/eval_10seed/`, `eval/eval_10seed_v2/`, `eval/eval_10seed_v3/`, `eval/eval_pick_v5/`, `eval/eval_v5_horizon2x/` — Intermediate & horizon-budget ablation raw logs and JSONs.
- `eval_real2sim/`, `eval_real2sim_v2_replay/`, `eval_real2sim_v2_policy/` — Calibrated Real-to-Sim SAPIEN digital twin SysID reports, replay summaries, and closed-loop policy storyboards.
- `eval_real2sim_v3_final/` — Final v3 calibration full-dataset replay (`Lift 45/50`, `Stack 47/98`, `Sort 49/98`), real-data startup stiction audit (`0/15 STUCK`), and Frozen DINOv2-ACT (`v3_final`) Real2Sim closed-loop results (`Lift 9/10`).

- `eval/seed_gaps_group1_e287430/` — Version-consistent 10-seed (seeds 0–9 at commit `e287430`) raw JSONs and logs for all 10 slide-reported baselines and ablations (`B2a/B2b L2/L3-OOD`, `nomem M1/M5`, `Drop-Recovery L1` with `v5b+v3`, and midterm `Ours_closed_loop` / `ab_no_wrist` / `ab_periodic_25`).
