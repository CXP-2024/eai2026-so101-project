# 实验记录与基准评测报告（EXPERIMENTS）

> 本文档汇总 Embodied AI 2026（Track 1: LeRobot SO-101）在 `Sandrone2`（NVIDIA H20 97.8 GB）上的全部真实运行结果、对照消融与可部署性分析。所有指标均来自实际落盘 JSON 日志与仿真评估输出，可按第 7 节命令独立复现。

---

## 1. 实验环境与云端 VLM 可用性验证

- **训练与仿真算力主机**：`Sandrone2`（NVIDIA H20，显存 97.8 GiB，180 CPU 核心，SAPIEN 3.0.3 + PhysX 32 solver iters）。
- **课程目标评测机约束**：Thunderobot Mix（i9-13900H / 32 GB RAM / **RTX 4070 8 GB VRAM**）。为严守 8 GB 显存红线，高层规划与子目标验证采用云端 VLM API（`https://llmapi.paratera.com/v1`），底层仅在本地 GPU 运行轻量策略。
- **VLM 端点实测探测（`DeepSeek-V4-Flash` 容错链路）**：
  - 按需求优先探测 `DeepSeek-V4-Flash`，在离线原型测试（`outputs/eval/vlm_prototype_results.json`）及在线 LongSort 闭环基准（`outputs/eval/longsort_benchmark_results.json`）中，Paratera `/v1/chat/completions` 均返回 **`HTTP 429`**：`"No deployments available for selected model"`。
  - [`ParateraVLMClient`](src/eai_so101/vlm/client.py) 每次均如实记录探测日志，并按配置自动回退至在线可用的 **`GLM-4.5V`**（主模型），同时横向对比了 `Qwen3.5-Plus` 与 `GLM-4V-Flash`。

---

## 2. 仿真环境、脚本专家与 Trajectory 数据集

使用 Top-down 5-DoF Pinocchio 阻尼最小二乘 IK + 固定颌 `-15.0 mm` 偏置补偿 + JPEG 打包（`--jpeg-quality 92`、`--rt-spp 2`）采集 6 组非特权观测数据集（仅包含同步 RGB、本体关节位置、自然语言指令、目标关节位置及子目标文本标签；`cube_positions` 仅用于离线评估真值，严禁输入可部署策略）：

| 数据集目录 | 环境/分割 | 成功/尝试（成功率） | 平均步数 / 收敛耗时 | 磁盘占用（JPEG-packed） |
|---|---|---:|---:|---:|
| `data/sim_trajectories/lift` | Track 1 Lift | 120 / 124 (96.8%) | ~71.0 / 174.9 s | 480 MB |
| `data/sim_trajectories/stack` | Track 1 Stack | 120 / 130 (92.3%) | ~132.0 / 350.7 s | 921 MB |
| `data/sim_trajectories/sort` | Track 1 Sort | 120 / 125 (96.0%) | ~307.0 / 1230.2 s | 2.7 GB |
| `data/sim_trajectories/longsort_l1_train` | LongSort L1 (`train`) | 80 / 84 (95.2%) | ~312.2 / 759.1 s | 1.8 GB |
| `data/sim_trajectories/longsort_l2_train` | LongSort L2 (`train`) | 100 / 100 (100.0%) | ~635.7 / 1833.5 s | 4.8 GB |
| `data/sim_trajectories/longsort_l3_train` | LongSort L3 (`train`) | 100 / 100 (100.0%) | ~636.0 / 1823.4 s | 4.7 GB |
| **合计** | **6 组任务** | **640 条成功轨迹** | — | **15.4 GB** |

**脚本专家独立评测（held-out seeds）**：
- Track 1（`seed 0..49`, 50 eps）：Lift **48/50 (96.0%)**、Stack **48/50 (96.0%)**、Sort **47/50 (94.0%)**。
- LongSort（`seed 0..29`, 30 eps，共 **149/150 = 99.3%**，0 IK 失败）：`L1-train` **29/30 (96.7%)**、`L2-train` **30/30 (100.0%)**、`L2-OOD` **30/30 (100.0%)**、`L3-train` **30/30 (100.0%)**、`L3-OOD` **30/30 (100.0%)**。

---

## 3. Track 1 基础任务：可部署视觉运动策略（ACT vs. SmolVLA）

所有策略仅接收 **RGB 图像 + 文本指令 + 自身关节角（无任何特权真值状态）**，通过对齐 `dummy_eval.py` 的 [`DeployableSO101Policy`](src/eai_so101/policies/eval_interface.py) 输出 20 Hz 目标关节位置。

### 3.1 主结果：ACT（50 Held-Out Seeds）与 SmolVLA（15 Seeds）对照

| 任务 | 策略 | 控制自由度 | 评测规模 | 成功率 | 平均成功步数 | 推理延迟 | 峰值显存 | 8 GB 部署性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Lift** | **ACT (Ours, `r=16`)** | 6-DoF | 50 seeds | **49/50 (98.0%)** | 72.2 | **0.820 ms/step** | **163.3 MB** | 极佳 |
| Lift | SmolVLA (1.5k fine-tune) | 12-DoF | 15 seeds | 3/15 (20.0%) | — | 16.802 ms/step | 1554.1 MB | 可行但慢 20× |
| **Stack** | **ACT (Ours, `r=16`)** | 6-DoF | 50 seeds | **41/50 (82.0%)** | 158.2 | **0.729 ms/step** | **163.3 MB** | 极佳 |
| Stack | SmolVLA (1.5k fine-tune) | 12-DoF | 15 seeds | 0/15 (0.0%) | — | 17.275 ms/step | 1554.1 MB | — |
| **Sort** | **ACT v2 (`r=32`, 360×480)** | 12-DoF | 50 seeds | **29/50 (58.0%)** | 311.8 | **0.511 ms/step** | **256.3 MB** | 极佳 |
| Sort | SmolVLA (1.5k fine-tune) | 12-DoF | 15 seeds | 0/15 (0.0%) | — | 17.574 ms/step | 1554.1 MB | — |

> **核心结论**：三项基础任务上单任务 ACT **全部越过 50% 课程满分门槛**（98% / 82% / 58%）；对比 450M 参数（99.9M 可微调）的 `SmolVLA`，轻量空间 Token ACT 仅占 **163–256 MB** 显存（RTX 4070 8 GB 余量 > 96%）且推理延迟快 **15–33×**。

### 3.2 ACT 推理步长（Chunk Commitment）与 Sort 迭代调优消融（15 Seeds）

| 任务 / 模型版本 | 推理配置 | 分辨率 & 架构 | 15-seed 成功率 | 平均步延迟 | 关键洞察 |
|---|---|---|---:|---:|---|
| ACT Lift | `replan_every=8` | 240×320, `d256` | 13/15 (86.7%) | 1.680 ms | 抓放过渡点高频重规划引入抖动 |
| ACT Lift | `temporal_ensemble (m=0.03)` | 240×320, `d256` | 14/15 (93.3%) | 13.673 ms | 逐帧推理耗时增至 12× |
| **ACT Lift** | **`replan_every=16`** | 240×320, `d256` | **15/15 (100.0%)** | **1.152 ms** | 与课程 `horizon=16` 一致，稳快兼备 |
| ACT Stack | `replan_every=8` | 240×320, `d256` | 12/15 (80.0%) | 1.448 ms | — |
| ACT Stack | `temporal_ensemble (m=0.03)` | 240×320, `d256` | 9/15 (60.0%) | 13.697 ms | 多模态平均模糊了叠放释放点 |
| **ACT Stack** | **`replan_every=16`** | 240×320, `d256` | **13/15 (86.7%)** | **0.830 ms** | 释放干脆，50-seed 达 82.0% |
| Sort v1 (`kl=5.0, bf16 KL`) | `replan_every=16` | 240×320, `d256`, 12k | 5/15 (33.3%) | 0.786 ms | `bf16` 下 KL 负值坍缩（`-0.0051`），绿块侧欠拟合 |
| Sort v2 (`kl=1.0, fp32 KL`) | `replan_every=8` | 360×480, `d384`, 15k | 2/15 (13.3%) | 1.823 ms | 短 chunk 打断双臂阶段切换 |
| Sort v2 (`kl=1.0, fp32 KL`) | `replan_every=16` | 360×480, `d384`, 15k | 6/15 (40.0%) | 0.986 ms | 失败中红块 6/9 已归位 |
| Sort v2 (`kl=1.0, fp32 KL`) | `replan_every=24` | 360×480, `d384`, 15k | 7/15 (46.7%) | 0.739 ms | — |
| **Sort v2 (`kl=1.0, fp32 KL`)** | **`replan_every=32`** | 360×480, `d384`, 15k | **8/15 (53.3%)** | **0.569 ms** | 完整 32 步承诺减少累积漂移，50-seed 达 **58.0%** |

> **Sort 失败分析**：在 50-seed `ACT:sort` 的 21 个失败回合中，有 **10 个回合右臂红块已入区**（红块端总成功率为 39/50 = 78%），失败集中发生在第 150 步之后无语言提示的跨臂交接与超时截断（`T_max=380`），直接佐证了 **引入高层 VLM 任务分解的必要性**。

---

## 4. 离线 VLM 规划器与子目标验证器基准（Paratera API）

在 20 条跨 Lift / Stack / Sort / LongSort L1–L3 的规划样例与 48 帧带物理真值（`check_atomic_subgoal`）的平衡验证集上进行评估（[`eval_vlm_prototype.py`](scripts/eval_vlm_prototype.py)）：

### 4.1 跨模型对比

| VLM 模型 | 规划精确率 (20 cases) | 验证 Precision | 验证 Recall | 验证 F1 | 平均延迟 / call |
|---|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Flash` | — | — | — | — | HTTP 429 (`No deployments`) |
| **`GLM-4.5V` (主用回退)** | **20/20 (100.0%)** | **0.9231** | **1.0000** | **0.9600** | 4.372 s |
| `Qwen3.5-Plus` | 20/20 (100.0%) | 0.8750 | 0.8750 | 0.8750 | 3.882 s |
| `GLM-4V-Flash` | 17/20 (85.0%) | 0.8571 | 1.0000 | 0.9231 | 3.674 s |

### 4.2 视觉提示与相机视角消融（`GLM-4.5V`）

| 消融设置 | 规划准确率 | 验证准确率 | Precision | Recall | F1 | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| **`full_ann_k2_wrist` (默认)** | 100.0% | 95.83% | 0.9231 | 1.0000 | **0.9600** | — |
| `single_frame_k1` ($k=1$) | 100.0% | 95.83% | 0.9583 | 0.9583 | 0.9583 | -0.17 pt |
| `front_only_no_wrist` (去掉腕部相机) | 100.0% | 91.67% | 0.9167 | 0.9167 | 0.9167 | -4.33 pt |
| **`no_zone_ann` (去掉机臂标定区标签)** | 100.0% | 70.83% | 0.8125 | 0.5417 | **0.6500** | **-31.00 pt** |

> **关键发现**：前置顶视相机上机械臂位于图像上方，图像左半边实际对应机械臂的**右区（right arm）**，无标定角标叠加时 VLM 极易产生左右混淆（Recall 暴跌至 0.542，F1 跌 31 个百分点）。

---

## 5. 语言条件多任务 VLA 诊断（`LangACT-Atomic` v1 → v2）

我们在纯视觉运动多任务执行器 [`LangACTPolicy`](src/eai_so101/policies/lang_act.py) 上进行了两轮关键诊断实验：

1. **`LangACT-Atomic` v1（纯 `BAAI/bge-small-en-v1.5` 384-d 文本嵌入，640 条轨迹，12,000 步）**：
   - 虽然训练集离线动作块拟合极佳（`lift` 离线 L1 = **0.0061 rad**，`longsort_l1` = **0.0142 rad**，见过的训练 `seed=1000` 可抓起红块至 $z=0.119\text{ m}$），但在未见过种子下 B2 Oracle 得 **0/5**。
   - **根因定位**：冻结的通用语义编码器 `bge-small-en-v1.5` 对操作控制词极不敏感：`"left arm: pick the red cube"` 与 `"right arm: pick the red cube"` 余弦相似度高达 **0.969**，`"(front)"` 与 `"(back)"` 高达 **0.989**，导致推理时右臂指令误触发左臂；同时 6 目录混合采样中 `lift` 仅占 `3.40%`（仅训练约 4.7 epochs）。
2. **`LangACT-Atomic` v2（混合语义-槽位 `408-d` 编码器，280 条双臂 LongSort，6,000 步）**：
   - 引入 [`_parse_prompt_slot_features`](src/eai_so101/policies/lang_act.py) 将 `left/right` 相似度降至 < 0.75，闭环追踪确认左右臂路由 **100% 修复**（`left arm` 驱动左臂，`right arm` 驱动右臂 `-0.809 rad`）；在 `L2-OOD` 上 `r24` 子任务完成数由 `0.0/8` 提升至 `1.2/8`。
   - 受限于总合训仅 3.8 epochs（`l1=0.0257`，约为单任务 `ACT:sort v2` `0.0125` 的 2 倍），抓取末端仍有 ~1.5–2 cm 偏移。

---

## 6. LongSort 闭环系统基准与在线消融

为剥离上述低层多任务 BC 欠拟合混杂因素、受控评测 **VLM 高层规划 + 事件触发闭环监控 + 掉落恢复** 的系统效能，我们在 [`eval_longsort_benchmark.py`](scripts/eval_longsort_benchmark.py) 中采用 **解耦原子运动原语（`--executor-mode primitive`）** 驱动 B2 / B3 / Ours（B1 仍使用真实训练的神经网络策略 **`LangACT-Flat`**，2,000 步，`l1=0.0533`），统一通过 `DeepSeek-V4-Flash → GLM-4.5V` 链路在线运行：

### 6.1 LongSort L1–L3 与 Mid-Transport Drop Recovery 主基准（`n=5` / suite）

| 套件 | B1: Flat VLA (真实神经) | B2: Oracle Switch (上限) | B3: Open-Loop VLM (1 API/ep) | **Ours: Closed-Loop VLM** | 平均 API / ep (Ours) | Retry / Replan (Ours) |
|---|---:|---:|---:|---:|---:|---:|
| **L1 (4-step)** | 0/5 (0.0%, `0.0/4`) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%, `4.0/4`)** | 4.0 | 0.00 / 0.00 |
| **L2 Seen (8-step)** | 0/5 (0.0%, `1.2/8`) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%, `8.0/8`)** | 8.2 | 0.20 / 0.00 |
| **L2 OOD (8-step, 未见映射)** | 0/5 (0.0%, `0.0/8`) | 5/5 (100.0%) | 5/5 (100.0%) | **5/5 (100.0%, `8.0/8`)** | 8.2 | 0.20 / 0.00 |
| **L3 Seen (8-step + 叠塔)** | 0/5 (0.0%, `0.8/8`) | 0/5 (0.0%, `3.6/8`)* | **5/5 (100.0%)** | 3/5 (60.0%, `6.0/8`) | 10.6 | 0.60 / 1.20 |
| **L3 OOD (8-step + 未见叠序)** | 0/5 (0.0%, `0.4/8`) | 0/5 (0.0%, `1.6/8`)* | **5/5 (100.0%)** | 1/5 (20.0%, `3.6/8`) | 14.4 | 1.60 / 2.80 |
| **Drop Recovery L1 (中途强制掉块)** | 0/5 (0.0%, `0.0/4`) | 0/5 (0.0%, `2.0/4`) | 0/5 (0.0%, `2.0/4`) | **3/5 (60.0%, `2.8/4`)** | 7.6 | 0.00 / 1.60 |

> **关键机理洞察**：
> 1. **中途掉块恢复（`drop_recovery_l1`）**：在方块抓起后被外力强制弹落回桌面（`LongSortDropWrapper`），B1/B2/B3 均 **0/5 (0.0%)** 彻底失效，唯有 **Ours** 凭借腕部+顶视事件检查（见 `outputs/figures/closed_loop_recovery_storyboard.png`：$t=131$ 检出方块在中区未入右区 → 回退并重新抓取 $t=198$ → 放回右区 $t=299$ 验证通过）实现 **60% (3/5)** 端到端恢复（其余 2 个回合成功重抓并在 440 步上限前仅差最后放置收尾，`mean_steps=428.8`）。
> 2. **为何 B2 Oracle 在 L3 意外掉到 0%**：`_run_oracle_episode` 在 `check_atomic_subgoal` 刚放开夹爪的瞬间（尚未执行 `return_home` 垂直升离 6 cm 双层塔）就提前切换了子目标，导致未归位机械臂悬停挡位或下一阶段运动碰撞叠塔；而 B3 固定周期（76/94 步）恰好走完 `return_home`，在无扰动 L3 上获得 100%。
> 3. **为何 Ours 在 L3 偏低**：在 `pick` 停顿握持段（$t\approx 55$ 尚未升起）`arm_settled` 触发或 6 cm 叠塔遮挡引起局部误判，引发多余的重规划（`replan=2.80`）并在 `T_max=920` 前耗尽步数，提示未来可在 `L3` 提高 `arm_settled` 阈值或结合腕部高度判定。

### 6.2 LongSort L2-OOD 在线闭环消融实验

| 消融配置 | VLM 模型 | 评测回合 | 任务成功率 | 平均子任务 | API 调用 / ep | Token / ep | 在线验证 F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ours_default_glm45v` (默认全配置)** | `GLM-4.5V` | 5 | **5/5 (100.0%)** | **8.0/8.0** | **8.2** | **12,785** | **0.600** |
| `ab_glm4v_flash` | `GLM-4V-Flash` | 3 | 3/3 (100.0%) | 8.0/8.0 | 8.0 | 13,014 | 0.600 |
| `ab_window_k1` (单帧无滑窗) | `GLM-4.5V` | 3 | 3/3 (100.0%) | 8.0/8.0 | 8.0 | 11,079 | 0.600 |
| `ab_qwen35` | `Qwen3.5-Plus` | 3 | 2/3 (66.7%) | 7.33/8.0 | 10.33 | 16,480 | 0.546 |
| **`ab_no_wrist` (去掉腕部相机)** | `GLM-4.5V` | 3 | **0/3 (0.0%)** | 2.0/8.0 | 15.0 | 23,202 | 0.500 |
| **`ab_periodic_25` (每 25 步固定轮询)** | `GLM-4.5V` | 3 | **0/3 (0.0%)** | 0.0/8.0 | **31.0** (3.8×) | **53,271** (4.2×) | 0.000 |

> **关键发现**：事件触发器将每回合 API 调用从 31.0 次压减至 **8.2 次**（省下 **73.5% 调用与 76% token 开销**）且避免过程半途误判；去掉腕部相机后 `ab_no_wrist` 成功率由 100% 断崖式跌至 **0%**。

---

## 7. 关键复现与检查命令（Sandrone2）

```bash
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export HF_HOME="/efm-vepfs/group-jt/intern/pcx/eai2026-so101-project/.cache/hf"
export HF_HUB_OFFLINE=1

# 1. 单元测试与端到端环境 / dummy_eval 接口验收
.venv/bin/pytest -q tests/test_core.py
.venv/bin/python scripts/verify_all.py

# 2. 训练单任务 ACT (Lift / Stack / Sort) 并做 50-seed 闭环评测
.venv/bin/python scripts/train_act.py --task lift --steps 10000 --batch-size 64
.venv/bin/python scripts/train_act.py --task stack --steps 12000 --batch-size 64
.venv/bin/python scripts/train_act.py --task sort --img-h 360 --img-w 480 --d-model 384 --num-decoder-layers 6 --chunk-size 32 --kl-weight 1.0 --steps 15000 --batch-size 64
.venv/bin/python scripts/eval_policy.py --task lift --checkpoint outputs/runs/act_lift/best.pt --replan-every 16 --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task stack --checkpoint outputs/runs/act_stack/best.pt --replan-every 16 --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task sort --checkpoint outputs/runs/act_sort/best.pt --replan-every 32 --num-episodes 50

# 3. 离线 VLM 基准、LongSort 全闭环对照实验与消融、报告图表生成
.venv/bin/python scripts/eval_vlm_prototype.py
.venv/bin/python scripts/eval_longsort_benchmark.py --executor-mode primitive --num-episodes 5 --ablation-episodes 3 --vlm-model DeepSeek-V4-Flash --replan-every 24
.venv/bin/python scripts/make_report_figures.py
```

---

## 8. 最终统一视觉提示技能智能体（`EmbodiedSkillAgent`）10-Seed 对比实验

> 完整四阶段系统架构图、视觉处理样本与全部 VLM I/O 规范见 [`docs/ARCHITECTURE_AND_RESULTS.md`](docs/ARCHITECTURE_AND_RESULTS.md)。

本节汇总最终交付版本（统一权重 `vp_moe_pick_v5b_360x480_d384/best.pt` + `vp_moe_place_v3_360x480_d384/best.pt`，`replan_every=32`，配合 `GLM-4.5V` 闭环规划/定位/校验与 `track_objects_mot` 遮挡多目标追踪）在全部 `LongSort` 与 `SO101-MemBench` 基准及真机 30 Hz 验证集上的最终实测结果。

### 8.1 `LongSort` 完整 Baseline 对照阶梯（同容量 `360×480 d384`，实时 `GLM-4.5V`）

| 级别 | 方法 | `LongSort L2-OOD` | `LongSort L3-OOD` | 关键指标与说明 |
| :---: | :--- | :---: | :---: | :--- |
| **B1** | 端到端 `Flat LangACT` | `0 / 10 (0.0%)`<br>`CI [0.0%, 27.8%]` | `0 / 10 (0.0%)`<br>`CI [0.0%, 27.8%]` | 同容量端到端 BC 在 OOD 双臂组合指令上 10 seeds 全部未通过 |
| **B2a** | 分层 VLM + 单体纯语言 `LangACT` | `0 / 5 (0.0%)` | `0 / 3 (0.0%)` | `L2` 均仅完成 `1.6/8` 子任务（`33.0` 次调用）；`L3` 均 `2.3/8`（`46.3` 次） |
| **B2b** | 分层 VLM + 纯语言 `MoE`（Pick/Place 分离） | `1 / 5 (20.0%)` | `0 / 3 (0.0%)` | 分离 MoE 解锁 1 局 `L2`（`788` 步） |
| **Ours** | **统一 `EmbodiedSkillAgent`（`vp_moe_pick_v5b + vp_moe_place_v3`）** | **`8 / 10 (80.0%)`**<br>`CI [49.0%, 94.3%]` | **标准上限 `4 / 10 (40.0%)`**<br>**`2.0×` 合理上限 `5 / 10 (50.0%)`**<br>`CI [23.7%, 76.3%]` | `L2` 胜局均值仅 **`640.9` 步**（快于脚本专家 `656` 步），全 10 局均仅 **`13.9` 次 VLM 调用**；`L3` 达 `50%` |
| **Oracle** | 特权 3D 脚本专家（上界参考） | `30 / 30 (100.0%)` (`~656` 步) | `30 / 30 (100.0%)` | 视觉闭环智能体在 `L2-OOD` 胜局速度反超特权专家 |

- 补充评测：`Drop-Recovery L1`（空中强制松爪掉落扰动恢复）**`2 / 5 (40.0%)`**；`Targeted Skills`（边缘自由点位 + 跨中线抓取）**`4 / 4 (100.0%)`**。

### 8.2 `SO101-MemBench` 50 局 10-Seed 统一评测 vs. 无记忆基线

同一条闭环轨迹上同时报告标准步数上限与按期望完成时间推导的 `2.0×` 合理预算（$T_{\text{budget}} = T_{\text{obs}} + 2.0 \times T_{\text{nom}}$，折合 `21–75 s`）：

| 任务套件 (`n=10`) | 考察记忆维度 | **Ours @ 标准上限** | **Ours @ `2.0×` 合理上限** | 95% Wilson CI (`2.0×`) | 无记忆 / 随机基线 | 关键精度与效率亮点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1_FlashCueSort`** (`950 / 1350`) | 瞬态规则记忆 | **`6 / 10 (60.0%)`** | **`7 / 10 (70.0%)`** | `[39.7%, 89.2%]` | `1 / 5 (20.0%)` | 闪现规则记忆 **`10/10 (100%)`**；顺畅局 `655–663` 步 / `12` 次调用 |
| **`M2_HiddenCupRetrieve`** (`420`) | 遮挡物体持久性 + 连续移位追踪 | **`9 / 10 (90.0%)`** | **`9 / 10 (90.0%)`** | **`[59.6%, 98.2%]`** | `33.3%`（随机） | 遮挡多目标追踪实时准确率 **`10/10 (100%)`**；9 局胜局均值 `251.4` 步（最快 `213` 步一次揭杯） |
| **`M3_OccludedReturn`** (`950 / 1150`) | 无标记原始坐标空间记忆 | **`7 / 10 (70.0%)`** | **`10 / 10 (100.0%)`** | **`[72.2%, 100.0%]`** | — | **全部 10/10 精确回放**：误差最小 `0.2 mm`、中位 `8.4 mm`、均值 `11.2 mm`（远优于 `38 mm` 阈值） |
| **`M4_CountAndStop`** (`1250 / 1500`) | 情景计数与精准终止 | **`8 / 10 (80.0%)`** | **`9 / 10 (90.0%)`** | **`[59.6%, 98.2%]`** | — | $N \in \{2, 3\}$ 精准计数停止；$N=3$ 最快 `716` 步 |
| **`M5_SimonSaysSequence`** (`950 / 1100`) | 严格时序光环顺序记忆 | **`8 / 10 (80.0%)`** | **`8 / 10 (80.0%)`** | `[49.0%, 94.3%]` | `0 / 5 (0.0%)`（`5/5` 违规） | 严格按时序完成，胜局 `509–831` 步 / `9–25` 次调用 |
| **`SO101-MemBench` 合计 (`n=50`)** | 5 维度情景记忆综合 | **`38 / 50 (76.0%)`**<br>`CI [62.6%, 85.7%]` | **`43 / 50 (86.0%)`** | **`[73.8%, 93.0%]`** | **`1 / 10 (10.0%)`** (`M1+M5`) | 同任务 `M1+M5` 直接对照：**`15 / 20 (75.0%)`** vs **`1 / 10 (10.0%)`** |

> **跨全部 7 大长时程与记忆基准（`M1–M5` + `L2/L3-OOD`，`n=70`）单一统一权重合计**：标准上限 **`50 / 70 (71.4%, CI [60.0%, 80.7%])`**，`2.0×` 合理预算 **`56 / 70 (80.0%, CI [69.2%, 87.7%])`**。

### 8.3 真机 30 Hz 数据增强 vs. 无增强 Baseline（官方 10% 留出验证集）

| 官方真机任务 | 模型 | Clean 验证 `h16 MAE` | 光照/阴影/位姿扰动 `h16 MAE` | 抗扰退化幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **`Lift`**（50 eps, 6-DoF, 2-cam） | 无增强 Baseline (`noaug`) | `3.565 (1.78%)` | `4.739 (2.37%)` | `+32.9%`（过拟合，`train_l1=0.040`） |
| **`Lift`** | **Ours 5 类保标签增强 (`aug`)** | `4.324 (2.16%)` | **`4.297 (2.15%)`**（**-9.3%**） | **`-0.6%`（近零退化）** |
| **`Sort`**（100 eps, 12-DoF, 3-cam） | 无增强 Baseline (`noaug`) | `4.160 (2.08%)` | `5.389 (2.69%)` | `+29.5%` |
| **`Sort`** | **Ours 5 类保标签增强 (`aug`)** | **`3.815 (1.91%)`** | **`3.884 (1.94%)`**（**-27.9%**） | **`+1.8%`（Clean 与扰动双优）** |
| **`Stack`**（100 eps, 6-DoF, 2-cam） | **Ours 5 类保标签增强 (`aug`)** | **`3.150 (1.58%)`** | — | `best_val_l1 = 0.3015` |
| **实时推理压测** | `RealACTPolicyRunner`（双键兼容 + TE） | — | H20 单步 **`11.1–12.2 ms`（`82–90 Hz`）** | 远低于 30 Hz 预算（`< 33.3 ms`） |

---

## 9. 动态干扰扩展（`M6_DynamicSwapPair`）与标定 Real-to-Sim / 真机 `v3_final` 评测

所有原始逐回合评测 JSON 与运行日志均已归档至 [`results/`](results/README.md)。

### 9.1 `M6_DynamicSwapPair`：操作中途外部位置互换（10-Seed 通用闭环评测）

原始数据：[`results/eval/eval_m6_dynamic_swap/m6_10seed_results.json`](results/eval/eval_m6_dynamic_swap/m6_10seed_results.json)。
场景设定：初始三块中两块同色，盖上不透明杯后机器人按记忆揭开第一个同色杯；在首次揭杯过程中外部对剩余两杯执行位置互换，检验系统能否用通用运动检测 + 主动掩码 MOT 实时更新目标位置。

| 评测指标 (`n=10`) | 结果 | 说明 |
| :--- | :---: | :--- |
| 阶段一：同色目标对记忆准确率 | **`10 / 10 (100%)`** | 初始展示阶段准确识别同色对 |
| 首个目标杯触发与揭开 | **`10 / 10 (100%)`** | 稳定完成首杯抓取 |
| 外部运动事件通用检测 | **`10 / 10 (100%)`** | 零任务硬编码触发 |
| 通用主动掩码 MOT 追踪准确率 | **`9 / 10 (90.0%)`** | 遮挡互换后准确锁定第二目标区 |
| 静态记忆基线 / 纯 VLM 5 帧基线 | `0 / 10 (0.0%)` / `0 / 10 (0.0%)` | 无持续追踪机制均完全失效 |
| **端到端双杯任务成功率** | **`7 / 10 (70.0%)`** | 总耗时 `457.8 s`（10 局） |

### 9.2 标定 Real-to-Sim 数字孪生（`real2sim.py`）全量真机数据回放与 `v3_final` 评测

原始数据：[`results/eval_real2sim_v3_final/real2sim_v3_final_results.json`](results/eval_real2sim_v3_final/real2sim_v3_final_results.json) 及 [`results/eval_real2sim/`](results/eval_real2sim/)、[`results/eval_real2sim_v2_replay/`](results/eval_real2sim_v2_replay/)。

| 真机任务 | 标定仿真器全量状态回放 (`STATE_CLAMP`) | 标定仿真器全量动作回放 (`ACTION_DYN`) | Frozen DINOv2-ACT (`v3_final`, `chunk=16`) 零样本闭环 | 真机静摩擦起步安检 (`15 eps`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Lift`** (`50 eps`) | **`45 / 50 (90.0%)`** | **`45 / 50 (90.0%)`** | **`9 / 10 (90.0%)`**（`mean_d = 0.66 cm`，较旧版 ResNet-18 `2/10` 提升 `4.5×`） | `0/15 STUCK`，`cos_sim = +0.835` (`DELTA`) / `+0.882` (`ABS`) |
| **`Stack`** (`98 clean eps`) | **`47 / 98 (48.0%)`**（抓起 `88/98`） | **`31 / 98 (31.6%)`**（抓起 `91/98`） | `ABS`: `0/10` 叠稳（`4/10` 抓起，移至绿块上方 `0.6–0.8 cm`）；`DELTA`: `2/10`（20 局 `2/20`，`8/20` 抓起） | `0/15 STUCK`，`cos_sim = +0.921` |
| **`Sort`** (`98 clean eps`) | **`49 / 98 (50.0%)`**（红 `77/98`，绿 `64/98`） | **`28 / 98 (28.6%)`**（红 `70/98`，绿 `41/98`） | `ABS`: `0/10` 全成（右臂红块入区 `2/10`）；`DELTA`: `0/10`（`0/10`） | `0/15 STUCK`，`cos_sim = +0.913` |

---

## 10. 最终展示用全量 10-Seed 补齐（Group 1，seeds 0–9 @ `e287430`）

为保证最终展示（`outputs/slides_2026-12-30/slides.{html,pdf}`）中所有基线与消融均为严格统一版本的 `10-seed`（`seeds 0–9`）口径，我们在冻结版本 `e287430` 上对全部 10 项展示实验重新完成了 10 种子全量评测（共 100 局），原始逐回合 JSON 与日志归档于 [`results/eval/seed_gaps_group1_e287430/`](results/eval/seed_gaps_group1_e287430/)：

| # | 方法 / 配置 | 任务 | 旧结果 | **10-Seed 最终结果** | 平均 VLM 调用 | 原始结果文件 |
|---:|---|---|---:|---:|---:|---|
| 1 | `B2a`：VLM + 单一文本策略 (`lang_act_atomic`) | `LongSort L2-OOD` (`950`) | `0/5` | **`0 / 10 (0.0%)`** | `33.4` | `b2a_l2.json` |
| 2 | `B2a`：VLM + 单一文本策略 (`lang_act_atomic`) | `LongSort L3-OOD` (`1350`) | `0/3` | **`0 / 10 (0.0%)`** | `48.4` | `b2a_l3.json` |
| 3 | `B2b`：VLM + 纯文本 Pick/Place (`moe_novp`) | `LongSort L2-OOD` (`950`) | `1/5` | **`1 / 10 (10.0%)`** | `32.6` | `b2b_l2.json` |
| 4 | `B2b`：VLM + 纯文本 Pick/Place (`moe_novp`) | `LongSort L3-OOD` (`1350`) | `0/3` | **`0 / 10 (0.0%)`** | `47.3` | `b2b_l3.json` |
| 5 | 无记忆基线 (`v5b + v3`, `enable_memory=False`) | `MemBench M1 FlashCueSort` (`950`) | `1/5` | **`2 / 10 (20.0%)`** | — | `nomem_M1_FlashCueSort.json` |
| 6 | 无记忆基线 (`v5b + v3`, `enable_memory=False`) | `MemBench M5 SimonSaysSequence` (`950`) | `0/5` | **`0 / 10 (0.0%)`** | — | `nomem_M5_SimonSaysSequence.json` |
| 7 | 最终神经智能体 (`v5b + v3`)，空中强制松爪扰动 | `Drop-Recovery L1` (`650`) | `2/5` | **`5 / 10 (50.0%)`** | `15.2` | `drop_recovery_l1.json` |
| 8 | 期中规划器，去腕部相机 (`ab_no_wrist`) | `LongSort L2-OOD` | `0/3` | **`1 / 10 (10.0%)`** | `11.8` | `midterm_ab_no_wrist.json` |
| 9 | 期中规划器，每 25 步定期轮询 (`ab_periodic_25`) | `LongSort L2-OOD` | `0/3` | **`0 / 10 (0.0%)`** | `31.0` | `midterm_ab_periodic_25.json` |
| 10 | 期中规划器，事件触发默认版 (`Ours_closed_loop`) | `LongSort L2-OOD` | `5/5` | **`8 / 10 (80.0%)`** | **`9.3`**（**-70.0%**） | `midterm_Ours_closed_loop.json` |

### 10.2 Overnight `v6` Reticle Unification & Outer-Zone Stacking Recovery (`LongSort L3-OOD -> 6/10`)

- **Root Cause Identified**:
  1. `skill_coverage` and `any_start_skills` previously stored `place_on` `target_norm` projected at `z = 4.5 cm`, whereas `longsort_l3_train` and inference HSV grounding used the base cube's 2D centroid at `z = 1.5 cm` (~2.2% radial shift in outer zones, introducing a ~2 cm label conflict).
  2. Outer-zone failed stacks left the top cube tightly adjacent to the base cube, where `vp_moe_pick_v5b` lacked adjacent outer-zone re-grasp coverage.
  3. Code audit fixes in `src/eai_so101/vlm/monitor.py` (`reset_subgoal()` now clears `_front_buf` and resets `_was_open`/`_was_closed`) and `src/eai_so101/vlm/skill_agent.py` (relay prompt syntax alignment, `retract_arm` using active failed arm, full outer-zone bounds, and `place_replan_every=24`).
- **Data & Training**:
  - Relabeled all `place_on` segments in `skill_coverage` (360 eps) and `any_start_skills` (240 eps) to unified `z = 1.5 cm` (`skill_coverage_z15`, `any_start_skills_z15`).
  - Collected 160 outer-zone adjacent re-grasp + stacking recovery episodes (`scripts/collect_outer_stack_recovery.py`, unified `z = 1.5 cm`).
  - Retrained `vp_moe_place_v6_clean_360x480_d384` (12,000 steps, `l1 = 0.0175`) and `vp_moe_pick_v6_outer_360x480_d384` (8,000 steps, `l1 = 0.0165`).
- **10-Seed OOD Verification** (`results/eval/overnight_v6_stack_6of10/summary.json`, seeds 0–9):
  - **`LongSort L3-OOD`**: **`6/10 (60.0%)`** at 1,800 steps (`4/10` at 1,350 steps; `seed=0` 602 steps / 0 fails, `seed=8` 652 steps / 0 fails, `seed=6` 800 steps, `seed=9` 873 steps, `seed=7` 1,459 steps, `seed=5` 1,563 steps) — up from `5/10 (50.0%)`.
  - **`LongSort L2-OOD` regression check**: **`8/10 (80.0%)`** — zero regression.
