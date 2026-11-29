# eai2026-so101-project

Embodied AI 2026 课程大作业，Track 1：LeRobot SO-101。

**项目题目：** 用可验证子目标做闭环 VLM 规划，完成长程操作任务（*Closed-Loop VLM Planning with Verifiable Subgoals for Long-Horizon Manipulation on SO-101*）。高层由云端视觉语言模型（VLM）分解指令并按事件触发检验子目标，底层输出兼容课程 `dummy_eval.py` 的 20 Hz 目标关节位置控制信号，满足评测机 **RTX 4070 8 GB VRAM** 部署红线。

---

## 1. 当前进度总览

### 已完成（中期节点全线达标）
- **Track 1 仿真环境与脚本专家**：完整复现三区黑胶带桌面、双臂 SO-101 URDF 与标定广角畸变前置相机；脚本专家 50-seed 达到 **Lift 96.0% / Stack 96.0% / Sort 94.0%**。
- **大规模无特权仿真轨迹数据集**：采集 6 组任务共计 **640 条成功轨迹（15.4 GB，JPEG 打包）**，覆盖 Track 1 基础任务与自选 `LongSort` L1–L3。
- **Track 1 可部署纯神经策略（50 Held-Out Seeds 全部越过 50% 课程红线）**：
  - **ACT（Ours）**：仅用 RGB + Prompt + 本体关节角，**Lift 98.0% (49/50)**、**Stack 82.0% (41/50)**、**Sort 58.0% (29/50)**；峰值显存仅 **163–256 MB**，推理延迟 **0.51–0.82 ms/step**；
  - **SmolVLA（微调对照）**：`lerobot/smolvla_base`（450M 参数，99.9M 可微调，1.5k 步微调）在 15 seeds 上为 Lift 20.0% / Stack 0% / Sort 0%，占 **1,554 MB** 显存、耗时 **~17 ms/step**。
- **自选长程任务 `LongSort`（L1–L3 + 掉块微扰）与云端 VLM 闭环验证**：
  - 实现 `LongSortL1Env` / `L2` / `L3` 与中途弹落干扰器 `LongSortDropWrapper`，脚本专家 30-seed 综合 **149/150 (99.3%)**（0 IK 失败）。
  - 实现 `ParateraVLMClient`（优先探测 `DeepSeek-V4-Flash`，因 Paratera 上游持续 `HTTP 429` 无在线实例自动容错回退 **`GLM-4.5V`**，横向对比 `Qwen3.5-Plus` 与 `GLM-4V-Flash`）。
  - 离线 VLM 达到 **20/20 (100%) 规划匹配** 与 **0.960 验证 F1**（视觉区位角标叠加带来 **+31.0 pt** 增益）。
  - 在线系统基准（B2/B3/Ours 采用解耦原子运动原语剥离底层欠拟合，B1 为真实神经 `LangACT-Flat`）：`Ours` 在 **L1 / L2-Seen / L2-OOD 全部 100% (5/5)**，在**中途强制掉块（`Drop Recovery L1`）上达到 60% (3/5) 端到端恢复**（B1/B2/B3 全部 **0%**）；事件触发器比 25 步固定轮询省下 **73.5% API 调用**；去掉腕部相机在线成功率由 100% 跌至 **0%**。
- **文档、报告与工程验收**：完成详细实验报告 [`EXPERIMENTS.md`](EXPERIMENTS.md)、2 页英文中期报告 [`midterm_report/main.tex`](midterm_report/main.tex)（仅留队员姓名 `\todo{Name A..D}`）、论文配图、单元测试 `pytest`（5 passed）与端到端检查 `scripts/verify_all.py`。

### 下一阶段待推进（期末冲刺方向）
- **扩训多任务神经底层执行器 `LangACT-Atomic`**：已通过混合 `408-d` 槽位+BGE 编码器修复冻结 BGE 导致的左右臂串台问题（`L2-OOD` 子任务完成 `0.0 → 1.2/8`），当前仅训 ~3.8 epochs 仍有 ~1.5–2 cm 末端偏移；下一步将在 280 条 LongSort 数据上拉长训练并替换解耦原语，实现 **全端到端神经 VLA + 云端 VLM 闭环**。
- **提升 L3 叠塔闭环稳定性与真机迁移**：优化 L3 阶段 `arm_settled` 事件阈值以减少多余重规划，并接入官方真机采集数据进行实机评测验证。

![Track 1 训练曲线与评测结果](midterm_report/figures/training_and_benchmark.png)

---

## 2. 数据是如何产出的？

全部仿真轨迹由 [`scripts/collect_trajectories.py`](scripts/collect_trajectories.py) 驱动 **SAPIEN 3.0.3 物理仿真 + 5-DoF 顶视脚本专家** 自动采集并过滤仅保存成功回合：

1. **高保真仿真底座（[`src/eai_so101/envs/base.py`](src/eai_so101/envs/base.py)）**：
   - 物理步频 `240 Hz`、控制频率 `20 Hz`（每步 12 次子步仿真），PhysX 求解器迭代调至 **32 iters** 以消除闭合夹爪时的关节力矩泄漏。
   - 加载官方 SO-101 URDF 时在内存中自动拆分 `gripper_link` 上的 `Wrist_Cam_Mount` 碰撞体（不改原 URDF），避免夹取 3 cm 方块时固定颌碰撞穿模。
   - **真实镜头对齐**：顶视前置相机（高 `40.7 cm`，`117.12° × 73.63°`）按课程 `track1_realworld_details.pdf` 标定内参 `FRONT_CAM_MTX` 与径向桶形畸变 `FRONT_CAM_DIST`（$k_1=-0.7354$），通过预计算 OpenCV 重映射表实时生成与真机一致的广角畸变画面；双腕部相机为 `640×480`、`FOVy=50°` 透视视角。
2. **顶视 5-DoF Pinocchio IK 脚本专家（[`src/eai_so101/experts/`](src/eai_so101/experts/)）**：
   - 使用 Pinocchio 阻尼最小二乘（DLS）逆运动学求解顶视抓取姿态，利用方块 4 重旋转对称性（接近肩部限位时自动回退 `wrist_roll ≈ 0`）。
   - 精确补偿 3D 打印固定颌几何偏置（张开对准 `23 mm`、夹紧中心 `-15.0 mm` 偏置与放置 `15.0 mm` 补偿），按阶段状态机（`approach → descend → close → hold_grasp → lift → transport → lower → release → settle → retreat → return_home`）执行。
3. **多进程采集与无损结构打包**：
   - 采用光追降噪渲染（`--rt-spp 2`、`--num-workers 4`），每帧图像即时编码为 JPEG（`--jpeg-quality 92`）按字节流 + 偏移索引存入单回合 `.npz`，将 640 条 640×480 三视角数据压缩至 **15.4 GB**。

| 数据集目录（位于计算节点 `data/sim_trajectories/`） | 任务类型 | 成功 / 尝试（采集成功率） | 平均步数 | 磁盘占用 |
|---|---|---:|---:|---:|
| `lift` | Track 1 单臂抓举 | 120 / 124 (96.8%) | ~71 | 480 MB |
| `stack` | Track 1 单臂叠放 | 120 / 130 (92.3%) | ~132 | 921 MB |
| `sort` | Track 1 双臂分拣 | 120 / 125 (96.0%) | ~307 | 2.7 GB |
| `longsort_l1_train` | LongSort L1（2 块 4 步） | 80 / 84 (95.2%) | ~312 | 1.8 GB |
| `longsort_l2_train` | LongSort L2（4 块 8 步） | 100 / 100 (100.0%) | ~636 | 4.8 GB |
| `longsort_l3_train` | LongSort L3（4 块分拣+叠塔） | 100 / 100 (100.0%) | ~636 | 4.7 GB |
| **合计** | **6 组任务** | **640 条成功轨迹** | — | **15.4 GB** |

---

## 3. 数据是什么样的？（目录与 `.npz` 结构）

每个任务目录包含一个汇总元信息 `manifest.json` 和若干 `episode_XXXX.npz`。下图为从真实训练文件 `longsort_l2_train/episode_0000.npz` 解码出的同步三视角相机画面与双臂 6-DoF 关节曲线：

![真实数据集多视角画面与关节轨迹解包](docs/figures/dataset_sample_preview.png)

### 单条 `episode_XXXX.npz` 字段说明（双臂 20 Hz 为例）

| 字段名 | Shape / Dtype | 含义 | 是否允许输入可部署策略 |
|---|---|---|---|
| `image_front_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 顶视前置畸变相机帧 | 是（RGB 观测） |
| `image_left_wrist_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 左臂腕部近景帧（单臂任务为 `image_wrist_*`） | 是（RGB 观测） |
| `image_right_wrist_jpg_bytes` / `_offsets` | JPEG 流（解码 `480×640×3 uint8`） | 右臂腕部近景帧 | 是（RGB 观测） |
| `left_arm` / `right_arm` | `(T, 6) float32` | 6-DoF 当前关节位置（rad）：`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` | 是（本体观测） |
| `action` | `(T, 6)` 或 `(T, 12) float32` | 20 Hz 目标关节位置指令 | 是（监督标签） |
| `prompt` | scalar string | 回合级自然语言总指令 | 是（文本观测） |
| `subtask` / `phase` / `arm` | `(T,) string` | 逐帧原子子目标文本（如 `right arm: pick the blue cube`）、11–12 类动作阶段与执行臂标签 | 用于多任务 LangACT / 评测分析 |
| `cube_names` / `cube_positions` | `(N,)` / `(T, N, 3) float32` | 方块 3D 世界坐标真值 | **严禁输入策略**（仅用于离线计算校验真值） |

---

## 4. 模型是什么架构？

项目包含四套清晰解耦的策略/系统架构，底层全部通过 [`DeployableSO101Policy`](src/eai_so101/policies/eval_interface.py) 对齐课程 `dummy_eval.py`（`reset()` / `get_action()` / `get_actions()`）：

### 4.1 单任务轻量化视觉运动策略：`ACTPolicy`（[`src/eai_so101/policies/act.py`](src/eai_so101/policies/act.py)）
- **视觉编码**：共享 ImageNet 预训练 `ResNet-18`（去掉全局平均池化，保留完整 $H/32 \times W/32$ 空间特征网格），经 `1×1 Conv` 投射至 `d_model`，叠加 **2D 正弦空间位置编码** + **可学习相机 ID 嵌入**，展开为多视角空间 Token 序列。
- **CVAE 风格潜变量（仅训练期）**：3 层 Transformer Encoder 编码 `[CLS, state, action_chunk]`，输出 32 维高斯潜变量 $z$（KL 散度在 **`fp32`** 下计算，避免 `bf16` 下 KL 负值坍缩）；推理时取零先验 $z = 0$。
- **Transformer 编解码与动作块预测**：将 `[z_tok, proprio_tok, multi_view_vis_tokens]` 送入 4 层 Transformer Encoder；Decoder 使用可学习动作查询向量 `query_embed (chunk_size, d_model)` 经 4–6 层跨注意力解码，由 2 层 GELU MLP 输出未来 `chunk_size` 步目标关节位置；训练损失为 **夹爪维度加权（2.0×）L1 + KL**。
- **实测配置**：Lift/Stack 使用 `240×320, d_model=256, dec=4, chunk=24, replan=16`（163 MB）；Sort v2 使用 `360×480, d_model=384, dec=6, chunk=32, replan=32`（256 MB）。

### 4.2 语言条件多任务策略：`LangACTPolicy`（[`src/eai_so101/policies/lang_act.py`](src/eai_so101/policies/lang_act.py)）
- 在 `ACTPolicy` 基础上升级为统一 12-DoF 三视角语言条件模型：
  - **混合语义-槽位文本编码器（`408-d`）**：将冻结的 `BAAI/bge-small-en-v1.5`（384-d）与仅从原始指令文本解析的 **24-d 结构化语义槽位特征**（机械臂极性、pick/place 技能类型、主客体颜色、目标区位与前后槽位）按 `0.25 : 0.97` 单位化拼接，彻底解决纯 BGE 对 `left arm` / `right arm` 相似度高达 `0.969` 导致的串臂问题。
  - **双重语言注入**：经 `text_mlp` 映射后，一方面通过 **FiLM（`scale + shift`）** 对所有相机空间特征图做通道调制，另一方面作为独立 `lang_tok` 与 `z_tok / proprio_tok / vis_tok` 一并输入 Transformer Encoder。

### 4.3 开源 VLA 微调对照：`SmolVLAPolicy`（[`scripts/train_smolvla.py`](scripts/train_smolvla.py)）
- 基于 HuggingFace 预训练权重 `lerobot/smolvla_base`（总计 **450M** 参数），在独立 `.venv_smolvla` 环境中加载。
- 采用官方高效微调配置：`freeze_vision_encoder=True`、`train_expert_only=True`、`train_state_proj=True`（共 **99.9M** 可训练参数），输入 3 路 `256×256` RGB 图像 + 12-DoF 归一化状态 + 文本指令，输出 12-DoF 动作块（`chunk_size=32, n_action_steps=16`）。

### 4.4 云端闭环 VLM 分层规划与验证系统（[`src/eai_so101/vlm/`](src/eai_so101/vlm/) & [`hierarchical.py`](src/eai_so101/policies/hierarchical.py)）
```text
自然语言指令 + 初始前视图
        │
        ▼
  [ VLMPlanner ] ──► 输出结构化 JSON 子目标序列 (arm, skill, object, target, verify_question)
        │
        ▼
  [ Low-Level Executor ] ──► 20 Hz 闭环执行当前子目标 (LangACT / Primitive)
        │                          ▲
        │ (本体关节事件触发:        │ PASS -> 推进下一步
        │  闭合抬起/放开回撤/超时)  │ FAIL -> retry (若 place 失败自动回退到对应颜色 pick) / replan
        ▼                          │
  [ EventTriggeredMonitor (k=2) ] ──► [ VLMVerifier (叠加机臂视角区位角标 + 腕部特写) ]
```
- **模型容错链路（`ParateraVLMClient`）**：兼容 OpenAI `/v1/chat/completions`，优先探测 `DeepSeek-V4-Flash`，检测到 429/不可用时自动无缝切换至 `GLM-4.5V`（或命令行指定的 `Qwen3.5-Plus` / `GLM-4V-Flash`）。
- **事件触发监控（`EventTriggeredMonitor`）**：不在每个时间步轮询 VLM，仅在夹爪闭合后稳定抬起、松开回撤稳定或单步超时时触发验证，并截取 $k=2$ 帧滑窗（前置顶视图叠加机械臂视角 `LEFT/MIDDLE/RIGHT` 标注 + 当前执行臂腕部相机），兼顾极低 API 开销与中途掉块恢复能力。

![VLM 与 LongSort 基准结果](midterm_report/figures/vlm_and_longsort.png)

![中途掉块闭环恢复故事板](midterm_report/figures/closed_loop_recovery_storyboard.png)

---

## 5. 仓库目录结构

| 路径 | 内容 |
|---|---|
| [`CHECKLIST.md`](CHECKLIST.md) | 课程要求核对清单：时间节点、报告要求、任务定义、评分细则、真机参数 |
| [`PLAN.md`](PLAN.md) | 研究计划与最新迭代里程碑状态 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | 完整实验记录：Track 1 ACT vs SmolVLA、VLM 原型/消融、LongSort 闭环与复现指令 |
| [`docs/figures/`](docs/figures/) | 数据集真实多视角解包示例图 |
| [`src/eai_so101/envs/`](src/eai_so101/envs/) | Lift / Stack / Sort 及 LongSort L1–L3 / DropWrapper SAPIEN 仿真环境 |
| [`src/eai_so101/experts/`](src/eai_so101/experts/) | 5-DoF 顶视 Pinocchio IK 脚本专家与 LongSort 反应式原子子目标专家 |
| [`src/eai_so101/policies/`](src/eai_so101/policies/) | ACT、混合语义-槽位 LangACT、闭环分层策略及兼容 `dummy_eval` 的统一接口 |
| [`src/eai_so101/vlm/`](src/eai_so101/vlm/) | Paratera VLM 客户端、规划器、子目标验证器、事件触发监控器 |
| [`scripts/`](scripts/) | 轨迹采集、ACT/LangACT/SmolVLA 训练评测、VLM 基准、LongSort 实验及论文作图脚本 |
| [`tests/`](tests/) | 核心模块、文本槽位分离与掉块回退恢复单元测试 |
| [`midterm_report/`](midterm_report/) | 中期报告 `main.tex`（英文 NeurIPS 2026 模板，<= 2 页）与实测配图 |
| [`course_materials/`](course_materials/) | 课程原件：项目公告、Track 1 真机细节、参考脚本和 SO-101 模型 |

---

## 6. 快速复现与编译报告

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

**编译中期报告**：把官方 `neurips_2026.sty` 放到 `midterm_report/main.tex` 旁边（或将整个 `midterm_report/` 上传至 Overleaf），用 `pdflatex` 编译即可得到严格 <= 2 页的正式 PDF（提交前请补充作者姓名与分工 `\todo{Name A..D}`）。

> **语言约定**：仓库文档与实验记录使用中文，课程报告（`midterm_report/` 与后续期末报告）使用英文。`course_materials/` 中已屏蔽组队链接与助教联系方式，详见 [`course_materials/README.md`](course_materials/README.md)。
