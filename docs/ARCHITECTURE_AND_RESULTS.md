# SO-101 具身技能智能体：系统架构与对比实验总账

> [!NOTE]
> 本文档为截至 **2026-12-09**（GitHub `origin/main` 提交 **`016cb03`**，单元测试 `6 passed`）的**最终统一系统架构**与**对标 Baseline 实测成果**。

---

## 1. 最终系统架构与运行流程

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/architecture_overview_zh_dark.svg">
  <img alt="系统总体架构图（阶段 1–4 数据流与闭环恢复机制）" src="figures/architecture_overview_zh_light.svg">
</picture>

<sub>English version: [light](figures/architecture_overview_en_light.svg) · [dark](figures/architecture_overview_en_dark.svg)</sub>

### 详细运行流程

1. **阶段一：记忆初始化（`src/eai_so101/vlm/memory.py`）**
   - **抗噪采样与关键帧分段（图 1(a)(b)）**：开局阶段持续读取前视 RGB 帧（`640×480`），同时缓存缩放后的 `320×240` 连续帧序列 `observed_frames` 供逐帧追踪使用。对桌面工作区（`y ∈ [0.18H, 0.86H], x ∈ [0.04W, 0.96W]`）缩放至 `160×112` 并做 `3×3`（$\sigma=0.8$）高斯模糊抑制渲染散斑，切分 `7×10` 网格计算帧间最大 patch 绝对差 `step_diff`；当 `step_diff >= 1.9` 时缓存运动段，连续静置 `>= 4` 帧（或到达 `max_observe_steps=155`）提交该段，并对长度 `>= 32` 的长运动段在 5 帧平滑速度能量的局部极小值（谷值 `< 0.65×` 邻峰）处切分，提取事件关键帧与可视化轨迹箭头。
   - **初始语义提取（图 1(a)(b)）**：将按时间编号的关键帧叠加 `0–1000` 网格一次送入 VLM，提取 `t=0` 时刻各物体初始 2D 坐标 `initial_object_coords_1000`、瞬态规则映射（如闪现区色垫）与高亮先后顺序；当开局画面静止（`len(keyframes) <= 1`）时，直接保留原始任务指令。
   - **遮挡多目标追踪（`track_objects_mot`，图 1(c)(d)）**：当开局检测到持续运动时，以 `t=0` 坐标初始化各物体连续状态 $(x_i, y_i, v_{xi}, v_{yi}, A_{\text{peak}, i})$，在 `320×240` 连续帧流上逐帧执行 SORT 风格多目标追踪：
     - 用**三帧差分** $\min(|I_t - I_{t-3}|, |I_{t+3} - I_t|) > 10$ 提取每帧运动前景轮廓（图 1(c)），聚焦当前帧实体位置并过滤单帧闪烁；
     - 静止物体在连续 `5` 帧沿向外一致轨迹移动（`net_move >= 38`, `d_last >= d_first + 20`）后转为运动态，过滤瞬态光影与原地落下的遮罩物；
     - 运动态下每帧执行恒速预测 $\hat{p}_i = p_i + v_i$ 与全局 1 对 1 **匈牙利最优分配**（`linear_sum_assignment`，融合速度自适应门控、方向余弦惩罚与面积一致性）；当两条运动轨迹预测间距 `< 105` 进入互遮挡区时，双方按 `0.98 v_i` 对称惯性滑行穿过遮挡区，分离后再由匈牙利匹配重新锁定；
     - 物体停稳时，若启动后有效命中 `< 3` 帧则回滚至锚点，否则利用目标周围 `4 px` 局部边界环中值背景颜色提取静帧前景质心，校准最终 2D 坐标（图 1(d)）写入共享工作记忆 `WorkingMemory`。

   ![图 1：阶段一视觉处理样本 — (a) M1 色垫关键帧，(b) M5 信标关键帧，(c) M2 三帧差分前景轮廓，(d) 遮挡多目标追踪结果](figures/vp_sample_stage1_memory_mot.png)

2. **阶段二：VLM 规划与定位（`planner.py` / `skill_agent.py`）**
   - **结构化子目标规划（图 2(a)）**：`VLMPlanner` 将带底部区域标签的前视图（图 2(a)）、原始指令与 `WorkingMemory` 上下文送入 `GLM-4.5V`（`max_tokens=1500, temperature=0.0`），生成有序 JSON 序列 `SubgoalStep(arm, skill, object_color, target_zone, target_object, slot)`。规则要求：每个 `pick` 后紧跟同臂 `place_in_zone` 或 `place_on`；显式转移链（如 `middle -> right -> ...`）逐箭头展开为完整步对；允许任选外区时按物体水平位置就近路由到对应手臂并交替分配 `front/back` 槽位。
   - **区域裁剪定位（图 2(b)）**：针对已知所属区域的单目标，先在原始 `640×480` 前视图上裁出该区域（`right: x∈[0.02,0.42]`, `middle: [0.28,0.72]`, `left: [0.58,0.98]`, `y∈[0.14,0.88]`）并双三次放大 `1.8×`、叠加 `0–1000` 网格送入 VLM，借此缩小搜索视野、放大目标细节并规避跨区误检，再将输出的包围框 `[x1, y1, x2, y2]` 线性反算为全图归一化粗坐标 `(cx, cy)`；JSON 解析采用模糊键名匹配，全图多目标定位若超出区域横坐标范围则自动回退该区域裁剪重检。
   - **局部精修与空位选择（图 2(c)(d)）**：由于粗定位仍存在若干像素的偏移，系统以 `(cx, cy)` 为中心做二次精校准，将准星误差收敛到电机策略可稳定抓取与堆叠的窗口内（`< 2–3 px`）——在原始 `640×480` 图像上，红/绿/蓝/黄方块于 `±72 px` 窗口内通过纯 RGB HSV 质心锁定中心（图 2(c)，耗时 `~0.3 ms`），灰杯顶把手等非彩色目标则截取 `160×160` 局部块双三次放大 `2.5×` 至 `400×400` 叠加细网格再由 VLM 精定位（图 2(d)）。对于放置动作，系统按 `free_place_mode="auto"` 确定无碰撞落点：标准空槽位直接使用预定义槽位中心，当槽位 `0.075` 半径内被他物占据、指令含相对位置描述或处于重试阶段时，调用 VLM 在 `0–1000` 网格上选择避障空位。
   - **运动限制下的动作序列合理化**：每次派发技能前按双臂可达范围与夹爪状态自动修正动作序列——(a) 若上一步刚由对侧臂抓起同一物体且夹爪仍处于握持区间（`q_grip ∈ [0.13, 0.42]`），先补插对侧臂放置到 `middle center`；(b) 若执行 `place_*` 时当前臂夹爪读数 `< 0.13`（空闭）或 `> 0.52`（大张），自动在当前步前补插 `pick` 并清空该物体坐标缓存；(c) 若 `pick` 目标超出当前臂单臂可达横坐标（左臂 `nx < 0.405` 或右臂 `nx > 0.655`）而对侧臂可达，则在当前步前自动插入 `对侧臂 pick → 放至 middle center` 两步双臂接力。

   ![图 2：阶段二视觉处理样本 — (a) 规划/校验区域底条，(b) 1.8x 区域裁剪网格，(c) ±72px 局部 HSV 精修，(d) 2.5x 400x400 灰杯把手放大精定位](figures/vp_sample_stage2_grounding_refine.png)

3. **阶段三：视觉提示电机技能（`motor_skills.py` / `lang_act.py` / `visual_prompt.py`）**
   - **2D 视觉提示渲染（图 3(a)(c)）**：直接将阶段二输出的归一化目标坐标 `target_xy` 以高对比度品红准星（`RGB=(255,0,255)`，十字 + 圆环，与桌面及方块色系区分明显）绘制到前视图对应像素位置，将空间目标直观编码进图像输入。
   - **技能网络（Skill VLA / ACT）的语言与视觉输入及动作块推理（图 3(a)(b)）**：
     - **视觉与本体输入**：叠加品红准星的前视图 + 左腕部图 + 右腕部图（三视角统一缩放至 `360×480`）以及当前 `12-DoF` 关节角 `qpos`；
     - **语言输入**：接收阶段二子目标编译出的原子自然语言指令 `SubgoalStep.subtask_prompt`，统一采用三种格式：
       - 抓取：`"{arm} arm: pick the {object} cube"`（例：`"left arm: pick the red cube"` / `"left arm: pick the gray cup in left zone cube"`）；
       - 区域放置：`"{arm} arm: place the {object} cube in the {zone} zone ({slot})"`（例：`"right arm: place the red cube in the right zone (front)"`）；
       - 堆叠放置：`"{arm} arm: place the {object} cube on the {base} cube in the {zone} zone"`（例：`"left arm: place the red cube on the yellow cube in the left zone"`）；
     - **语言编码与策略推理**：上述文本同时送入冻结的 `BAAI/bge-small-en-v1.5`（`384-d`）与确定性语义槽解析器 `_parse_prompt_slot_features()`（`24-d`，显式编码活跃臂、技能类型、目标物体色、目标区、底块色与槽位），拼接为 `408-d` 混合语言嵌入，通过 FiLM 仿射调制注入三视角 ResNet-18 视觉特征并送入 Transformer CVAE ACT（`d_model=384, enc=4, dec=6, chunk_size=32`）。其中，品红准星仅绘制在前视图上，指令中保留颜色语义槽一方面统一了技能策略与纯语言基线的输入接口，另一方面在夹爪下降、前视图被机械臂遮挡的末段接触期，可与未画准星的腕部相机画面互补消歧（紧邻多块时明确区分目标块与底块）；对于灰杯等非彩色物体，颜色槽置零，策略直接依靠前视图准星与活跃臂槽位完成抓取。`PickSkill`（`vp_moe_pick_v5b`）与 `PlaceSkill`（`vp_moe_place_v3`）以 `replan_every=32` 在 20 Hz 下输出 12-DoF 目标关节角。训练时 `vp_moe_pick_v5b` 在 1,220 条轨迹上叠加 `±5.0 px` 准星抖动并按 `--dir-boosts multi_height_pick=3.0 full_yaw_pick=1.5` 做目录类别均衡采样，覆盖全平面 `±45°` 旋转抓取、$z \in [1.6, 7.6\text{ cm}]$ 多高度/杯把抓取与空中任意起点恢复。
   - **平滑回零原语**：`RetractSkill` 通过 14 步余弦插值将指定手臂从当前关节角平滑拉回 `ARM_HOME_QPOS`，用于重规划前清场或安全复位。

   ![图 3：阶段三与阶段四视觉样本 — (a) 2D 品红目标准星，(b) 活跃臂腕部抓取特写，(c) M3 记忆初始坐标回放准星](figures/vp_sample_stage3_reticle_and_verify.png)

4. **阶段四：闭环监控与恢复（`monitor.py` / `verifier.py` / `skill_agent.py`）**
   - **本体感受边沿触发（何时调用校验器，图 3(b)）**：技能运行期间持续监测活跃臂 6-DoF 关节轨迹与夹爪开合角 `q_grip`：
     - `pick` 阶段：步数 `>= 25` 且夹爪由张开（`>= 0.40 rad`）跨越闭合（`<= 0.33 rad`）后，等待抬升稳定 `22–32` 步触发 `gripper_close_lift`；
     - `place_*` 阶段：步数 `>= 25` 且夹爪由闭合（`<= 0.34 rad`）跨越张开（`>= 0.42 rad`）后，等待回撤 `18–36` 步触发 `gripper_open_retreat`；
     - 兜底触发：若未出现开合边沿，则在达到最小步数（`pick >= 72`, `place >= 88`）且最近 6 帧最大关节变化量 `< 0.008 rad` 时触发 `arm_settled`，或到达子目标超时上限（`pick: 95` 步，`place: 125` 步）触发 `timeout`。
   - **三分支选择逻辑（按严格优先级依次判定，见 `EventTriggeredMonitor._consume_result()`）**：
     1. **分支 1 — `advance`（推进）**：当且仅当 `VLMVerifier` 返回 `satisfied == true`。将已完成步骤写入 `WorkingMemory.event_log`（更新工作记忆状态），若刚完成 `place_*` 则同步清除坐标缓存 `_cube_boxes_norm` 中的旧坐标；清空动作块缓存与重试计数 `retries_on_current = 0`，无需重新规划，直接推进至下一子目标的区域裁剪定位。
     2. **继续等待 — `continue`（保持当前技能）**：当 `satisfied == false` 且 `failure_mode == "in_progress"`，且本次触发事件为非 `timeout` 并距超时还剩 `> 10` 步时，判定动作仍在进行中，继续执行当前动作块。
     3. **分支 3（提前触发）— `replan`（严重状态偏离直接重规划）**：当 `satisfied == false`，且**当前为放置类技能（`step.skill != "pick"`）**且 `failure_mode ∈ {"dropped", "not_grasped", "wrong_zone", "misaligned_stack"}`（且尚未耗尽重试）时，直接进入 `replan`——因物体已中途掉落、放错区或堆叠偏离，须先执行 14 步 `RetractSkill` 安全回零并清空坐标缓存，再调用 `VLMPlanner.replan()` 基于最新画面与已完成列表重新规划 `pick → place`。
     4. **分支 2 — `retry`（就地重试）**：其余失败情形（典型如 `pick` 出现 `not_grasped` / `dropped` / `timeout`，或 `place` 超时）且 `retries_on_current < max_retries_per_step (=2)` 时，递增 `retries_on_current += 1` 进入 `retry`。若失败的是 `place_*` 且上一步为同一物体的 `pick`，先回退一步 `step_idx -= 1` 并弹出上一步完成记录；默认 `retract_on_retry="only_when_needed"` 直接从当前空中姿态强制重新执行阶段二区域裁剪与局部精修（`force_reground=True`），立即重调技能。
     5. **分支 3（兜底触发）— `replan`（重试耗尽升级重规划）**：当 `retries_on_current >= max_retries_per_step (=2)` 仍未通过校验时，执行 14 步 `RetractSkill` 回零、清空坐标缓存并调用 `VLMPlanner.replan()`。

### 全部 VLM 调用接口的输入与输出规范（统一模型：`GLM-4.5V`，`temperature=0.0`）

| 调用位置与函数 | 触发时机 | 视觉输入（图像与叠加层） | 文本 / 状态输入 | 结构化 JSON 输出 Schema 与具体示例 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 记忆初始化语义提取**<br>`extract_working_memory_vlm`<br>(`memory.py`) | 开局观测稳定后调用 **1 次** | `1–8` 张按时间编号的关键帧（叠加 `EVENT #k (t=...)` 标签、`0–1000` 网格与运动轨迹箭头，图 1(a)(b)） | 原始用户指令、关键帧数、图像左右与工作区坐标约定 | `{"summary": "...", "cue_bindings": {"left_zone": ["blue","yellow"], "right_zone": ["red","green"]}, "ordered_sequence": ["blue","red","green"], "initial_object_coords_1000": {"red": [540,465], "blue": [213,475], "green": [849,465]}, "final_target_zone": "left", "concrete_task_instruction": "..."}`（`max_tokens=1024`） |
| **2. 高层任务规划 / 重规划**<br>`VLMPlanner.plan` / `replan`<br>(`planner.py`) | 初始规划 **1 次**；`replan` 分支触发时追加调用 | `1` 张最新 `640×480` 前视图（叠加底部 `right zone (R-arm) / middle zone / left zone (L-arm)` 区域色条，图 2(a)） | 原始指令 + `WorkingMemory.to_context_str()`（`replan` 时额外附带已完成步骤列表 `completed_steps`、失败步骤与失败原因） | `{"steps": [{"arm": "right", "skill": "pick", "object_color": "red", "target_zone": null, "target_object": null, "slot": null, "expected_state": "the right gripper holds the red cube lifted above the table"}, {"arm": "right", "skill": "place_in_zone", "object_color": "red", "target_zone": "right", "target_object": null, "slot": "front", "expected_state": "..."}]}`（`max_tokens=1500`） |
| **3. 目标 2D 粗定位与局部放大精修**<br>`_ground_in_zone_crop` / `_ground_objects_vlm` / `_refine_target_local`<br>(`skill_agent.py`) | 首次抓取/堆叠前或 `retry` 时（彩色方块精修用本地 HSV；非彩色目标追加 1 次 `2.5×` 局部放大 VLM） | 原始 `640×480` 裁出的 `1.8×` 区域放大图（图 2(b)）或全图 / `160×160 → 400×400` 局部 `2.5×` 放大图（图 2(d)），叠加 `0–1000` 网格 | 目标语义描述（如 `"red"`、`"gray cup in left zone"`）及目标所在区域提示 | `{"gray cup in left zone": [428, 395, 605, 580]}`（紧致包围框 `[x1, y1, x2, y2]`，`0–1000` 归一化坐标，反算为全图 `target_xy`，`max_tokens=360`） |
| **4. 避障自由放置点选择**<br>`_ground_free_place_vlm`<br>(`skill_agent.py`) | 当 `free_place_mode="auto"` 判定标准槽位 `0.075` 半径内被占、指令含相对位置描述或放置重试时调用 | `1` 张最新 `640×480` 前视图（叠加 `0–1000` 坐标网格与区域标题） | 待放置区域、放置意图与避障约束（距已有方块 `>= 80`、远离黑胶带边界） | `{"point": [235, 620], "reason": "empty spot in front half of right zone clear of red cube"}`（`max_tokens=200`） |
| **5. 闭环子目标状态校验**<br>`VLMVerifier.verify`<br>(`verifier.py`) | 阶段四夹爪边沿事件（`gripper_close_lift` / `gripper_open_retreat`）、`arm_settled` 或 `timeout` 时触发 | 最近 `2` 帧 `640×480` 前视图（`t-1` 与最新帧，带底部区域色条）+ `1` 张活跃臂最新腕部相机近景图（图 3(b)） | 当前子目标 `skill / arm / object_color / target_zone / expected_state` + 双臂夹爪弧度语义摘要（如 `right_grip=0.26 rad, closed gripping ~3cm object`） | `{"satisfied": true, "confidence": 0.94, "failure_mode": "none", "reason": "The right gripper visibly holds the red cube lifted above the tabletop at 0.26 rad."}`；失败示例：`{"satisfied": false, "confidence": 0.91, "failure_mode": "dropped", "reason": "The red cube fell onto the middle zone and the right gripper is open at 0.62 rad."}`（`max_tokens=220`） |

### 核心代码模块索引

| 层级 | 文件路径（远端仓库） | 核心职责与关键设计 |
| :--- | :--- | :--- |
| **记忆初始化与多目标追踪** | `src/eai_so101/vlm/memory.py` | `VisualKeyframeMemory`（高斯平滑 ROI 动静分段 + `320×240` 连续帧缓存）+ `track_objects_mot`（三帧差分 + 恒速预测 + 匈牙利 1-to-1 分配 + 互遮挡对称滑行 + 局部边界环质心精修）+ `WorkingMemory` 共享记忆状态 |
| **智能体编排与包装层** | `src/eai_so101/vlm/skill_agent.py` | `EmbodiedSkillAgent` 统一驱动全部 `LongSort` 与 `SO101-MemBench (M1–M5)`；`1.8×` 区域裁剪定位 + 粗到精局部精修（彩色 `0.3 ms` HSV / 非彩色 `2.5×` 局部放大）；按需自由空位选择、移位缓存失效、运动限制下的动作序列合理化（空夹爪补 `pick` 与超可达双臂接力）、就地重试 |
| **高层规划与闭环校验** | `src/eai_so101/vlm/planner.py`<br>`src/eai_so101/vlm/verifier.py`<br>`src/eai_so101/vlm/monitor.py`<br>`src/eai_so101/vlm/client.py` | 开放词汇桌面任务规划（支持长转移链精确计数与任选外区就近分流，`max_tokens=1500`）；本体感受边沿触发校验与三分支恢复；`read_api_key_file()` 自动跳过注释行，支持通过环境变量 `PARATERA_API_KEY` 或密钥文件加载 API Key |
| **视觉提示神经技能** | `src/eai_so101/skills/motor_skills.py`<br>`src/eai_so101/policies/lang_act.py`<br>`src/eai_so101/policies/dataset.py`<br>`src/eai_so101/policies/visual_prompt.py` | `360×480` 三视角 + ResNet-18 + FiLM 语义槽混合语言嵌入（`408-d`）+ Transformer ACT（`d=384, enc=4, dec=6, chunk=32, replan=32`）；品红准星直接渲染于前视图；支持 `--dir-boosts` 目录类别均衡采样 |
| **任务环境与评测** | `src/eai_so101/envs/tasks.py`<br>`src/eai_so101/envs/longsort.py`<br>`src/eai_so101/envs/membench.py` | Track 1 基础任务（`Lift / Stack / Sort`）、长时程 OOD 双臂任务（`LongSort L1–L3` + `Drop-Recovery`）、5 维度情景记忆基准（`SO101-MemBench M1–M5`） |
| **真机 30 Hz 部署接口** | `src/eai_so101/policies/eval_interface.py`<br>`scripts/train_real_act.py` | `DeployableSO101Policy` + `RealACTPolicyRunner` 统一封装 30 Hz 真机 `lift / stack / sort` 自动路由、LeRobot 扁平键与课程嵌套键双兼容、5 类保标签数据增强及可选 ACT 时间集成（`temporal_ensemble`） |

---

## 2. 自研长时程与记忆基准任务设置（`LongSort` & `SO101-MemBench`）

所有仿真环境均基于 SAPIEN 3.0.3 / PhysX（`20 Hz` 控制频率，`640×480` 前视图 + 双腕部图 + `12-DoF` 关节状态），共享三区工作台布局（桌面 $z=0$，$x \in [0.16, 0.34]\text{ m}$；**Right Zone** $y \in [-0.23, -0.08]\text{ m}$ 位于前视图左侧，**Middle Zone** $y \in [-0.06, +0.06]\text{ m}$ 位于中央，**Left Zone** $y \in [+0.08, +0.23]\text{ m}$ 位于右侧；所有标准方块为 `3.0 cm` 彩色正方体）。

### A. `LongSort`（长时程 OOD 双臂指令与堆叠基准，`src/eai_so101/envs/longsort.py`）

| 任务子集 | 初始状态示例 | 初始物体与重置分布 | 训练 / OOD 映射划分与指令示例 | 步数上限（标准 / `2.0×`） | 严格成功判定条件 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`LongSort L1`** | ![L1](figures/init_l1.png) | 红、绿 2 块生成于中区（间距 `>= 5.5 cm`，`yaw ∈ [-45°, +45°]`） | `train` 随机标准/互换；`ood` 强制反常规映射（`red → left, green → right`） | `440` | 两块均落入指定区、$z \le 2.1\text{ cm}$、线速度 `< 2.5 cm/s`、夹爪净距 `> 3.2 cm`，且连续稳定 **`10` 步** |
| **`LongSort L2-OOD`** | ![L2](figures/init_l2.png) | 红/绿/蓝/黄 4 块生成于中区 `2×2` 抖动网格（`(0.208/0.288, ±0.038) ± 0.8 cm`） | `train` 含 4 种 `2+2` 分组；`ood` 为未见过的 2 种分组（如 `red+yellow → left, green+blue → right`） | `950 / 1200` | 全部 4 块均在目标区内、高度/速度/夹爪净距达标，且连续稳定 **`10` 步**（8 步长时程） |
| **`LongSort L3-OOD`** | ![L3](figures/init_l3.png) | 红/绿/蓝/黄 4 块生成于中区 `2×2` 抖动网格（`yaw ∈ [-0.22, +0.22]`） | `train` 含 6 组双区有序堆叠对；`ood` 为未见过的 4 组有序堆叠对（如 `左区红压黄，右区绿压蓝`） | `1350 / 1800` | 双区底块稳落目标区，双区顶块均满足水平偏差 $\Delta xy \le 1.6\text{ cm}$、高度差 $|\Delta z - 3.0\text{ cm}| \le 0.8\text{ cm}$、速度 `< 2.5 cm/s`、夹爪脱离，连续稳定 **`10` 步** |
| **`Drop-Recovery L1`** | ![Drop](figures/init_l1.png) | 封装 `LongSort L1`；首次抓取抬升至 $z > 7.5\text{ cm}$（且 `t >= 35`）时触发扰动 | 强制覆盖活跃夹爪大张（`0.85 rad`）持续 **`6` 步**，人为制造空中掉落 | `650` | 闭环检测到掉落、重新定位重抓并完成分拣，连续稳定 **`10` 步** |

### B. `SO101-MemBench`（5 维度多模态情景记忆基准，`src/eai_so101/envs/membench.py`）

> 凡含开局视觉线索阶段（`t < cue_steps`）的任务，环境自动将双臂保持在 `ARM_HOME_QPOS` 以保证观测无遮挡（`info["cue_active"]=True`）。

| 任务套件 | 初始状态示例 | 记忆维度与 `cue_steps` | 初始布局、时序线索与交互规则 | 步数上限（标准 / `2.0×`） | 严格成功判定条件 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`M1_FlashCueSort`** | ![M1](figures/init_m1.png) | 瞬态规则记忆<br>（`cue_steps = 30`） | 4 块全随机偏航（`±45°`）置于中区；从 6 种平衡 `2+2` 配色中随机抽取一种，在 `t=0..29` 于左区（`y=0.145/0.215`）与右区（`y=-0.145/-0.215`）各闪现两块 `4.4×4.4 cm` 彩色色垫，**`t=30` 消失** | `950 / 1350` | `t >= 30` 后全部 4 块分拣至与其消失色垫完全一致的左/右区域 |
| **`M2_HiddenCupRetrieve`** | ![M2](figures/init_m2.png)<br>`左: t=0 展示 / 右: t=125 盖杯后` | 遮挡物体持久性与连续移位追踪<br>（`cue_steps = 124`） | 红/绿/蓝 3 块置于三槽（`y = -0.155 / 0.0 / +0.155`）：`t=0..19` 敞开展示；`t=20..40` 3 个完全相同的深灰空心方杯（`5.2×5.2×4.2 cm` + `h=5.3 cm` 顶把手）弧线扣下；`t=41..46` 静置；`t=47..80` 与 `t=87..120` 执行两次反向半圆弧平滑换位（`x` 弧幅 `5.5 cm`，中停 `t=81..86`）；`t >= 124` 后三杯为完全相同的动态刚体 | `420 / 420` | 准确掀起藏有指令指定颜色方块的目标灰杯（杯体抬升 $z_{\text{cup}} > 5.0\text{ cm}$ 或杯-块水平分离 `> 6.0 cm`） |
| **`M3_OccludedReturn`** | ![M3](figures/init_m3.png) | 无标记原始坐标空间记忆<br>（`cue_steps = 0`） | 红、绿 2 块以随机位置和偏航（间距 `>= 6.2 cm`，`±45°`）置于中区，地面为纯白无标记桌面；指令要求先清空整个中区（`red → right, green → left`），再将红块精确送回 `t=0` 原始位置 | `950 / 1150` | 必须先触发 `cleared_once`（红入右区且绿入左区），随后红块回到 `red_init_xy` 的 `3.8 cm` 误差内（$z < 2.8\text{ cm}$）且绿块仍在左区 |
| **`M4_CountAndStop`** | ![M4](figures/init_m4.png) | 情景计数与精准终止<br>（`cue_steps = 0`） | 红块置于中区 + 蓝块干扰物置于左区；随机指定目标次数 $N \in \{2, 3\}$，要求沿 `middle → right → middle → right` 往返恰达 $N$ 次入右区后立即停止 | `1250 / 1500` | 每次计次须满足红块落地（$z < 2.5\text{ cm}$）且右爪张开（`> 0.35 rad`）；终态须满足 `right_visits == N`、`overcounted == False`，且在右区稳定停留 `>= 18` 步 |
| **`M5_SimonSaysSequence`** | ![M5](figures/init_m5.png) | 严格时序工作记忆<br>（`cue_steps = 75`） | 4 块全随机偏航（`±45°`）置于中区；随机抽取 3 色目标序列，在 `t=11..28`、`t=34..51`、`t=57..74` 三个窗口依次在对应方块上亮起黄白底框 + 垂直白色信标柱，随后熄灭 | `950 / 1100` | 将该 3 块按**严格高亮先后顺序**移入左/右外区落地（$z < 2.5\text{ cm}$）；越序移出立刻置 `order_violated = True` 判负 |

---

## 3. 最终交付数据集与模型权重清单

### A. 仿真视觉提示技能数据集（20 Hz，URDF 弧度制 `[-1.9, +1.9]`）

| 数据集目录 | 条数 | 覆盖物理维度与设计目的 |
| :--- | :---: | :--- |
| `longsort_l1_train` / `l2_train` / `l3_train` | 80 / 100 / 100 | 基础单臂抓取、双臂分拣与双区标准中心堆叠 |
| `data/sim_trajectories_coverage/skill_coverage` | 360 | 边缘工作区（144）+ 跨中线抓取（144）+ 双臂接力（72），3D→2D 投影误差 `< 2 px` |
| `data/sim_trajectories_v3/any_start_skills` | 240 | 抓取失误恢复（96）+ 任意空中起点（96）+ 空中放置恢复（48），支持状态无关就地重试 |
| `data/sim_trajectories_v4/multi_height_pick` | 160 | 2/3 层堆叠顶块（64）+ 3D 空心灰杯顶把手（56）+ 变高度基座（40），覆盖 $z \in [1.6, 7.6\text{ cm}]$ |
| `data/sim_trajectories_v5/full_yaw_pick` | 180 | 全平面朝向 `yaw ∈ [-π/4, +π/4]` 抓取：全中区拥挤（96）+ 外区边缘（48）+ 跨中线（36），含 40% 空中起点 |

### B. 最终交付模型权重（NVIDIA H20 训练）

| 权重路径 | 角色与训练数据 | 架构与配置 | 离线指标 / 推理速度 |
| :--- | :--- | :--- | :--- |
| `outputs/runs/act_{lift,stack,sort}/best.pt` | Track 1 基础单任务（各 120 eps） | ACT（6/12-DoF，`< 260 MB` VRAM） | `< 0.85 ms/step`（>1,100 Hz） |
| `outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt` | **统一 `PickSkill`**（1,220 eps，类别均衡 `multi_height=3.0×, full_yaw=1.5×`） | `360×480, d384, enc=4/dec=6, chunk=32` | `l1 = 0.0176` |
| `outputs/runs/vp_moe_place_v3_360x480_d384/best.pt` | **统一 `PlaceSkill`**（880 eps，全工作空间 + 任意起点） | `360×480, d384, enc=4/dec=6, chunk=32` | `l1 = 0.0224` |
| `outputs/runs/real_act_{lift,stack,sort}_aug_360x480_d384/best.pt` | **真机 30 Hz 部署模型**（官方 50/100/100 eps，5 类保标签增强） | 6/12-DoF, 2/3-cam, `chunk=45` | 留出集 `h16 MAE = 1.6%–2.1%`，H20 实测 **`82–90 Hz`** |

---

## 4. 最终系统 vs. 受控 Baseline 全面对比结果

### A. 官方 Track 1 基础基准（50 留出 Seeds）

| 任务 | 方法 | DoF | 评测局数 | 成功率 | 平均步数 | 单步延迟 | 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lift** | **ACT（Ours）** | 6-DoF | 50 | **`49 / 50 (98.0%)`** | `72.2` | **`0.820 ms`** | **`163.3 MB`** |
| Lift | SmolVLA（450M 微调） | 12-DoF | 15 | `3 / 15 (20.0%)` | — | `16.802 ms` | `1554.1 MB` |
| **Stack** | **ACT（Ours）** | 6-DoF | 50 | **`41 / 50 (82.0%)`** | `158.2` | **`0.729 ms`** | **`163.3 MB`** |
| Stack | SmolVLA（450M 微调） | 12-DoF | 15 | `0 / 15 (0.0%)` | — | `17.275 ms` | `1554.1 MB` |
| **Sort** | **ACT v2（Ours）** | 12-DoF | 50 | **`29 / 50 (58.0%)`** | `311.8` | **`0.511 ms`** | **`256.3 MB`** |
| Sort | SmolVLA（450M 微调） | 12-DoF | 15 | `0 / 15 (0.0%)` | — | `17.574 ms` | `1554.1 MB` |

### B. 长时程 OOD 双臂操控：`LongSort` 完整 Baseline 对照阶梯（同容量 `360×480 d384`，实时 `GLM-4.5V`）

| 级别 | 方法 | `LongSort L2-OOD` | `LongSort L3-OOD` | 关键指标与说明 |
| :---: | :--- | :---: | :---: | :--- |
| **B1** | **端到端 `Flat LangACT`**（纯 BC 端到端策略） | `0 / 10 (0.0%)`<br>`CI [0.0%, 27.8%]` | `0 / 10 (0.0%)`<br>`CI [0.0%, 27.8%]` | 同容量端到端 BC 在 OOD 双臂组合指令上 10 seeds 全部未通过 |
| **B2a** | **分层 VLM + 单体纯语言 `LangACT`** | `0 / 5 (0.0%)` | `0 / 3 (0.0%)` | `L2` 均仅完成 `1.6/8` 子任务（`33.0` 次调用）；`L3` 均 `2.3/8`（`46.3` 次） |
| **B2b** | **分层 VLM + 纯语言 `MoE`**（拆开 Pick/Place） | `1 / 5 (20.0%)` | `0 / 3 (0.0%)` | 拆开 MoE 解锁 1 局 `L2`（`788` 步） |
| **Ours** | **统一 `EmbodiedSkillAgent`（`vp_moe_pick_v5b + vp_moe_place_v3`）** | **`8 / 10 (80.0%)`**<br>`CI [49.0%, 94.3%]` | **标准上限 `4 / 10 (40.0%)`**<br>**`2.0×` 合理上限 `5 / 10 (50.0%)`**<br>`CI [23.7%, 76.3%]` | `L2` 胜局均值仅 **`640.9` 步**（快于脚本专家 `656` 步），全 10 局均仅 **`13.9` 次 VLM 调用**；`L3` 达 `50%` |
| **Oracle** | **特权 3D 脚本专家**（上界参考） | `30 / 30 (100.0%)` (`~656` 步) | `30 / 30 (100.0%)` | 视觉闭环智能体在 `L2-OOD` 胜局速度反超特权专家 |

- **补充鲁棒性评测**：`Drop-Recovery L1`（空中强制松爪掉落扰动恢复）：**`2 / 5 (40.0%)`**；`Targeted Skills`（边缘自由点位 + 跨中线抓取）：**`4 / 4 (100.0%)`**。

### C. 多模态情景记忆：`SO101-MemBench` 50 局 10-Seed 统一评测 vs. 无记忆基线

统一由单一权重 `vp_moe_pick_v5b + vp_moe_place_v3` 完成，并在同一条闭环轨迹上同时报告标准步数上限与按期望完成时间推导的 `2.0×` 合理预算（$T_{\text{budget}} = T_{\text{obs}} + 2.0 \times T_{\text{nom}}$，折合 `21–75 s`）：

| 任务套件 (`n=10`) | 考察记忆维度 | **Ours @ 标准上限** | **Ours @ `2.0×` 合理上限** | 95% Wilson CI (`2.0×`) | 无记忆 / 随机基线 | 关键精度与效率亮点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1_FlashCueSort`** (`950 / 1350`) | 瞬态规则记忆 | **`6 / 10 (60.0%)`** | **`7 / 10 (70.0%)`** | `[39.7%, 89.2%]` | `1 / 5 (20.0%)` (`[3.6%, 62.4%]`) | 闪现规则记忆 **`10/10 (100%)`**；顺畅局 `655–663` 步 / `12` 次调用 |
| **`M2_HiddenCupRetrieve`** (`420`) | 遮挡物体持久性 + 连续移位追踪 | **`9 / 10 (90.0%)`** | **`9 / 10 (90.0%)`** | **`[59.6%, 98.2%]`** | `33.3%`（随机） | 遮挡多目标追踪实时准确率 **`10/10 (100%)`**；9 局胜局均值 `251.4` 步（最快 `213` 步一次揭杯） |
| **`M3_OccludedReturn`** (`950 / 1150`) | 无标记原始坐标空间记忆 | **`7 / 10 (70.0%)`** | **`10 / 10 (100.0%)`** | **`[72.2%, 100.0%]`** | — | **全部 10/10 精确回放**：误差**最小 `0.2 mm`、中位 `8.4 mm`、均值 `11.2 mm`**（远优于 `38 mm` 阈值） |
| **`M4_CountAndStop`** (`1250 / 1500`) | 情景计数与精准终止 | **`8 / 10 (80.0%)`** | **`9 / 10 (90.0%)`** | **`[59.6%, 98.2%]`** | — | $N \in \{2, 3\}$ 精准计数停止；$N=3$ 最快 `716` 步 |
| **`M5_SimonSaysSequence`** (`950 / 1100`) | 严格时序光环顺序记忆 | **`8 / 10 (80.0%)`** | **`8 / 10 (80.0%)`** | `[49.0%, 94.3%]` | `0 / 5 (0.0%)`（`5/5` 违规） | 严格按时序完成，胜局 `509–831` 步 / `9–25` 次调用 |
| **`SO101-MemBench` 合计 (`n=50`)** | 5 维度情景记忆综合 | **`38 / 50 (76.0%)`**<br>`CI [62.6%, 85.7%]` | **`43 / 50 (86.0%)`** | **`[73.8%, 93.0%]`** | **`1 / 10 (10.0%)`**<br>`CI [1.8%, 40.4%]` (`M1+M5`) | 同任务 `M1+M5` 直接对照：**`15 / 20 (75.0%, [53.1%, 88.8%])`** vs **`1 / 10 (10.0%)`** |

> **跨全部 7 大长时程与记忆基准（`M1–M5` + `L2/L3-OOD`，`n=70`）单一统一权重合计**：标准上限 **`50 / 70 (71.4%, CI [60.0%, 80.7%])`**，`2.0×` 合理预算 **`56 / 70 (80.0%, CI [69.2%, 87.7%])`**。

### D. 真机 30 Hz 数据增强 vs. 无增强 Baseline（官方 10% 留出验证集，`h16 MAE` / 200 舵机全行程）

| 官方真机任务 | 模型 | Clean 验证 `h16 MAE` | 光照/阴影/位姿扰动 `h16 MAE` | 抗扰退化幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **`Lift`**（50 eps, 6-DoF, 2-cam） | 无增强 Baseline (`noaug`) | `3.565 (1.78%)` | `4.739 (2.37%)` | `+32.9%`（过拟合，`train_l1=0.040`） |
| **`Lift`** | **Ours 5 类保标签增强 (`aug`)** | `4.324 (2.16%)` | **`4.297 (2.15%)`**（**-9.3%**） | **`-0.6%`（近零退化）** |
| **`Sort`**（100 eps, 12-DoF, 3-cam） | 无增强 Baseline (`noaug`) | `4.160 (2.08%)` | `5.389 (2.69%)` | `+29.5%` |
| **`Sort`** | **Ours 5 类保标签增强 (`aug`)** | **`3.815 (1.91%)`** | **`3.884 (1.94%)`**（**-27.9%**） | **`+1.8%`（Clean 与扰动双优）** |
| **`Stack`**（100 eps, 6-DoF, 2-cam） | **Ours 5 类保标签增强 (`aug`)** | **`3.150 (1.58%)`** | — | `best_val_l1 = 0.3015` |
| **实时推理压测** | `RealACTPolicyRunner`（双键兼容 + TE） | — | H20 单步 **`11.1–12.2 ms`（`82–90 Hz`）** | 远低于 30 Hz 预算（`< 33.3 ms`） |

---

## 5. 代码仓库与交付配置

- **GitHub `origin/main` 最新提交**：**`016cb03`**（单元测试 `PYTHONPATH=src pytest -q tests/test_skills.py` → **`6 passed`**）。
- **最终交付配置**：
  - 仿真双臂智能体：`vp_moe_pick_v5b_360x480_d384/best.pt` + `vp_moe_place_v3_360x480_d384/best.pt`（`replan_every=32`, `free_place_mode="auto"`, `retract_on_retry="only_when_needed"`）。
  - 真机 30 Hz 部署：`DeployPolicyConfig(backend="real_act", temporal_ensemble=True, ensemble_m=0.05)` + `real_act_{lift,stack,sort}_aug_360x480_d384/best.pt`。
