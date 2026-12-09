/**
 * Architecture diagram specification (bilingual).
 *
 * One spec drives the interactive diagram (wide + tall layouts) and the static SVGs
 * exported for the README, in English and Chinese. Geometry is hand-placed on a grid so
 * every edge is orthogonal and no label collides; edit coordinates here, not in the
 * component. Keep Chinese subtitles short: CJK glyphs are full-width.
 */
import type { L10n } from '../i18n';

export type Lane = 'io' | 'cloud' | 'local' | 'hardware';
export type EdgeKind = 'data' | 'memory' | 'advance' | 'retry' | 'replan' | 'env';
export type LayoutId = 'wide' | 'tall';
export type Pt = [number, number];
export type Rect = { x: number; y: number; w: number; h: number };

export type NodeSpec = {
  id: string;
  title: L10n;
  sub: L10n;
  lane: Lane;
  stage: 0 | 1 | 2 | 3 | 4;
  /** VLM call-site numbers (1-5) shown as badges. */
  vlm?: number[];
  chips?: string[];
  rows?: { label: L10n; wideY: number }[];
  file?: string;
  symbol?: string;
  what: L10n;
  io?: { in: L10n; out: L10n };
  stats?: L10n[];
};

export type EdgeSpec = {
  id: string;
  from: string;
  to: string;
  kind: EdgeKind;
  label?: L10n;
  /** Waypoints per layout; an edge without a layout entry is not drawn there. */
  path: Partial<Record<LayoutId, Pt[]>>;
  labelAt?: Partial<Record<LayoutId, Pt>>;
};

export const REPO = 'https://github.com/CXP-2024/eai2026-so101-project';
export const fileUrl = (file: string) => `${REPO}/blob/main/${file}`;

const same = (s: string): L10n => ({ en: s, zh: s });

export const nodes: NodeSpec[] = [
  {
    id: 'obs',
    title: { en: 'Observations', zh: '观测输入' },
    sub: { en: 'instruction · front RGB · wrist RGB ×2 · joints', zh: '指令 · 前视 RGB · 腕部 RGB ×2 · 关节' },
    lane: 'io',
    stage: 0,
    rows: [
      { label: { en: 'Instruction', zh: '指令' }, wideY: 134 },
      { label: { en: 'Front RGB', zh: '前视 RGB' }, wideY: 322 },
      { label: { en: 'Wrist RGB ×2', zh: '腕部 RGB ×2' }, wideY: 432 },
      { label: { en: 'Joints 12-DoF', zh: '关节 12-DoF' }, wideY: 452 },
    ],
    what: {
      en: 'Only non-privileged inputs: a distorted 640×480 front camera calibrated to the course rig, two wrist cameras, 12-DoF joint positions and a natural-language instruction. Ground-truth cube poses exist only for offline scoring.',
      zh: '只使用非特权输入：按课程真机标定的 640×480 畸变前视相机、两个腕部相机、12 自由度关节位置和自然语言指令。方块的真值位姿只用于离线评分，不进入策略。',
    },
    io: { in: { en: 'Simulator or real SO-101 rig', zh: '仿真或 SO-101 真机' }, out: same('RGB ×3 · qpos · prompt') },
    stats: [{ en: '20 Hz sim · 30 Hz real', zh: '仿真 20 Hz · 真机 30 Hz' }, { en: 'no privileged state', zh: '无特权状态' }],
  },
  {
    id: 'cue',
    title: { en: 'Cue extraction', zh: '线索提取' },
    sub: { en: 'rules · order · xy₀', zh: '规则 · 顺序 · 初始坐标' },
    lane: 'cloud',
    stage: 1,
    vlm: [1],
    file: 'src/eai_so101/vlm/memory.py',
    symbol: 'extract_working_memory_vlm',
    what: {
      en: 'Once the opening observation settles, 1–8 time-stamped keyframes with a 0–1000 grid and motion arrows go to the VLM in a single call. It returns transient rule bindings, the highlight order and every object’s initial coordinates.',
      zh: '开局观测稳定后，把 1–8 张带时间编号、0–1000 网格和运动轨迹箭头的关键帧一次性送入 VLM，返回瞬态规则映射、高亮先后顺序以及每个物体的初始坐标。',
    },
    io: {
      in: { en: 'Keyframes + instruction', zh: '关键帧 + 指令' },
      out: same('cue_bindings · ordered_sequence · initial coords'),
    },
    stats: [{ en: '1 call per episode', zh: '每回合 1 次调用' }, same('max_tokens 1024')],
  },
  {
    id: 'kf',
    title: { en: 'Keyframe segmentation', zh: '关键帧分段' },
    sub: { en: 'ROI motion · 7×10', zh: 'ROI 运动 · 7×10' },
    lane: 'local',
    stage: 1,
    file: 'src/eai_so101/vlm/memory.py',
    symbol: 'VisualKeyframeMemory',
    what: {
      en: 'Blurs the tabletop ROI, scores frame-to-frame patch differences and commits a motion segment once the scene rests for 4 frames. Long segments are split at local minima of the smoothed velocity energy, giving one keyframe per event.',
      zh: '对桌面 ROI 做高斯平滑，按 7×10 网格计算帧间差分；场景静止满 4 帧即提交一个运动段。长运动段在平滑速度能量的局部极小值处切分，每个事件得到一张关键帧。',
    },
    io: { in: { en: 'Front RGB stream', zh: '前视 RGB 帧流' }, out: { en: 'Keyframes + 320×240 frame buffer', zh: '关键帧 + 320×240 连续帧缓存' } },
    stats: [same('step_diff ≥ 1.9'), { en: '≤ 155 observation steps', zh: '最多观测 155 步' }],
  },
  {
    id: 'mot',
    title: { en: 'Occlusion-aware MOT', zh: '遮挡多目标追踪' },
    sub: { en: '3-frame diff · Hungarian', zh: '三帧差分 · 匈牙利匹配' },
    lane: 'local',
    stage: 1,
    file: 'src/eai_so101/vlm/memory.py',
    symbol: 'track_objects_mot',
    what: {
      en: 'Tracks identical moving objects, such as swapped cups, with three-frame differencing, constant-velocity prediction and a global 1-to-1 Hungarian assignment. Mutually occluding tracks coast symmetrically and re-lock after they separate.',
      zh: '用三帧差分、恒速预测和全局 1 对 1 匈牙利分配追踪外观相同的移动物体（例如被交换的杯子）。两条轨迹互相遮挡时对称惯性滑行，分离后重新锁定。',
    },
    io: { in: { en: 't = 0 coords + frame buffer', zh: 't = 0 坐标 + 连续帧缓存' }, out: { en: 'Final 2D positions → WorkingMemory', zh: '最终 2D 位置 → 工作记忆' } },
    stats: [{ en: 'M2 tracking 10 / 10', zh: 'M2 追踪 10 / 10' }, { en: 'CPU only', zh: '仅用 CPU' }],
  },
  {
    id: 'plan',
    title: { en: 'Task planner', zh: '任务规划' },
    sub: { en: 'JSON subgoals', zh: 'JSON 子目标' },
    lane: 'cloud',
    stage: 2,
    vlm: [2],
    file: 'src/eai_so101/vlm/planner.py',
    symbol: 'VLMPlanner.plan / replan',
    what: {
      en: 'Turns the instruction, memory context and a zone-labelled front view into an ordered list of SubgoalStep(arm, skill, object, zone, slot). Every pick is followed by a same-arm place; explicit transfer chains are expanded step by step.',
      zh: '根据指令、工作记忆和带区域标签的前视图，生成有序的 SubgoalStep(arm, skill, object, zone, slot) 序列。每个 pick 后紧跟同臂的 place，显式转移链逐步展开。',
    },
    io: { in: { en: 'Front view + instruction + memory', zh: '前视图 + 指令 + 工作记忆' }, out: same('steps[ ] JSON') },
    stats: [same('temperature 0'), same('max_tokens 1500')],
  },
  {
    id: 'ground',
    title: { en: 'Zone grounding', zh: '区域裁剪定位' },
    sub: { en: '1.8× zone crop', zh: '1.8× 区域裁剪' },
    lane: 'cloud',
    stage: 2,
    vlm: [3, 4],
    file: 'src/eai_so101/vlm/skill_agent.py',
    symbol: '_ground_in_zone_crop · _ground_free_place_vlm',
    what: {
      en: 'Crops the target’s zone from the raw 640×480 view, upsamples it 1.8× under a 0–1000 grid and asks for a tight box, which shrinks the search space and avoids cross-zone confusions. For placing, it picks a collision-free spot when the default slot is occupied.',
      zh: '在原始 640×480 前视图上裁出目标所在区域，放大 1.8× 并叠加 0–1000 网格，让 VLM 输出紧致包围框，缩小搜索范围、避免跨区误检。放置时如果默认槽位被占，则选择一个无碰撞的空位。',
    },
    io: { in: { en: 'Zone crop + target description', zh: '区域裁剪图 + 目标描述' }, out: { en: 'Coarse (cx, cy) or free point', zh: '粗坐标 (cx, cy) 或空位点' } },
    stats: [{ en: '❸ per subgoal or retry', zh: '❸ 每个子目标或重试时' }, { en: '❹ only if slot occupied', zh: '❹ 仅在槽位被占时' }],
  },
  {
    id: 'refine',
    title: { en: 'Local refine', zh: '局部精修' },
    sub: same('±72 px HSV · 2.5×'),
    lane: 'local',
    stage: 2,
    file: 'src/eai_so101/vlm/skill_agent.py',
    symbol: '_refine_target_local',
    what: {
      en: 'Polishes the coarse point to within 2–3 px. Coloured cubes use an HSV centroid inside a ±72 px window (about 0.3 ms); non-coloured targets such as cup handles fall back to a 2.5× zoomed grounding query.',
      zh: '把粗坐标精修到 2–3 px 以内。彩色方块在 ±72 px 窗口内取 HSV 质心（约 0.3 ms）；灰杯把手等非彩色目标改用 2.5× 局部放大后再让 VLM 定位。',
    },
    io: { in: { en: 'Coarse (cx, cy)', zh: '粗坐标 (cx, cy)' }, out: same('target_xy') },
    stats: [{ en: '< 2–3 px error', zh: '误差 < 2–3 px' }, { en: '0.3 ms HSV path', zh: 'HSV 路径 0.3 ms' }],
  },
  {
    id: 'seq',
    title: { en: 'Sequence repair', zh: '动作序列合理化' },
    sub: { en: 'reach · grip checks', zh: '可达性 · 夹爪检查' },
    lane: 'local',
    stage: 3,
    file: 'src/eai_so101/vlm/skill_agent.py',
    symbol: 'EmbodiedSkillAgent',
    what: {
      en: 'Before each dispatch, the plan is checked against physical limits. It inserts a pick when the gripper is empty, and a two-arm hand-off through the middle zone when the target is outside the active arm’s reach.',
      zh: '每次派发技能前，按物理约束检查计划：夹爪为空时补插 pick；目标超出当前臂可达范围时，自动插入经由中区的双臂接力。',
    },
    io: { in: { en: 'Next SubgoalStep + gripper state', zh: '下一个 SubgoalStep + 夹爪状态' }, out: { en: 'Feasible step sequence', zh: '可执行的动作序列' } },
    stats: [{ en: 'left arm nx ≥ 0.405', zh: '左臂 nx ≥ 0.405' }, { en: 'right arm nx ≤ 0.655', zh: '右臂 nx ≤ 0.655' }],
  },
  {
    id: 'reticle',
    title: { en: 'Visual prompt', zh: '视觉提示' },
    sub: { en: 'magenta reticle', zh: '品红目标准星' },
    lane: 'local',
    stage: 3,
    file: 'src/eai_so101/policies/visual_prompt.py',
    what: {
      en: 'Renders target_xy as a high-contrast magenta crosshair and ring directly onto the front camera image. The spatial goal reaches the policy as pixels, not words, which is what lets one set of weights generalise to unseen compositions.',
      zh: '把 target_xy 画成高对比度的品红十字加圆环，直接叠加在前视相机图像上。空间目标以像素而非文字的形式交给策略，这正是同一套权重能泛化到未见组合的关键。',
    },
    io: { in: same('target_xy'), out: { en: 'Prompted front view', zh: '带准星的前视图' } },
    stats: [same('RGB (255, 0, 255)'), { en: '±5 px jitter in training', zh: '训练时 ±5 px 抖动' }],
  },
  {
    id: 'skill',
    title: { en: 'Skill policy · ACT', zh: '技能策略 · ACT' },
    sub: { en: '3 views · qpos · language', zh: '三视角 · 关节 · 语言' },
    lane: 'local',
    stage: 3,
    chips: ['Pick', 'Place', 'Retract'],
    file: 'src/eai_so101/skills/motor_skills.py',
    symbol: 'PickSkill · PlaceSkill · RetractSkill',
    what: {
      en: 'Two experts, PickSkill (vp_moe_pick_v5b) and PlaceSkill (vp_moe_place_v3), read the prompted front view, both wrist views, joint state and a hybrid language embedding (384-d BGE + 24-d slot code via FiLM). They emit 32-step chunks of joint targets. Retract homes an arm with a 14-step cosine ramp.',
      zh: 'PickSkill（vp_moe_pick_v5b）和 PlaceSkill（vp_moe_place_v3）两个专家读取带准星的前视图、双腕部视图、关节状态和混合语言嵌入（384 维 BGE + 24 维语义槽，经 FiLM 注入），每次输出 32 步的目标关节角。Retract 用 14 步余弦插值把手臂平滑回零。',
    },
    io: {
      in: { en: '3 × 360×480 RGB · 12-DoF qpos · subtask', zh: '3 × 360×480 RGB · 12 自由度关节 · 子任务' },
      out: { en: '12-DoF joint targets at 20 Hz', zh: '20 Hz 的 12 自由度目标关节角' },
    },
    stats: [same('d_model 384 · enc 4 / dec 6'), same('chunk 32 · replan every 32')],
  },
  {
    id: 'robot',
    title: { en: 'SO-101 arms', zh: 'SO-101 双臂' },
    sub: { en: '20 Hz sim · 30 Hz real', zh: '仿真 20 Hz · 真机 30 Hz' },
    lane: 'hardware',
    stage: 3,
    file: 'src/eai_so101/policies/eval_interface.py',
    symbol: 'DeployableSO101Policy',
    what: {
      en: 'Two 6-DoF SO-101 arms in a SAPIEN 3 / PhysX scene matched to the course rig. The same DeployableSO101Policy interface (reset / get_action / get_actions) serves the course’s dummy_eval.py on the real robot.',
      zh: 'SAPIEN 3 / PhysX 场景中的两台 6 自由度 SO-101，布局与课程真机一致。同一个 DeployableSO101Policy 接口（reset / get_action / get_actions）可直接对接真机上的课程 dummy_eval.py。',
    },
    io: { in: { en: 'Joint targets', zh: '目标关节角' }, out: { en: 'Next observation', zh: '下一帧观测' } },
    stats: [{ en: '240 Hz physics', zh: '物理步频 240 Hz' }, { en: 'target: RTX 4070 8 GB', zh: '部署目标：RTX 4070 8 GB' }],
  },
  {
    id: 'monitor',
    title: { en: 'Edge-event monitor', zh: '边沿事件检测' },
    sub: { en: 'gripper edges · timeout', zh: '夹爪边沿 · 超时' },
    lane: 'local',
    stage: 4,
    file: 'src/eai_so101/vlm/monitor.py',
    symbol: 'EventTriggeredMonitor',
    what: {
      en: 'Watches proprioception instead of polling the VLM. A gripper close-then-lift, an open-then-retreat, a settled arm or a timeout triggers exactly one verification.',
      zh: '监听本体感受，而不是定时轮询 VLM。夹爪闭合后抬升、张开后回撤、手臂静止或超时，任一事件只触发一次校验。',
    },
    io: { in: { en: 'Active-arm joints + gripper angle', zh: '活跃臂关节 + 夹爪角度' }, out: { en: 'Trigger event', zh: '触发事件' } },
    stats: [{ en: 'close ≤ 0.33 rad after ≥ 0.40', zh: '由 ≥ 0.40 闭合到 ≤ 0.33 rad' }, { en: 'timeout 95 / 125 steps', zh: '超时 95 / 125 步' }],
  },
  {
    id: 'verifier',
    title: { en: 'Subgoal verifier', zh: 'VLM 状态校验' },
    sub: { en: 'verdict + failure', zh: '判定 + 失败类型' },
    lane: 'cloud',
    stage: 4,
    vlm: [5],
    file: 'src/eai_so101/vlm/verifier.py',
    symbol: 'VLMVerifier.verify',
    what: {
      en: 'Checks the subgoal’s expected state from the last two front frames, the active wrist view and a gripper-angle summary. On the verdict, the monitor advances, retries in place (up to 2 times), or retracts and re-plans.',
      zh: '根据最近两帧前视图、活跃臂腕部图和夹爪角度摘要，判断子目标是否达到预期状态。监控器据此推进、就地重试（最多 2 次），或回零后重规划。',
    },
    io: {
      in: { en: '2 front frames + wrist view + gripper summary', zh: '2 帧前视图 + 腕部图 + 夹爪摘要' },
      out: same('{ satisfied, confidence, failure_mode }'),
    },
    stats: [same('max_tokens 220'), { en: '≈ 13.9 VLM calls / L2 episode', zh: '每个 L2 回合约 13.9 次 VLM 调用' }],
  },
];

export const memoryBus = {
  id: 'bus',
  title: { en: 'WorkingMemory', zh: '工作记忆' } as L10n,
  sub: { en: 'shared state · object coords · rule bindings · order · event log', zh: '共享状态 · 物体坐标 · 规则映射 · 顺序 · 事件日志' } as L10n,
  label: { en: 'WORKING MEMORY · coords · rules · order · event log', zh: '工作记忆 WorkingMemory · 坐标 · 规则 · 顺序 · 事件日志' } as L10n,
  short: { en: 'WORKING MEMORY', zh: '工作记忆' } as L10n,
  file: 'src/eai_so101/vlm/memory.py',
  what: {
    en: 'The shared state every stage reads and writes: object coordinates, transient rule bindings, the required order and the event log of completed steps. Writing an advance here is what lets the agent count, recall and re-plan.',
    zh: '各阶段共同读写的状态：物体坐标、瞬态规则映射、要求的顺序，以及已完成步骤的事件日志。每次推进都写入这里，智能体才能计数、回忆和重规划。',
  } as L10n,
};

export const edges: EdgeSpec[] = [
  { id: 'obs-cue', from: 'obs', to: 'cue', kind: 'data', path: { wide: [[144, 134], [168, 134]], tall: [[300, 92], [300, 140]] } },
  { id: 'obs-kf', from: 'obs', to: 'kf', kind: 'data', path: { wide: [[144, 322], [168, 322]], tall: [[106, 92], [106, 140]] } },
  {
    id: 'obs-skill',
    from: 'obs',
    to: 'skill',
    kind: 'data',
    label: { en: 'wrist RGB · joints', zh: '腕部 RGB · 关节' },
    path: { wide: [[144, 452], [724, 452]] },
    labelAt: { wide: [292, 452] },
  },
  { id: 'kf-cue', from: 'kf', to: 'cue', kind: 'data', path: { wide: [[228, 292], [228, 168]], tall: [[196, 168], [228, 168]] } },
  { id: 'kf-mot', from: 'kf', to: 'mot', kind: 'data', path: { wide: [[268, 352], [268, 384]], tall: [[106, 196], [106, 212]] } },
  { id: 'cue-bus', from: 'cue', to: 'bus', kind: 'memory', path: { wide: [[308, 168], [308, 212]], tall: [[228, 186], [220, 186]] } },
  { id: 'mot-bus', from: 'mot', to: 'bus', kind: 'memory', path: { wide: [[368, 414], [384, 414], [384, 244]], tall: [[196, 240], [204, 240]] } },
  { id: 'bus-plan', from: 'bus', to: 'plan', kind: 'memory', path: { wide: [[462, 212], [462, 168]], tall: [[220, 346], [228, 346]] } },
  { id: 'plan-ground', from: 'plan', to: 'ground', kind: 'data', path: { wide: [[532, 134], [552, 134]], tall: [[300, 376], [300, 392]] } },
  { id: 'ground-refine', from: 'ground', to: 'refine', kind: 'data', path: { wide: [[626, 168], [626, 292]], tall: [[228, 422], [196, 422]] } },
  { id: 'refine-seq', from: 'refine', to: 'seq', kind: 'data', path: { wide: [[700, 322], [724, 322]], tall: [[106, 448], [106, 496]] } },
  { id: 'seq-reticle', from: 'seq', to: 'reticle', kind: 'data', path: { wide: [[874, 322], [892, 322]], tall: [[106, 552], [106, 568]] } },
  { id: 'reticle-skill', from: 'reticle', to: 'skill', kind: 'data', path: { wide: [[972, 352], [972, 384]], tall: [[106, 624], [106, 640]] } },
  { id: 'skill-robot', from: 'skill', to: 'robot', kind: 'data', path: { wide: [[1052, 422], [1076, 422]], tall: [[106, 724], [106, 760]] } },
  { id: 'robot-monitor', from: 'robot', to: 'monitor', kind: 'data', path: { wide: [[1166, 384], [1166, 352]], tall: [[106, 816], [106, 848]] } },
  { id: 'monitor-verifier', from: 'monitor', to: 'verifier', kind: 'data', path: { wide: [[1140, 292], [1140, 168]], tall: [[196, 872], [228, 872]] } },
  { id: 'verifier-bus', from: 'verifier', to: 'bus', kind: 'memory', path: { wide: [[1204, 168], [1204, 212]], tall: [[228, 896], [220, 896]] } },
  {
    id: 'advance',
    from: 'verifier',
    to: 'ground',
    kind: 'advance',
    label: { en: 'advance · next subgoal', zh: '推进 · 下一个子目标' },
    path: {
      wide: [[1166, 100], [1166, 52], [676, 52], [676, 100]],
      tall: [[372, 862], [380, 862], [380, 410], [372, 410]],
    },
    labelAt: { wide: [920, 52] },
  },
  {
    id: 'retry',
    from: 'verifier',
    to: 'ground',
    kind: 'retry',
    label: { en: 'retry ≤ 2 · re-ground in place', zh: '重试 ≤ 2 · 就地重新定位' },
    path: { wide: [[1076, 146], [700, 146]], tall: [[372, 878], [388, 878], [388, 434], [372, 434]] },
    labelAt: { wide: [888, 146] },
  },
  {
    id: 'replan',
    from: 'verifier',
    to: 'plan',
    kind: 'replan',
    label: { en: 'replan · Retract → planner', zh: '重规划 · 回零 → 规划器' },
    path: {
      wide: [[1256, 134], [1272, 134], [1272, 604], [500, 604], [500, 168]],
      tall: [[372, 894], [396, 894], [396, 346], [372, 346]],
    },
    labelAt: { wide: [886, 604] },
  },
  {
    id: 'env',
    from: 'robot',
    to: 'obs',
    kind: 'env',
    label: { en: 'next observation · 20 Hz', zh: '下一帧观测 · 20 Hz' },
    path: {
      wide: [[1166, 460], [1166, 572], [84, 572], [84, 476]],
      tall: [[16, 788], [6, 788], [6, 64], [16, 64]],
    },
    labelAt: { wide: [620, 572] },
  },
];

type LayoutSpec = {
  viewBox: [number, number];
  nodes: Record<string, Rect>;
  bus: Rect;
  stages: { label: L10n; x: number; y: number; anchor: 'middle' | 'start' }[];
  lanes?: { id: 'cloud' | 'local'; label: L10n; rect: Rect; labelAt: Pt }[];
  busLabelAt?: Pt;
};

export const layouts: Record<LayoutId, LayoutSpec> = {
  wide: {
    viewBox: [1290, 620],
    nodes: {
      obs: { x: 24, y: 72, w: 120, h: 404 },
      cue: { x: 168, y: 100, w: 200, h: 68 },
      kf: { x: 168, y: 292, w: 200, h: 60 },
      mot: { x: 168, y: 384, w: 200, h: 60 },
      plan: { x: 392, y: 100, w: 140, h: 68 },
      ground: { x: 552, y: 100, w: 148, h: 68 },
      refine: { x: 552, y: 292, w: 148, h: 60 },
      seq: { x: 724, y: 292, w: 150, h: 60 },
      reticle: { x: 892, y: 292, w: 160, h: 60 },
      skill: { x: 724, y: 384, w: 328, h: 76 },
      robot: { x: 1076, y: 384, w: 180, h: 76 },
      monitor: { x: 1076, y: 292, w: 180, h: 60 },
      verifier: { x: 1076, y: 100, w: 180, h: 68 },
    },
    bus: { x: 160, y: 212, w: 1104, h: 32 },
    busLabelAt: [736, 228],
    stages: [
      { label: { en: 'INPUTS', zh: '输入' }, x: 84, y: 28, anchor: 'middle' },
      { label: { en: '① MEMORY', zh: '① 记忆初始化' }, x: 268, y: 28, anchor: 'middle' },
      { label: { en: '② PLAN & GROUND', zh: '② VLM 规划与定位' }, x: 546, y: 28, anchor: 'middle' },
      { label: { en: '③ ACT', zh: '③ 视觉提示电机技能' }, x: 888, y: 28, anchor: 'middle' },
      { label: { en: '④ VERIFY & RECOVER', zh: '④ 闭环监控与恢复' }, x: 1166, y: 28, anchor: 'middle' },
    ],
    lanes: [
      { id: 'cloud', label: { en: 'CLOUD · GLM-4.5V', zh: '云端 · GLM-4.5V' }, rect: { x: 160, y: 72, w: 1104, h: 124 }, labelAt: [172, 90] },
      { id: 'local', label: { en: 'LOCAL · RTX 4070 8 GB', zh: '本地 · RTX 4070 8 GB' }, rect: { x: 160, y: 260, w: 1104, h: 216 }, labelAt: [172, 469] },
    ],
  },
  tall: {
    viewBox: [400, 930],
    nodes: {
      obs: { x: 16, y: 36, w: 356, h: 56 },
      cue: { x: 228, y: 140, w: 144, h: 60 },
      kf: { x: 16, y: 140, w: 180, h: 56 },
      mot: { x: 16, y: 212, w: 180, h: 56 },
      plan: { x: 228, y: 316, w: 144, h: 60 },
      ground: { x: 228, y: 392, w: 144, h: 60 },
      refine: { x: 16, y: 392, w: 180, h: 56 },
      seq: { x: 16, y: 496, w: 180, h: 56 },
      reticle: { x: 16, y: 568, w: 180, h: 56 },
      skill: { x: 16, y: 640, w: 180, h: 84 },
      robot: { x: 16, y: 760, w: 180, h: 56 },
      monitor: { x: 16, y: 848, w: 180, h: 56 },
      verifier: { x: 228, y: 848, w: 144, h: 60 },
    },
    bus: { x: 204, y: 120, w: 16, h: 790 },
    stages: [
      { label: { en: '① MEMORY', zh: '① 记忆初始化' }, x: 16, y: 128, anchor: 'start' },
      { label: { en: '② PLAN & GROUND', zh: '② 规划与定位' }, x: 16, y: 304, anchor: 'start' },
      { label: { en: '③ ACT', zh: '③ 技能执行' }, x: 16, y: 484, anchor: 'start' },
      { label: { en: '④ VERIFY', zh: '④ 校验' }, x: 16, y: 840, anchor: 'start' },
    ],
  },
};

/* ------------------------------------------------------------------ */
/* Playback scenarios: illustrative traces using the documented formats */
/* ------------------------------------------------------------------ */

export type TraceStep = { edge: string; log: L10n; tone?: 'cloud' | 'ok' | 'warn' | 'bad' };
export type Scenario = { id: 'normal' | 'retry' | 'replan'; label: L10n; caption: L10n; steps: TraceStep[] };

const headPick: TraceStep[] = [
  {
    edge: 'bus-plan',
    log: same('❷ plan → [{"arm":"left","skill":"pick","object_color":"red"}, {"skill":"place_in_zone","target_zone":"left","slot":"front"}, …]'),
    tone: 'cloud',
  },
  {
    edge: 'plan-ground',
    log: { en: '❸ ground "red" in 1.8× left-zone crop → bbox on 0–1000 grid', zh: '❸ 在 1.8× 左区裁剪图中定位 "red" → 0–1000 网格包围框' },
    tone: 'cloud',
  },
  {
    edge: 'ground-refine',
    log: { en: 'refine ±72 px HSV centroid → target_xy, error < 2 px · 0.3 ms', zh: '±72 px HSV 质心精修 → target_xy，误差 < 2 px · 0.3 ms' },
  },
  {
    edge: 'refine-seq',
    log: { en: 'sequence check: target in left-arm reach, gripper open → dispatch', zh: '序列检查：目标在左臂可达范围内，夹爪张开 → 派发技能' },
  },
  { edge: 'seq-reticle', log: { en: 'draw magenta reticle at target_xy on front view', zh: '在前视图的 target_xy 处绘制品红准星' } },
  {
    edge: 'reticle-skill',
    log: { en: 'PickSkill ← "left arm: pick the red cube" · 32-step chunk', zh: 'PickSkill ← "left arm: pick the red cube" · 输出 32 步动作块' },
  },
  { edge: 'skill-robot', log: { en: '12-DoF joint targets @ 20 Hz → SO-101', zh: '12 自由度目标关节角 @ 20 Hz → SO-101' } },
];

const headPlace: TraceStep[] = [
  {
    edge: 'bus-plan',
    log: {
      en: '❷ plan (memory: red held by left arm) → next step: place_in_zone(red, left, front)',
      zh: '❷ 规划（记忆：左臂正握着红块）→ 下一步：place_in_zone(red, left, front)',
    },
    tone: 'cloud',
  },
  {
    edge: 'plan-ground',
    log: { en: '❸ slot check: left-zone front slot is free → use slot centre', zh: '❸ 槽位检查：左区前槽为空 → 使用槽位中心' },
    tone: 'cloud',
  },
  { edge: 'ground-refine', log: { en: 'slot centre → target_xy', zh: '槽位中心 → target_xy' } },
  {
    edge: 'refine-seq',
    log: { en: 'sequence check: left gripper closed on a cube (0.26 rad) → dispatch place', zh: '序列检查：左夹爪握持方块（0.26 rad）→ 派发放置' },
  },
  { edge: 'seq-reticle', log: { en: 'draw magenta reticle at the place target', zh: '在放置目标处绘制品红准星' } },
  {
    edge: 'reticle-skill',
    log: { en: 'PlaceSkill ← "left arm: place the red cube in the left zone (front)"', zh: 'PlaceSkill ← "left arm: place the red cube in the left zone (front)"' },
  },
  { edge: 'skill-robot', log: { en: '12-DoF joint targets @ 20 Hz → SO-101', zh: '12 自由度目标关节角 @ 20 Hz → SO-101' } },
];

export const scenarios: Scenario[] = [
  {
    id: 'normal',
    label: { en: 'Normal', zh: '正常推进' },
    caption: {
      en: 'Subgoal verified, memory updated, next subgoal grounded without re-planning.',
      zh: '子目标通过校验，写入工作记忆，不重新规划，直接定位下一个子目标。',
    },
    steps: [
      ...headPick,
      { edge: 'robot-monitor', log: { en: 'edge event: gripper_close_lift', zh: '边沿事件：gripper_close_lift（闭合后抬升）' } },
      { edge: 'monitor-verifier', log: same('❺ verify → {"satisfied": true, "confidence": 0.94, "failure_mode": "none"}'), tone: 'ok' },
      { edge: 'verifier-bus', log: { en: 'write event_log ← pick(red) done', zh: '写入 event_log ← pick(red) 完成' }, tone: 'ok' },
      {
        edge: 'advance',
        log: { en: 'advance → ground next subgoal: place red in left zone (front)', zh: '推进 → 定位下一个子目标：把红块放到左区前槽' },
        tone: 'ok',
      },
    ],
  },
  {
    id: 'retry',
    label: { en: 'Retry', zh: '就地重试' },
    caption: {
      en: 'Missed grasp: re-ground from the current pose and re-run the skill, up to twice.',
      zh: '抓取落空：从当前姿态重新定位并再次执行技能，最多两次。',
    },
    steps: [
      ...headPick,
      { edge: 'robot-monitor', log: { en: 'edge event: arm_settled (no close edge)', zh: '边沿事件：arm_settled（未出现闭合边沿）' } },
      { edge: 'monitor-verifier', log: same('❺ verify → {"satisfied": false, "failure_mode": "not_grasped"}'), tone: 'warn' },
      { edge: 'retry', log: { en: 'retry 1 / 2 → force_reground from the current pose', zh: '重试 1 / 2 → 从当前姿态 force_reground' }, tone: 'warn' },
      { edge: 'ground-refine', log: { en: 'refine → corrected target_xy', zh: '精修 → 修正后的 target_xy' } },
      { edge: 'refine-seq', log: { en: 'sequence check passes', zh: '序列检查通过' } },
      { edge: 'seq-reticle', log: { en: 'reticle redrawn', zh: '重新绘制准星' } },
      { edge: 'reticle-skill', log: { en: 'PickSkill re-dispatched', zh: '重新派发 PickSkill' } },
    ],
  },
  {
    id: 'replan',
    label: { en: 'Re-plan', zh: '重规划' },
    caption: {
      en: 'Cube dropped mid-transfer: retract, clear stale coordinates, re-plan from the current scene.',
      zh: '搬运途中方块掉落：手臂回零，清空过期坐标，按当前画面重新规划。',
    },
    steps: [
      ...headPlace,
      {
        edge: 'robot-monitor',
        log: { en: 'edge event: gripper opened mid-transfer (gripper_open_retreat)', zh: '边沿事件：搬运途中夹爪张开（gripper_open_retreat）' },
      },
      { edge: 'monitor-verifier', log: same('❺ verify → {"satisfied": false, "confidence": 0.91, "failure_mode": "dropped"}'), tone: 'bad' },
      {
        edge: 'replan',
        log: { en: 'Retract (14-step cosine) → clear coords → VLMPlanner.replan()', zh: 'Retract（14 步余弦回零）→ 清空坐标 → VLMPlanner.replan()' },
        tone: 'bad',
      },
      {
        edge: 'plan-ground',
        log: { en: '❷→❸ new plan: pick red from middle zone → place left', zh: '❷→❸ 新计划：从中区抓起红块 → 放到左区' },
        tone: 'cloud',
      },
      { edge: 'ground-refine', log: { en: 'refine → target_xy', zh: '精修 → target_xy' } },
    ],
  },
];

/** Rounded orthogonal path through waypoints. */
export function orthPath(pts: Pt[], r = 10): string {
  if (pts.length < 2) return '';
  let d = `M${pts[0][0]} ${pts[0][1]}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i - 1];
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[i + 1];
    const l1 = Math.hypot(x1 - x0, y1 - y0);
    const l2 = Math.hypot(x2 - x1, y2 - y1);
    const rr = Math.min(r, l1 / 2, l2 / 2);
    const ax = x1 - ((x1 - x0) / l1) * rr;
    const ay = y1 - ((y1 - y0) / l1) * rr;
    const bx = x1 + ((x2 - x1) / l2) * rr;
    const by = y1 + ((y2 - y1) / l2) * rr;
    d += ` L${ax} ${ay} Q${x1} ${y1} ${bx} ${by}`;
  }
  const last = pts[pts.length - 1];
  return `${d} L${last[0]} ${last[1]}`;
}

export function neighbours(id: string): { nodes: Set<string>; edges: Set<string> } {
  const ns = new Set<string>([id]);
  const es = new Set<string>();
  for (const e of edges) {
    if (e.from === id || e.to === id) {
      es.add(e.id);
      ns.add(e.from);
      ns.add(e.to);
    }
  }
  return { nodes: ns, edges: es };
}
