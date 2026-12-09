import { REPO } from './architecture';
import type { L10n } from '../i18n';

export const meta = {
  name: 'EmbodiedSkillAgent',
  title: {
    en: 'Closed-Loop VLM Planning with Visual-Prompted Motor Skills and Episodic Working Memory on SO-101',
    zh: '面向长程与情景记忆操控任务的闭环视觉提示技能智能体（SO-101）',
  } as L10n,
  description: {
    en: 'A cloud VLM remembers, plans and verifies; a lightweight visual-prompted ACT skill policy acts at 20 Hz on two SO-101 arms. 80% on unseen 8-step LongSort compositions where end-to-end policies score 0%.',
    zh: '云端 VLM 负责记忆、规划与校验，轻量的视觉提示 ACT 技能策略在两台 SO-101 上以 20 Hz 执行。在端到端策略得分为 0% 的未见 8 步 LongSort 组合上达到 80%。',
  } as L10n,
  // Fill in the remaining team members; only listed names are rendered. `zh` may hold the Chinese name.
  authors: [{ name: { en: 'Changxun Pan', zh: 'Changxun Pan' } as L10n, url: 'https://github.com/CXP-2024' }],
  venue: { en: 'Embodied AI 2026 · Track 1: LeRobot SO-101', zh: '具身智能 2026 课程项目 · Track 1：LeRobot SO-101' } as L10n,
  affiliation: { en: 'Tsinghua University', zh: '清华大学' } as L10n,
  repo: REPO,
  report: `${REPO}/blob/main/midterm_report/main.pdf`,
  docs: `${REPO}/blob/main/docs/ARCHITECTURE_AND_RESULTS.md`,
  experiments: `${REPO}/blob/main/EXPERIMENTS.md`,
};

export const bibtex = `@misc{pan2026embodiedskillagent,
  title        = {Closed-Loop VLM Planning with Visual-Prompted Motor
                  Skills and Episodic Working Memory on SO-101},
  author       = {Pan, Changxun},
  year         = {2026},
  howpublished = {Embodied AI 2026 course project, Track 1: LeRobot SO-101},
  url          = {${REPO}}
}`;

export type Task = {
  id: string;
  name: string;
  tag: L10n;
  img: string;
  setup: L10n;
  success: L10n;
  budget: L10n;
};

const steps = (s: string): L10n => ({ en: `${s} steps`, zh: `${s} 步` });

export const longsortTasks: Task[] = [
  {
    id: 'L1',
    name: 'LongSort L1',
    tag: { en: '4 steps · bimanual', zh: '4 步 · 双臂' },
    img: 'figures/init_l1.png',
    setup: {
      en: 'Red and green cubes in the middle zone, yaw ±45°. The OOD split flips the colour-to-zone mapping.',
      zh: '红、绿两块位于中区，偏航 ±45°。OOD 划分把颜色到区域的映射反过来。',
    },
    success: {
      en: 'Both cubes resting in their commanded zones (z ≤ 2.1 cm, v < 2.5 cm/s), gripper clear, stable for 10 steps.',
      zh: '两块都静止落在指定区域（z ≤ 2.1 cm，速度 < 2.5 cm/s），夹爪脱离，连续稳定 10 步。',
    },
    budget: steps('440'),
  },
  {
    id: 'L2',
    name: 'LongSort L2-OOD',
    tag: { en: '8 steps · unseen groupings', zh: '8 步 · 未见分组' },
    img: 'figures/init_l2.png',
    setup: {
      en: 'Four cubes on a jittered 2×2 grid. Trained on four 2+2 groupings, tested on two unseen ones, e.g. red + yellow → left, green + blue → right.',
      zh: '四块方块位于带抖动的 2×2 网格。训练集含 4 种 2+2 分组，测试使用 2 种未见分组，例如红 + 黄 → 左区、绿 + 蓝 → 右区。',
    },
    success: {
      en: 'All four cubes resting in their target zones, stable for 10 steps.',
      zh: '四块全部静止落在目标区域，连续稳定 10 步。',
    },
    budget: steps('950 / 1200'),
  },
  {
    id: 'L3',
    name: 'LongSort L3-OOD',
    tag: { en: '8 steps · ordered towers', zh: '8 步 · 有序叠塔' },
    img: 'figures/init_l3.png',
    setup: {
      en: 'Sort, then build two ordered towers. Tested on four unseen stacking pairs, e.g. red on yellow (left) and green on blue (right).',
      zh: '先分拣再搭两座有序方块塔。测试使用 4 组未见的叠放组合，例如左区红压黄、右区绿压蓝。',
    },
    success: {
      en: 'Both towers in place: Δxy ≤ 1.6 cm and |Δz − 3 cm| ≤ 0.8 cm, gripper clear, stable for 10 steps.',
      zh: '两座塔均到位：水平偏差 Δxy ≤ 1.6 cm，|Δz − 3 cm| ≤ 0.8 cm，夹爪脱离，连续稳定 10 步。',
    },
    budget: steps('1350 / 1800'),
  },
  {
    id: 'Drop',
    name: 'Drop-Recovery L1',
    tag: { en: 'perturbation', zh: '扰动恢复' },
    img: 'figures/init_l1.png',
    setup: {
      en: 'Wraps L1. After the first lift above 7.5 cm, the active gripper is forced open for 6 steps, dropping the cube mid-air.',
      zh: '基于 L1。第一次抬升超过 7.5 cm 后，强制把活跃夹爪张开 6 步，让方块在空中掉落。',
    },
    success: {
      en: 'The drop is detected, the cube re-grounded and re-grasped, and the sort completed.',
      zh: '检测到掉落，重新定位并重抓，最终完成分拣。',
    },
    budget: steps('650'),
  },
];

export const memTasks: Task[] = [
  {
    id: 'M1',
    name: 'M1 · FlashCueSort',
    tag: { en: 'transient rule · cue 30 steps', zh: '瞬态规则 · 线索 30 步' },
    img: 'figures/init_m1.png',
    setup: {
      en: 'Coloured pads flash in the outer zones for the first 30 steps, then vanish. The rule exists only in memory.',
      zh: '前 30 步在两侧外区闪现彩色色垫，随后消失。分拣规则只存在于记忆中。',
    },
    success: {
      en: 'After t = 30, all four cubes sorted to the zones whose vanished pads matched their colour.',
      zh: 't = 30 之后，四块全部分拣到与其颜色对应的（已消失）色垫所在区域。',
    },
    budget: steps('950 / 1350'),
  },
  {
    id: 'M2',
    name: 'M2 · HiddenCupRetrieve',
    tag: { en: 'object permanence · cue 124 steps', zh: '物体持久性 · 线索 124 步' },
    img: 'figures/init_m2.png',
    setup: {
      en: 'Three cubes are covered by identical cups, which then swap twice along arcs. Afterwards the cups are indistinguishable rigid bodies.',
      zh: '三块方块被外观完全相同的杯子扣住，杯子随后沿弧线两次换位，之后三个杯子无法区分。',
    },
    success: {
      en: 'Lift the cup that hides the requested colour (cup above 5 cm or separated by 6 cm).',
      zh: '掀起藏着指定颜色方块的杯子（杯体抬升超过 5 cm 或与方块水平分离 6 cm）。',
    },
    budget: steps('420'),
  },
  {
    id: 'M3',
    name: 'M3 · OccludedReturn',
    tag: { en: 'unmarked spatial recall', zh: '无标记空间记忆' },
    img: 'figures/init_m3.png',
    setup: {
      en: 'Clear the middle zone (red → right, green → left), then return red to its exact t = 0 position on a featureless table.',
      zh: '先清空中区（红 → 右区，绿 → 左区），再把红块送回纯白无标记桌面上 t = 0 时的原始位置。',
    },
    success: {
      en: 'Middle zone cleared first, then red within 3.8 cm of its initial position with green still in the left zone.',
      zh: '必须先清空中区，随后红块回到初始位置 3.8 cm 以内，且绿块仍在左区。',
    },
    budget: steps('950 / 1150'),
  },
  {
    id: 'M4',
    name: 'M4 · CountAndStop',
    tag: { en: 'episodic counting', zh: '情景计数' },
    img: 'figures/init_m4.png',
    setup: {
      en: 'Shuttle red between the middle and right zones exactly N ∈ {2, 3} times, with a blue distractor, then stop.',
      zh: '在有蓝色干扰块的情况下，把红块在中区和右区之间恰好往返 N ∈ {2, 3} 次后停止。',
    },
    success: {
      en: 'right_visits = N with no over-count, red resting in the right zone for 18 steps.',
      zh: 'right_visits = N 且未超计，红块在右区稳定停留 18 步。',
    },
    budget: steps('1250 / 1500'),
  },
  {
    id: 'M5',
    name: 'M5 · SimonSaysSequence',
    tag: { en: 'strict temporal order · cue 75 steps', zh: '严格时序 · 线索 75 步' },
    img: 'figures/init_m5.png',
    setup: {
      en: 'Three of four cubes are highlighted one after another by a light beacon, which then switches off.',
      zh: '四块中的三块依次被光柱信标点亮，随后熄灭。',
    },
    success: {
      en: 'Move those three cubes out of the middle in exactly the highlighted order; any out-of-order move fails.',
      zh: '严格按点亮顺序把这三块移出中区，任何越序移动即判负。',
    },
    budget: steps('950 / 1100'),
  },
];

export type Demo = {
  id: string;
  group: 'track1' | 'longsort' | 'membench';
  title: L10n;
  meta: L10n;
  /** Path under public/media without extension; omit while the rollout is pending. */
  media?: string;
  poster?: string;
  result?: 'success' | 'failure';
};

const same = (s: string): L10n => ({ en: s, zh: s });

export const demos: Demo[] = [
  { id: 'lift', group: 'track1', title: same('Lift'), meta: { en: 'ACT · 6-DoF · seed 0', zh: 'ACT · 6 自由度 · seed 0' }, media: 'media/track1_lift', result: 'success' },
  { id: 'stack', group: 'track1', title: same('Stack'), meta: { en: 'ACT · 6-DoF · seed 0', zh: 'ACT · 6 自由度 · seed 0' }, media: 'media/track1_stack', result: 'success' },
  { id: 'sort', group: 'track1', title: same('Sort'), meta: { en: 'ACT v2 · 12-DoF · seed 0', zh: 'ACT v2 · 12 自由度 · seed 0' }, media: 'media/track1_sort', result: 'success' },
  { id: 'l2', group: 'longsort', title: same('LongSort L2-OOD'), meta: { en: 'EmbodiedSkillAgent · 8 subgoals', zh: 'EmbodiedSkillAgent · 8 个子目标' }, poster: 'figures/init_l2.png' },
  { id: 'l3', group: 'longsort', title: same('LongSort L3-OOD'), meta: { en: 'EmbodiedSkillAgent · two towers', zh: 'EmbodiedSkillAgent · 双区叠塔' }, poster: 'figures/init_l3.png' },
  { id: 'drop', group: 'longsort', title: same('Drop-Recovery'), meta: { en: 'forced mid-air drop → re-plan', zh: '空中强制掉落 → 重规划' }, poster: 'figures/init_l1.png' },
  { id: 'm2', group: 'membench', title: same('HiddenCupRetrieve'), meta: { en: 'M2 · track swapped cups', zh: 'M2 · 追踪换位的杯子' }, poster: 'figures/init_m2.png' },
  { id: 'm3', group: 'membench', title: same('OccludedReturn'), meta: { en: 'M3 · return to t = 0 spot', zh: 'M3 · 送回 t = 0 原位' }, poster: 'figures/init_m3.png' },
  { id: 'm5', group: 'membench', title: same('SimonSaysSequence'), meta: { en: 'M5 · strict highlight order', zh: 'M5 · 严格按点亮顺序' }, poster: 'figures/init_m5.png' },
];

export const reproduce: { id: string; label: L10n; code: L10n }[] = [
  {
    id: 'setup',
    label: { en: 'Setup & tests', zh: '安装与测试' },
    code: {
      en: `git clone ${REPO}.git && cd eai2026-so101-project
python -m venv .venv && .venv/bin/pip install -e ".[ml,vlm,dev]"
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export HF_HOME=".cache/hf"

PYTHONPATH=src .venv/bin/pytest -q tests/test_core.py tests/test_skills.py
.venv/bin/python scripts/verify_all.py`,
      zh: `git clone ${REPO}.git && cd eai2026-so101-project
python -m venv .venv && .venv/bin/pip install -e ".[ml,vlm,dev]"
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export HF_HOME=".cache/hf"

# 单元测试与全环境 / 接口验证
PYTHONPATH=src .venv/bin/pytest -q tests/test_core.py tests/test_skills.py
.venv/bin/python scripts/verify_all.py`,
    },
  },
  {
    id: 'track1',
    label: { en: 'Track 1 eval', zh: 'Track 1 评测' },
    code: {
      en: `# Scripted expert and ACT policy, 50 held-out seeds
.venv/bin/python scripts/eval_scripted_expert.py --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task lift \\
  --checkpoint outputs/runs/act_lift/best.pt \\
  --replan-every 16 --num-episodes 50`,
      zh: `# 脚本专家与 ACT 策略，50 个留出 seed
.venv/bin/python scripts/eval_scripted_expert.py --num-episodes 50
.venv/bin/python scripts/eval_policy.py --task lift \\
  --checkpoint outputs/runs/act_lift/best.pt \\
  --replan-every 16 --num-episodes 50`,
    },
  },
  {
    id: 'skills',
    label: { en: 'Train skills', zh: '训练技能' },
    code: {
      en: `# Visual-prompted PickSkill with class-balanced sampling and ±5 px reticle jitter
.venv/bin/python scripts/train_lang_act.py --role pick \\
  --img-h 360 --img-w 480 --d-model 384 --num-decoder-layers 6 \\
  --chunk-size 32 --visual-prompt --vp-jitter-px 5.0 \\
  --dir-boosts multi_height_pick=3.0 full_yaw_pick=1.5`,
      zh: `# 视觉提示 PickSkill：目录类别均衡采样 + ±5 px 准星抖动
.venv/bin/python scripts/train_lang_act.py --role pick \\
  --img-h 360 --img-w 480 --d-model 384 --num-decoder-layers 6 \\
  --chunk-size 32 --visual-prompt --vp-jitter-px 5.0 \\
  --dir-boosts multi_height_pick=3.0 full_yaw_pick=1.5`,
    },
  },
  {
    id: 'membench',
    label: { en: 'MemBench eval', zh: 'MemBench 评测' },
    code: {
      en: `# Closed-loop, 10 seeds per suite (needs PARATERA_API_KEY or a key file)
.venv/bin/python scripts/eval_membench.py \\
  --suites M1_FlashCueSort M2_HiddenCupRetrieve M3_OccludedReturn \\
           M4_CountAndStop M5_SimonSaysSequence \\
  --num-episodes 10 \\
  --pick-checkpoint outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt \\
  --place-checkpoint outputs/runs/vp_moe_place_v3_360x480_d384/best.pt`,
      zh: `# 闭环评测，每个套件 10 个 seed（需配置 PARATERA_API_KEY 或密钥文件）
.venv/bin/python scripts/eval_membench.py \\
  --suites M1_FlashCueSort M2_HiddenCupRetrieve M3_OccludedReturn \\
           M4_CountAndStop M5_SimonSaysSequence \\
  --num-episodes 10 \\
  --pick-checkpoint outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt \\
  --place-checkpoint outputs/runs/vp_moe_place_v3_360x480_d384/best.pt`,
    },
  },
  {
    id: 'real',
    label: { en: 'Real robot', zh: '真机' },
    code: {
      en: `# 30 Hz ACT on the official demos with 5 label-preserving augmentations
.venv/bin/python scripts/train_real_act.py --task sort --augment`,
      zh: `# 在官方示教数据上训练 30 Hz ACT，启用 5 类保标签数据增强
.venv/bin/python scripts/train_real_act.py --task sort --augment`,
    },
  },
];

export const limitations: { title: L10n; body: L10n }[] = [
  {
    title: { en: 'Cloud dependency', zh: '依赖云端' },
    body: {
      en: 'Planning, grounding and verification call a hosted VLM (GLM-4.5V), about 14 calls per L2 episode. That keeps the 8 GB GPU free, but adds network latency and an availability risk; the client already falls back across endpoints.',
      zh: '规划、定位和校验都调用云端 VLM（GLM-4.5V），每个 L2 回合约 14 次。这样 8 GB 显卡可以留给策略，但会引入网络延迟和可用性风险；客户端已支持在多个端点之间自动回退。',
    },
  },
  {
    title: { en: 'Tower precision', zh: '叠塔精度' },
    body: {
      en: 'L3-OOD reaches 40% under the standard step limit and 50% at 2.0×. Ordered towers leave a 1.6 cm placement tolerance, and premature arm_settled triggers on slow placements were a recurring failure mode during development.',
      zh: 'L3-OOD 在标准步数上限下为 40%，2.0× 预算下为 50%。有序叠塔只允许 1.6 cm 的放置误差；开发过程中，慢速放置时 arm_settled 过早触发是反复出现的失败模式。',
    },
  },
  {
    title: { en: 'Small evaluation sets', zh: '评测规模小' },
    body: {
      en: 'Closed-loop suites use 10 seeds each because every episode calls the VLM. We report Wilson 95% intervals throughout; several are wide.',
      zh: '每个回合都要调用 VLM，所以闭环套件各只评测 10 个 seed。全文都报告了 Wilson 95% 置信区间，其中有几个区间较宽。',
    },
  },
  {
    title: { en: 'Real-robot evidence is offline', zh: '真机证据仍是离线指标' },
    body: {
      en: 'Real-robot numbers are hold-out action errors on the official demonstrations. On-robot success rates depend on the course testing session.',
      zh: '真机数字是官方示教留出集上的动作误差，真机上的成功率要等课程统一测试。',
    },
  },
  {
    title: { en: 'Colour-keyed refinement', zh: '精修依赖颜色' },
    body: {
      en: 'The 0.3 ms HSV polish assumes saturated cube colours. Other objects fall back to a slower zoomed VLM query.',
      zh: '0.3 ms 的 HSV 精修假设方块颜色饱和，其他物体要退回到更慢的 VLM 局部放大定位。',
    },
  },
];
