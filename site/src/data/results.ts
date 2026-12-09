/**
 * Single source of truth for every number on the page.
 *
 * All values are transcribed from docs/ARCHITECTURE_AND_RESULTS.md (final system,
 * origin/main e287430, 2026-12-09). Do NOT copy numbers from the mid-term report,
 * PLAN.md or midterm_report/figures/benchmark_summary.png: those are earlier n=5 runs
 * of a previous pipeline and disagree with the final results.
 */

import type { L10n } from '../i18n';

export type Frac = { k: number; n: number };

export const pct = ({ k, n }: Frac) => (n === 0 ? 0 : (100 * k) / n);

export const fmtPct = (f: Frac, digits = 0) => `${pct(f).toFixed(digits)}%`;

/** Wilson score interval (95%), returned in percent. Matches the CIs reported in the docs. */
export function wilson({ k, n }: Frac, z = 1.96): [number, number] {
  if (n === 0) return [0, 0];
  const p = k / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;
  return [Math.max(0, center - half) * 100, Math.min(1, center + half) * 100];
}

/* ------------------------------------------------------------------ */
/* Track 1: Lift / Stack / Sort, deployable policies (RGB + prompt + proprio) */
/* ------------------------------------------------------------------ */

export type Track1Row = {
  task: 'Lift' | 'Stack' | 'Sort';
  arms: string;
  ours: { label: string; dof: number; succ: Frac; steps: number; latencyMs: number; vramMB: number };
  smolvla: { succ: Frac; latencyMs: number; vramMB: number };
};

export const track1: Track1Row[] = [
  {
    task: 'Lift',
    arms: 'single arm',
    ours: { label: 'ACT', dof: 6, succ: { k: 49, n: 50 }, steps: 72.2, latencyMs: 0.82, vramMB: 163.3 },
    smolvla: { succ: { k: 3, n: 15 }, latencyMs: 16.802, vramMB: 1554.1 },
  },
  {
    task: 'Stack',
    arms: 'single arm',
    ours: { label: 'ACT', dof: 6, succ: { k: 41, n: 50 }, steps: 158.2, latencyMs: 0.729, vramMB: 163.3 },
    smolvla: { succ: { k: 0, n: 15 }, latencyMs: 17.275, vramMB: 1554.1 },
  },
  {
    task: 'Sort',
    arms: 'dual arm',
    ours: { label: 'ACT v2', dof: 12, succ: { k: 29, n: 50 }, steps: 311.8, latencyMs: 0.511, vramMB: 256.3 },
    smolvla: { succ: { k: 0, n: 15 }, latencyMs: 17.574, vramMB: 1554.1 },
  },
];

export const scriptedExpert = {
  track1: { lift: { k: 48, n: 50 }, stack: { k: 48, n: 50 }, sort: { k: 47, n: 50 } },
  longsort: { k: 149, n: 150 },
};

/* ------------------------------------------------------------------ */
/* LongSort OOD: controlled baseline ladder (same 360x480 d384 capacity) */
/* ------------------------------------------------------------------ */

export type LadderRow = {
  id: string;
  name: L10n;
  detail: L10n;
  kind: 'baseline' | 'ours' | 'oracle';
  l2: Frac;
  l3: Frac;
  /** L3 success under the 2.0x step budget, when reported separately. */
  l3Budget?: Frac;
};

export const longsortLadder: LadderRow[] = [
  {
    id: 'B1',
    name: { en: 'Flat LangACT', zh: '端到端 Flat LangACT' },
    detail: { en: 'End-to-end behaviour cloning, same capacity', zh: '同容量的端到端行为克隆' },
    kind: 'baseline',
    l2: { k: 0, n: 10 },
    l3: { k: 0, n: 10 },
  },
  {
    id: 'B2a',
    name: { en: 'VLM + monolithic LangACT', zh: '分层 VLM + 单体 LangACT' },
    detail: { en: 'Hierarchical, language-only skill', zh: '分层规划，技能只接收语言' },
    kind: 'baseline',
    l2: { k: 0, n: 5 },
    l3: { k: 0, n: 3 },
  },
  {
    id: 'B2b',
    name: { en: 'VLM + language MoE', zh: '分层 VLM + 纯语言 MoE' },
    detail: { en: 'Separate Pick / Place experts, no visual prompt', zh: '拆分 Pick / Place 专家，无视觉提示' },
    kind: 'baseline',
    l2: { k: 1, n: 5 },
    l3: { k: 0, n: 3 },
  },
  {
    id: 'Ours',
    name: { en: 'EmbodiedSkillAgent', zh: 'EmbodiedSkillAgent（本文）' },
    detail: { en: 'Closed-loop VLM + visual-prompted Pick / Place', zh: '闭环 VLM + 视觉提示 Pick / Place' },
    kind: 'ours',
    l2: { k: 8, n: 10 },
    l3: { k: 4, n: 10 },
    l3Budget: { k: 5, n: 10 },
  },
  {
    id: 'Oracle',
    name: { en: 'Privileged scripted expert', zh: '特权脚本专家' },
    detail: { en: 'Ground-truth 3D state, upper bound', zh: '使用 3D 真值状态，作为上界参考' },
    kind: 'oracle',
    l2: { k: 30, n: 30 },
    l3: { k: 30, n: 30 },
  },
];

export const longsortExtras = {
  l2WinSteps: 640.9,
  expertSteps: 656,
  vlmCallsPerEpisode: 13.9,
  dropRecovery: { k: 2, n: 5 },
  targetedSkills: { k: 4, n: 4 },
};

/* ------------------------------------------------------------------ */
/* SO101-MemBench: 5 episodic-memory suites, 10 seeds each, one set of weights */
/* ------------------------------------------------------------------ */

export type MemRow = {
  id: string;
  name: string;
  dimension: L10n;
  std: Frac;
  budget: Frac;
  baseline?: { value: number; label: L10n };
  highlight: L10n;
};

export const membench: MemRow[] = [
  {
    id: 'M1',
    name: 'FlashCueSort',
    dimension: { en: 'Transient rule memory', zh: '瞬态规则记忆' },
    std: { k: 6, n: 10 },
    budget: { k: 7, n: 10 },
    baseline: { value: 20, label: { en: 'no memory, 1/5', zh: '无记忆，1/5' } },
    highlight: { en: 'Cue rule recalled 10/10', zh: '闪现规则记忆 10/10' },
  },
  {
    id: 'M2',
    name: 'HiddenCupRetrieve',
    dimension: { en: 'Object permanence under occlusion', zh: '遮挡下的物体持久性' },
    std: { k: 9, n: 10 },
    budget: { k: 9, n: 10 },
    baseline: { value: 100 / 3, label: { en: 'random cup, 33%', zh: '随机选杯，33%' } },
    highlight: { en: 'Occlusion-aware tracking 10/10', zh: '遮挡多目标追踪 10/10' },
  },
  {
    id: 'M3',
    name: 'OccludedReturn',
    dimension: { en: 'Unmarked spatial recall', zh: '无标记空间坐标记忆' },
    std: { k: 7, n: 10 },
    budget: { k: 10, n: 10 },
    highlight: { en: 'Median return error 8.4 mm', zh: '回放误差中位数 8.4 mm' },
  },
  {
    id: 'M4',
    name: 'CountAndStop',
    dimension: { en: 'Episodic counting', zh: '情景计数' },
    std: { k: 8, n: 10 },
    budget: { k: 9, n: 10 },
    highlight: { en: 'Exact stop at N ∈ {2, 3}', zh: 'N ∈ {2, 3} 精准停止' },
  },
  {
    id: 'M5',
    name: 'SimonSaysSequence',
    dimension: { en: 'Strict temporal order', zh: '严格时序顺序' },
    std: { k: 8, n: 10 },
    budget: { k: 8, n: 10 },
    baseline: { value: 0, label: { en: 'no memory, 0/5', zh: '无记忆，0/5' } },
    highlight: { en: 'Order kept in 8/10', zh: '8/10 局严格按序完成' },
  },
];

export const membenchTotal = {
  std: { k: 38, n: 50 },
  budget: { k: 43, n: 50 },
  /** Same-task comparison on M1 + M5. */
  oursM1M5: { k: 15, n: 20 },
  baselineM1M5: { k: 1, n: 10 },
  m3: { minMM: 0.2, medianMM: 8.4, meanMM: 11.2, thresholdMM: 38 },
  m2WinSteps: 251.4,
};

/** Across all seven long-horizon + memory suites (M1-M5, L2/L3-OOD), single set of weights. */
export const allSeven = {
  std: { k: 50, n: 70 },
  budget: { k: 56, n: 70 },
};

/* ------------------------------------------------------------------ */
/* Real robot (30 Hz): label-preserving augmentation vs none             */
/* h16 MAE on the official 10% hold-out, in servo units (full range 200) */
/* ------------------------------------------------------------------ */

export const SERVO_RANGE = 200;
/** Raw MAE → percent of the full servo range. */
export const maePct = (mae: number) => (100 * mae) / SERVO_RANGE;

export type RealRow = {
  task: 'Lift' | 'Sort' | 'Stack';
  setup: L10n;
  noaug?: { clean: number; perturbed: number };
  aug: { clean: number; perturbed?: number };
};

export const realRobot: RealRow[] = [
  {
    task: 'Lift',
    setup: { en: '50 demos · 6-DoF · 2 cams', zh: '50 条示教 · 6 自由度 · 2 相机' },
    noaug: { clean: 3.565, perturbed: 4.739 },
    aug: { clean: 4.324, perturbed: 4.297 },
  },
  {
    task: 'Sort',
    setup: { en: '100 demos · 12-DoF · 3 cams', zh: '100 条示教 · 12 自由度 · 3 相机' },
    noaug: { clean: 4.16, perturbed: 5.389 },
    aug: { clean: 3.815, perturbed: 3.884 },
  },
  { task: 'Stack', setup: { en: '100 demos · 6-DoF · 2 cams', zh: '100 条示教 · 6 自由度 · 2 相机' }, aug: { clean: 3.15 } },
];

export const realRobotExtras = {
  liftPerturbedGain: -9.3,
  sortPerturbedGain: -27.9,
  runnerMs: [11.1, 12.2],
  runnerHz: [82, 90],
  budgetMs: 33.3,
};

/* ------------------------------------------------------------------ */
/* Data and checkpoints                                                   */
/* ------------------------------------------------------------------ */

export const datasets: { name: string; episodes: number; note: L10n }[] = [
  { name: 'Track 1 (lift / stack / sort)', episodes: 360, note: { en: '120 each, scripted 5-DoF IK expert', zh: '各 120 条，5-DoF IK 脚本专家' } },
  { name: 'LongSort L1 / L2 / L3 train', episodes: 280, note: { en: '80 / 100 / 100', zh: '80 / 100 / 100' } },
  { name: 'skill_coverage', episodes: 360, note: { en: 'edge workspace, cross-midline, bimanual hand-off', zh: '边缘工作区、跨中线抓取、双臂接力' } },
  { name: 'any_start_skills', episodes: 240, note: { en: 'mid-air starts, grasp-failure recovery', zh: '空中任意起点、抓取失误恢复' } },
  { name: 'multi_height_pick', episodes: 160, note: { en: 'stack tops, cup handles, z ∈ [1.6, 7.6] cm', zh: '叠塔顶块、杯把手，z ∈ [1.6, 7.6] cm' } },
  { name: 'full_yaw_pick', episodes: 180, note: { en: 'yaw ∈ [−45°, +45°]', zh: '偏航 ∈ [−45°, +45°]' } },
];

export const checkpoints: { path: string; role: L10n; spec: L10n; metric: L10n }[] = [
  {
    path: 'outputs/runs/act_{lift,stack,sort}/best.pt',
    role: { en: 'Track 1 single-task ACT', zh: 'Track 1 单任务 ACT' },
    spec: { en: '6 / 12-DoF · < 260 MB VRAM', zh: '6 / 12 自由度 · 显存 < 260 MB' },
    metric: { en: '< 0.85 ms / step', zh: '< 0.85 ms / 步' },
  },
  {
    path: 'outputs/runs/vp_moe_pick_v5b_360x480_d384/best.pt',
    role: { en: 'PickSkill (1,220 episodes)', zh: 'PickSkill（1,220 条轨迹）' },
    spec: { en: '360×480 · d384 · enc 4 / dec 6 · chunk 32', zh: '360×480 · d384 · enc 4 / dec 6 · chunk 32' },
    metric: { en: 'val L1 0.0176', zh: '验证 L1 0.0176' },
  },
  {
    path: 'outputs/runs/vp_moe_place_v3_360x480_d384/best.pt',
    role: { en: 'PlaceSkill (880 episodes)', zh: 'PlaceSkill（880 条轨迹）' },
    spec: { en: '360×480 · d384 · enc 4 / dec 6 · chunk 32', zh: '360×480 · d384 · enc 4 / dec 6 · chunk 32' },
    metric: { en: 'val L1 0.0224', zh: '验证 L1 0.0224' },
  },
  {
    path: 'outputs/runs/real_act_{lift,stack,sort}_aug_360x480_d384/best.pt',
    role: { en: 'Real-robot 30 Hz ACT', zh: '真机 30 Hz ACT' },
    spec: { en: '2 / 3 cams · chunk 45 · 5 augmentations', zh: '2 / 3 相机 · chunk 45 · 5 类增强' },
    metric: { en: 'h16 MAE 1.6–2.2 %', zh: 'h16 MAE 1.6–2.2 %' },
  },
];
