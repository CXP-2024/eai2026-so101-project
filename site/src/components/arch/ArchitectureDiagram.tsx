import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, LazyMotion, domAnimation, m } from 'motion/react';
import ArchSVG, { ARCH_CSS } from './ArchSVG';
import '../../styles/arch.css';
import {
  edges,
  fileUrl,
  memoryBus,
  neighbours,
  nodes,
  scenarios,
  type LayoutId,
  type Pt,
  type Scenario,
  type TraceStep,
} from '../../data/architecture';
import { tr, type Lang } from '../../i18n';

type ScenarioId = Scenario['id'];

const edgeById = Object.fromEntries(edges.map((e) => [e.id, e]));
const nodeById = Object.fromEntries(nodes.map((n) => [n.id, n]));

const UI = {
  en: {
    scenarioGroup: 'Playback scenario',
    play: 'Play trace',
    restart: 'Restart',
    lanes: {
      cloud: 'Cloud · VLM call',
      local: 'Local · on-board',
      hardware: 'Hardware',
      io: 'Input',
      bus: 'Shared state',
    } as Record<string, string>,
    legend: ['Cloud VLM · calls ❶–❺', 'Local compute', 'Hardware', 'data', 'memory r/w', 'advance', 'retry', 're-plan'],
    in: 'in',
    out: 'out',
    hint: 'Hover or tap a module · click to pin',
    traceLabel: 'Execution trace',
    trace: 'trace',
    traceNote: 'illustrative · formats from the docs',
    empty: 'Press play to trace one subgoal through the system.',
  },
  zh: {
    scenarioGroup: '回放场景',
    play: '播放流程',
    restart: '重新播放',
    lanes: {
      cloud: '云端 · VLM 调用',
      local: '本地 · 板载',
      hardware: '硬件',
      io: '输入',
      bus: '共享状态',
    } as Record<string, string>,
    legend: ['云端 VLM · 调用点 ❶–❺', '本地计算', '硬件', '数据流', '记忆读写', '推进', '重试', '重规划'],
    in: '输入',
    out: '输出',
    hint: '悬停或点按模块查看说明 · 点击可固定',
    traceLabel: '执行日志',
    trace: '日志',
    traceNote: '示意 · 格式取自项目文档',
    empty: '点击播放，跟随一个子目标走完整个系统。',
  },
} as const;

/** Polyline sampler: returns a function mapping t∈[0,1] to a point along the waypoints. */
function sampler(pts: Pt[]) {
  const segs: number[] = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    segs.push(l);
    total += l;
  }
  return {
    total,
    at(t: number): Pt {
      let d = t * total;
      for (let i = 0; i < segs.length; i++) {
        if (d <= segs[i] || i === segs.length - 1) {
          const f = segs[i] === 0 ? 0 : Math.min(1, d / segs[i]);
          return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f];
        }
        d -= segs[i];
      }
      return pts[pts.length - 1];
    },
  };
}

const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

export default function ArchitectureDiagram({ lang = 'en' }: { lang?: Lang }) {
  const ui = UI[lang];
  const [hover, setHover] = useState<string | null>(null);
  const [selected, setSelected] = useState<string>('reticle');
  const [scenario, setScenario] = useState<ScenarioId>('normal');
  const [running, setRunning] = useState(false);
  const [hotEdge, setHotEdge] = useState<string | null>(null);
  const [visited, setVisited] = useState<{ nodes: Set<string>; edges: Set<string> } | null>(null);
  const [log, setLog] = useState<TraceStep[]>([]);
  const [pulse, setPulse] = useState<{ id: string; n: number } | null>(null);

  const wrapRef = useRef<HTMLDivElement>(null);
  const logRef = useRef<HTMLOListElement>(null);
  const particles = { wide: useRef<SVGGElement>(null), tall: useRef<SVGGElement>(null) };
  const runId = useRef(0);
  const raf = useRef<number | null>(null);
  const timer = useRef<number | null>(null);
  const autoplayed = useRef(false);

  const stopTimers = () => {
    if (raf.current) cancelAnimationFrame(raf.current);
    if (timer.current) window.clearTimeout(timer.current);
    raf.current = null;
    timer.current = null;
  };

  const setParticle = (layout: LayoutId, p: Pt | null) => {
    const el = particles[layout].current;
    if (!el) return;
    if (!p) {
      el.style.opacity = '0';
      return;
    }
    el.style.opacity = '1';
    el.setAttribute('transform', `translate(${p[0]} ${p[1]})`);
  };

  const play = useCallback((id: ScenarioId) => {
    stopTimers();
    const run = ++runId.current;
    const sc = scenarios.find((s) => s.id === id)!;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    setScenario(id);
    setLog([]);
    setRunning(true);
    const vn = new Set<string>();
    const ve = new Set<string>();

    if (reduce) {
      for (const st of sc.steps) {
        const e = edgeById[st.edge];
        ve.add(e.id);
        vn.add(e.from);
        vn.add(e.to);
      }
      setVisited({ nodes: vn, edges: ve });
      setLog(sc.steps);
      setRunning(false);
      return;
    }

    let i = 0;
    const next = () => {
      if (run !== runId.current) return;
      if (i >= sc.steps.length) {
        setHotEdge(null);
        setParticle('wide', null);
        setParticle('tall', null);
        setRunning(false);
        // Hold the finished path briefly, then restore the full diagram.
        timer.current = window.setTimeout(() => {
          if (run === runId.current) setVisited(null);
        }, 2600);
        return;
      }
      const step = sc.steps[i];
      const e = edgeById[step.edge];
      vn.add(e.from);
      ve.add(e.id);
      setVisited({ nodes: new Set(vn), edges: new Set(ve) });
      setHotEdge(e.id);
      setLog((l) => [...l, step]);

      const samplers = {
        wide: e.path.wide ? sampler(e.path.wide) : null,
        tall: e.path.tall ? sampler(e.path.tall) : null,
      };
      const len = Math.max(samplers.wide?.total ?? 0, samplers.tall?.total ?? 0);
      const dur = Math.min(1500, Math.max(420, len * 1.6));
      const t0 = performance.now();
      const frame = (now: number) => {
        if (run !== runId.current) return;
        const t = Math.min(1, (now - t0) / dur);
        const k = ease(t);
        (['wide', 'tall'] as LayoutId[]).forEach((L) => setParticle(L, samplers[L] ? samplers[L]!.at(k) : null));
        if (t < 1) {
          raf.current = requestAnimationFrame(frame);
        } else {
          vn.add(e.to);
          setVisited({ nodes: new Set(vn), edges: new Set(ve) });
          setPulse((p) => ({ id: e.to, n: (p?.n ?? 0) + 1 }));
          i += 1;
          timer.current = window.setTimeout(next, 380);
        }
      };
      raf.current = requestAnimationFrame(frame);
    };
    next();
  }, []);

  // Autoplay the normal trace once, the first time the diagram scrolls into view.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || !('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((en) => en.isIntersecting) && !autoplayed.current) {
          autoplayed.current = true;
          play('normal');
          io.disconnect();
        }
      },
      { threshold: 0.45 },
    );
    io.observe(el);
    return () => {
      io.disconnect();
      stopTimers();
      runId.current++;
    };
  }, [play]);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [log]);

  const focus = useMemo(() => {
    if (hover) {
      const nb = neighbours(hover);
      return { nodes: nb.nodes, edges: nb.edges };
    }
    return visited;
  }, [hover, visited]);

  const visual = {
    focusNodes: focus?.nodes ?? null,
    focusEdges: focus?.edges ?? null,
    hotEdge: hover ? null : hotEdge,
    hotNode: hover,
    selected,
    pulse,
  };

  const detailId = hover ?? selected;
  const detail = detailId === 'bus' ? null : nodeById[detailId];
  const active = scenarios.find((s) => s.id === scenario)!;

  const svgProps = {
    lang,
    visual,
    interactive: true,
    onEnter: (id: string) => setHover(id),
    onLeave: () => setHover(null),
    onSelect: (id: string) => setSelected(id),
  };

  const legendCls = ['lg-box lg-cloud', 'lg-box', 'lg-box lg-hw', 'lg-line', 'lg-line lg-mem', 'lg-line lg-advance', 'lg-line lg-retry', 'lg-line lg-replan'];

  return (
    <LazyMotion features={domAnimation}>
      <div className="arch" ref={wrapRef}>
        <style dangerouslySetInnerHTML={{ __html: ARCH_CSS }} />

        <div className="arch-toolbar">
          <div className="seg" role="tablist" aria-label={ui.scenarioGroup}>
            {scenarios.map((s) => (
              <button key={s.id} role="tab" aria-selected={scenario === s.id} onClick={() => play(s.id)} type="button">
                <span className={`dot dot-${s.id}`} aria-hidden="true" />
                {tr(s.label, lang)}
              </button>
            ))}
          </div>
          <button type="button" className="btn btn-sm" onClick={() => play(scenario)}>
            <svg viewBox="0 0 16 16" aria-hidden="true">
              {running ? (
                <path d="M3 8a5 5 0 1 0 1.5-3.5M3 2.5V5h2.5" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
              ) : (
                <path d="M5 3.5v9l7-4.5z" fill="currentColor" />
              )}
            </svg>
            {running ? ui.restart : ui.play}
          </button>
          <p className="arch-caption">{tr(active.caption, lang)}</p>
        </div>

        <div className="arch-canvas">
          <ArchSVG layout="wide" idPrefix="aw" className="arch-wide" particleRef={particles.wide} {...svgProps} />
          <ArchSVG layout="tall" idPrefix="at" className="arch-tall" particleRef={particles.tall} {...svgProps} />
        </div>

        <div className="arch-legend" aria-hidden="true">
          {ui.legend.map((text, i) => (
            <span key={text}>
              <i className={legendCls[i]} /> {text}
            </span>
          ))}
        </div>

        <div className="arch-panels">
          <section className="arch-detail" aria-live="polite">
            <AnimatePresence mode="wait" initial={false}>
              <m.div
                key={detailId}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }}
              >
                {detail ? (
                  <>
                    <div className="arch-detail-head">
                      <span className={detail.lane === 'cloud' ? 'chip chip-cloud' : 'chip'}>
                        {ui.lanes[detail.lane]}
                        {detail.vlm ? ` ${detail.vlm.map((v) => '❶❷❸❹❺'[v - 1]).join(' ')}` : ''}
                      </span>
                      <h3>{tr(detail.title, lang)}</h3>
                      {detail.file && (
                        <a className="arch-file mono" href={fileUrl(detail.file)} target="_blank" rel="noreferrer">
                          {detail.file.replace('src/eai_so101/', '')}
                          {detail.symbol ? ` · ${detail.symbol}` : ''}
                        </a>
                      )}
                    </div>
                    <p className="arch-what">{tr(detail.what, lang)}</p>
                    {detail.io && (
                      <dl className="arch-io">
                        <div>
                          <dt>{ui.in}</dt>
                          <dd>{tr(detail.io.in, lang)}</dd>
                        </div>
                        <div>
                          <dt>{ui.out}</dt>
                          <dd>{tr(detail.io.out, lang)}</dd>
                        </div>
                      </dl>
                    )}
                    {detail.stats && (
                      <div className="arch-stats">
                        {detail.stats.map((s) => (
                          <span className="chip" key={s.en}>
                            {tr(s, lang)}
                          </span>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <div className="arch-detail-head">
                      <span className="chip">{ui.lanes.bus}</span>
                      <h3>{tr(memoryBus.title, lang)}</h3>
                      <a className="arch-file mono" href={fileUrl(memoryBus.file)} target="_blank" rel="noreferrer">
                        vlm/memory.py · WorkingMemory
                      </a>
                    </div>
                    <p className="arch-what">{tr(memoryBus.what, lang)}</p>
                  </>
                )}
              </m.div>
            </AnimatePresence>
            <p className="arch-hint">{ui.hint}</p>
          </section>

          <section className="arch-trace" aria-label={ui.traceLabel}>
            <header>
              <span className="mono">
                {ui.trace} · {tr(active.label, lang)}
              </span>
              <span className="mono arch-trace-note">{ui.traceNote}</span>
            </header>
            <ol ref={logRef}>
              {log.length === 0 && <li className="tone-plain arch-trace-empty">{ui.empty}</li>}
              <AnimatePresence initial={false}>
                {log.map((st, i) => (
                  <m.li
                    key={`${scenario}-${i}`}
                    className={`tone-${st.tone ?? 'plain'} ${i === log.length - 1 && running ? 'is-current' : ''}`}
                    initial={{ opacity: 0, x: -6 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ duration: 0.2 }}
                  >
                    <span className="mono">{tr(st.log, lang)}</span>
                  </m.li>
                ))}
              </AnimatePresence>
            </ol>
          </section>
        </div>
      </div>
    </LazyMotion>
  );
}
