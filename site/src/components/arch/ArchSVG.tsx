import type { Ref } from 'react';
import {
  edges,
  layouts,
  memoryBus,
  nodes,
  orthPath,
  type EdgeKind,
  type LayoutId,
  type NodeSpec,
  type Rect,
} from '../../data/architecture';
import { htmlLang, textWidth, tr, type Lang } from '../../i18n';

/**
 * Pure renderer for the architecture diagram. Styling lives in ARCH_CSS and reads the
 * page's design tokens, so the same markup themes itself on the site and, with
 * staticTheme set, ships as a self-contained SVG for the README.
 *
 * ARCH_CSS must stay free of the characters "<" and "&" so it can be embedded in XML.
 */
export const ARCH_CSS = `
.arch-svg { --a-edge: color-mix(in srgb, var(--ink) 42%, transparent); --a-mem: color-mix(in srgb, var(--ink) 55%, transparent); --a-env: color-mix(in srgb, var(--ink) 30%, transparent); font-family: var(--font-sans, 'Geist Variable', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans SC', sans-serif); }
.arch-svg text { fill: var(--ink); }
.arch-svg .mono { font-family: var(--font-mono, 'Geist Mono Variable', ui-monospace, SFMono-Regular, Menlo, Consolas, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans SC', monospace); }
.arch-svg:lang(zh) .stage, .arch-svg:lang(zh) .lane-label { letter-spacing: 0.04em; }
.arch-svg .stage { font-size: 11px; font-weight: 600; letter-spacing: 0.08em; fill: var(--ink-3); }
.arch-svg .lane-label { font-size: 10px; letter-spacing: 0.08em; fill: var(--ink-3); }
.arch-svg .lane-cloud-band { fill: color-mix(in srgb, var(--cloud) 5%, transparent); stroke: var(--cloud-line); stroke-dasharray: 3 4; }
.arch-svg .lane-local-band { fill: color-mix(in srgb, var(--ink) 2.5%, transparent); stroke: var(--hairline-2); stroke-dasharray: 3 4; }
.arch-svg .bus rect.bus-bg { fill: color-mix(in srgb, var(--ink) 4.5%, var(--surface)); stroke: var(--hairline-2); }
.arch-svg .bus text { font-size: 10px; letter-spacing: 0.06em; fill: var(--ink-2); }
.arch-svg .node rect.bg { fill: var(--surface); stroke: var(--hairline-2); transition: stroke 200ms, fill 200ms; }
.arch-svg .node .title { font-size: 13px; font-weight: 600; letter-spacing: -0.01em; }
.arch-svg .node .sub { font-size: 10px; fill: var(--ink-3); }
.arch-svg .node.lane-cloud rect.bg { fill: color-mix(in srgb, var(--cloud) 7%, var(--surface)); stroke: var(--cloud-line); }
.arch-svg .node.lane-io rect.bg { fill: var(--surface); stroke: var(--hairline-2); }
.arch-svg .node.lane-io .row { font-size: 10.5px; fill: var(--ink-2); }
.arch-svg .node.lane-io .row-tick { stroke: var(--hairline-3); }
.arch-svg .node.lane-hardware rect.bg { fill: var(--hw-bg); stroke: var(--hw-bg); }
.arch-svg .node.lane-hardware .title { fill: var(--hw-ink); }
.arch-svg .node.lane-hardware .sub { fill: color-mix(in srgb, var(--hw-ink) 60%, transparent); }
.arch-svg .node.is-key rect.bg { stroke: var(--accent-line); fill: color-mix(in srgb, var(--accent) 4%, var(--surface)); }
.arch-svg .chip rect { fill: var(--surface); stroke: var(--accent-line); }
.arch-svg .chip text { font-size: 10px; fill: var(--accent-ink, var(--accent)); }
.arch-svg .badge circle { fill: var(--cloud); }
.arch-svg .badge text { fill: var(--surface); font-size: 9.5px; font-weight: 700; }
.arch-svg .reticle-icon { stroke: var(--accent); fill: none; stroke-width: 1.6; }
.arch-svg .edge path.base { fill: none; stroke-width: 1.25; stroke-linecap: round; stroke-linejoin: round; }
.arch-svg .edge path.flow { fill: none; stroke-width: 2; stroke-linecap: round; stroke-dasharray: 1.5 13; opacity: 0; animation: arch-flow 1.6s linear infinite; }
.arch-svg .edge.k-data path.flow, .arch-svg .edge.k-memory path.flow { opacity: 0.55; }
.arch-svg .edge.k-memory path.base { stroke-dasharray: 2 3; }
.arch-svg .edge.k-env path.base { stroke-dasharray: 3 5; }
.arch-svg .edge.k-advance path.base, .arch-svg .edge.k-retry path.base, .arch-svg .edge.k-replan path.base { stroke-dasharray: 5 4; stroke-width: 1.4; }
.arch-svg .edge .elabel rect { fill: var(--surface); stroke-width: 1; }
.arch-svg .edge .elabel text { font-size: 10px; }
.arch-svg .node, .arch-svg .edge, .arch-svg .bus { transition: opacity 240ms cubic-bezier(.2,.8,.2,1); }
.arch-svg .is-dim { opacity: 0.3; }
.arch-svg .edge.is-hot path.base { stroke-width: 2; }
.arch-svg .edge.is-hot path.flow { opacity: 1; animation-duration: 0.9s; }
.arch-svg .node.is-hot rect.bg { stroke: var(--ink); }
.arch-svg .node.lane-hardware.is-hot rect.bg { stroke: var(--accent); }
.arch-svg .node.is-selected rect.bg { stroke: var(--accent); stroke-width: 1.5; }
.arch-svg .node.is-pulse rect.bg { animation: arch-pulse 700ms cubic-bezier(.2,.8,.2,1); }
.arch-svg .interactive .node, .arch-svg .interactive .bus { cursor: pointer; }
.arch-svg .interactive .node:focus { outline: none; }
.arch-svg .interactive .node:focus-visible rect.bg { stroke: var(--accent); stroke-width: 2; }
.arch-svg .particle .core { fill: var(--accent); }
.arch-svg .particle .halo { fill: var(--accent); opacity: 0.22; }
@keyframes arch-flow { to { stroke-dashoffset: -29; } }
@keyframes arch-pulse { 0% { stroke-width: 4; stroke: var(--accent); } 100% { stroke-width: 1; } }
@media (prefers-reduced-motion: reduce) { .arch-svg .edge path.flow { animation: none; opacity: 0; } .arch-svg .node.is-pulse rect.bg { animation: none; } }
`;

const THEME_VARS = {
  light: {
    '--bg': '#fafaf7',
    '--surface': '#ffffff',
    '--ink': '#16161a',
    '--ink-2': '#5f5f66',
    '--ink-3': '#8c8c93',
    '--hairline': 'rgba(22,22,26,0.08)',
    '--hairline-2': 'rgba(22,22,26,0.14)',
    '--hairline-3': 'rgba(22,22,26,0.24)',
    '--accent': '#d81b72',
    '--accent-ink': '#b0135c',
    '--accent-line': 'rgba(216,27,114,0.35)',
    '--cloud': '#3e6fb0',
    '--cloud-line': 'rgba(62,111,176,0.28)',
    '--advance': '#2e9b6a',
    '--retry': '#c98a1b',
    '--replan': '#d2453a',
    '--hw-bg': '#16161a',
    '--hw-ink': '#fafaf7',
  },
  dark: {
    '--bg': '#0c0c0d',
    '--surface': '#141416',
    '--ink': '#ededef',
    '--ink-2': '#a1a1a9',
    '--ink-3': '#6e6e76',
    '--hairline': 'rgba(255,255,255,0.08)',
    '--hairline-2': 'rgba(255,255,255,0.13)',
    '--hairline-3': 'rgba(255,255,255,0.22)',
    '--accent': '#ff5aa8',
    '--accent-ink': '#ff7dba',
    '--accent-line': 'rgba(255,90,168,0.42)',
    '--cloud': '#7ea6e6',
    '--cloud-line': 'rgba(126,166,230,0.3)',
    '--advance': '#4cc38e',
    '--retry': '#e0a83f',
    '--replan': '#f06a5e',
    '--hw-bg': '#ededef',
    '--hw-ink': '#0c0c0d',
  },
} as const;

export type StaticTheme = keyof typeof THEME_VARS;

const kindColor: Record<EdgeKind, string> = {
  data: 'var(--a-edge)',
  memory: 'var(--a-mem)',
  advance: 'var(--advance)',
  retry: 'var(--retry)',
  replan: 'var(--replan)',
  env: 'var(--a-env)',
};
const flowColor: Record<EdgeKind, string> = {
  data: 'var(--accent)',
  memory: 'var(--cloud)',
  advance: 'var(--advance)',
  retry: 'var(--retry)',
  replan: 'var(--replan)',
  env: 'var(--ink-3)',
};

export type ArchVisual = {
  focusNodes?: Set<string> | null;
  focusEdges?: Set<string> | null;
  hotEdge?: string | null;
  hotNode?: string | null;
  selected?: string | null;
  pulse?: { id: string; n: number } | null;
};

type Props = {
  layout: LayoutId;
  lang: Lang;
  idPrefix: string;
  visual?: ArchVisual;
  interactive?: boolean;
  onEnter?: (id: string) => void;
  onLeave?: () => void;
  onSelect?: (id: string) => void;
  particleRef?: Ref<SVGGElement>;
  staticTheme?: StaticTheme;
  className?: string;
};

/** Width of a 10px mono label: Latin glyphs are 0.605 em, CJK glyphs full-width. */
const monoWidth = (s: string) => textWidth(s, 10, 0.605);

const ARIA: Record<Lang, string> = {
  en: 'System architecture: memory initialisation, VLM planning and grounding, visual-prompted motor skills, and closed-loop verification with advance, retry and re-plan branches.',
  zh: '系统架构：记忆初始化、VLM 规划与定位、视觉提示电机技能，以及包含推进、重试和重规划分支的闭环校验。',
};

function Badge({ x, y, n }: { x: number; y: number; n: number }) {
  return (
    <g className="badge" aria-hidden="true">
      <circle cx={x} cy={y} r={8.5} />
      <text x={x} y={y + 3.4} textAnchor="middle">
        {n}
      </text>
    </g>
  );
}

function NodeBody({ spec, r, layout, lang }: { spec: NodeSpec; r: Rect; layout: LayoutId; lang: Lang }) {
  const pad = 12;
  if (spec.lane === 'io') {
    if (layout === 'wide' && spec.rows) {
      return (
        <>
          <text className="title" x={r.x + pad} y={r.y + 24}>
            {tr(spec.title, lang)}
          </text>
          {spec.rows.map((row) => (
            <g key={row.wideY}>
              <text className="row mono" x={r.x + pad} y={row.wideY + 3.5}>
                {tr(row.label, lang)}
              </text>
              <line className="row-tick" x1={r.x + r.w - 10} x2={r.x + r.w} y1={row.wideY} y2={row.wideY} />
            </g>
          ))}
        </>
      );
    }
    return (
      <>
        <text className="title" x={r.x + pad} y={r.y + 23}>
          {tr(spec.title, lang)}
        </text>
        <text className="sub mono" x={r.x + pad} y={r.y + 41}>
          {tr(spec.sub, lang)}
        </text>
      </>
    );
  }

  const titleY = spec.chips ? r.y + 24 : r.y + r.h / 2 - 3;
  const subY = spec.chips ? r.y + 40 : r.y + r.h / 2 + 14;
  return (
    <>
      <text className="title" x={r.x + pad} y={titleY}>
        {tr(spec.title, lang)}
      </text>
      <text className="sub mono" x={r.x + pad} y={subY}>
        {tr(spec.sub, lang)}
      </text>
      {spec.id === 'reticle' && (
        <g className="reticle-icon" aria-hidden="true">
          <circle cx={r.x + r.w - 22} cy={r.y + r.h / 2} r={9} />
          <line x1={r.x + r.w - 22} x2={r.x + r.w - 22} y1={r.y + r.h / 2 - 13} y2={r.y + r.h / 2 + 13} />
          <line x1={r.x + r.w - 35} x2={r.x + r.w - 9} y1={r.y + r.h / 2} y2={r.y + r.h / 2} />
        </g>
      )}
      {spec.chips && (
        <g aria-hidden="true">
          {(() => {
            let cx = r.x + pad;
            return spec.chips.map((c) => {
              const w = monoWidth(c) + 16;
              const el = (
                <g className="chip" key={c}>
                  <rect x={cx} y={r.y + r.h - 28} width={w} height={18} rx={9} />
                  <text className="mono" x={cx + w / 2} y={r.y + r.h - 15.5} textAnchor="middle">
                    {c}
                  </text>
                </g>
              );
              cx += w + 6;
              return el;
            });
          })()}
        </g>
      )}
    </>
  );
}

export default function ArchSVG({
  layout,
  lang,
  idPrefix,
  visual = {},
  interactive = false,
  onEnter,
  onLeave,
  onSelect,
  particleRef,
  staticTheme,
  className,
}: Props) {
  const L = layouts[layout];
  const [vw, vh] = L.viewBox;
  const { focusNodes, focusEdges, hotEdge, hotNode, selected, pulse } = visual;
  const dimNode = (id: string) => (focusNodes ? !focusNodes.has(id) : false);
  const dimEdge = (id: string) => (focusEdges ? !focusEdges.has(id) && hotEdge !== id : false);

  const handlers = (id: string) =>
    interactive
      ? {
          tabIndex: 0,
          role: 'button' as const,
          onMouseEnter: () => onEnter?.(id),
          onMouseLeave: () => onLeave?.(),
          onFocus: () => onEnter?.(id),
          onBlur: () => onLeave?.(),
          onClick: () => onSelect?.(id),
          onKeyDown: (e: React.KeyboardEvent) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              onSelect?.(id);
            }
          },
        }
      : {};

  const styleText = staticTheme
    ? `.arch-svg{${Object.entries(THEME_VARS[staticTheme])
        .map(([k, v]) => `${k}:${v}`)
        .join(';')}}` + ARCH_CSS
    : null;

  const kinds: EdgeKind[] = ['data', 'memory', 'advance', 'retry', 'replan', 'env'];

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox={`0 0 ${vw} ${vh}`}
      width={staticTheme ? vw : undefined}
      height={staticTheme ? vh : undefined}
      className={`arch-svg ${className ?? ''}`}
      lang={htmlLang[lang]}
      role={interactive ? 'group' : 'img'}
      aria-label={ARIA[lang]}
    >
      {styleText && <style dangerouslySetInnerHTML={{ __html: styleText }} />}
      <defs>
        {kinds.map((k) => (
          <marker
            key={k}
            id={`${idPrefix}-arrow-${k}`}
            viewBox="0 0 10 10"
            refX="8.5"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path d="M1 1.5 L8.5 5 L1 8.5" fill="none" style={{ stroke: kindColor[k] }} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </marker>
        ))}
      </defs>
      {staticTheme && <rect x="0" y="0" width={vw} height={vh} style={{ fill: 'var(--bg)' }} />}

      <g className={interactive ? 'interactive' : undefined}>
        {/* Lanes */}
        {L.lanes?.map((lane) => (
          <g key={lane.id} aria-hidden="true">
            <rect
              className={lane.id === 'cloud' ? 'lane-cloud-band' : 'lane-local-band'}
              x={lane.rect.x}
              y={lane.rect.y}
              width={lane.rect.w}
              height={lane.rect.h}
              rx={14}
            />
            <text className="lane-label mono" x={lane.labelAt[0]} y={lane.labelAt[1]}>
              {tr(lane.label, lang)}
            </text>
          </g>
        ))}

        {/* Stage headers */}
        {L.stages.map((s) => (
          <text key={s.x * 1000 + s.y} className="stage mono" x={s.x} y={s.y} textAnchor={s.anchor} aria-hidden="true">
            {tr(s.label, lang)}
          </text>
        ))}

        {/* Working-memory bus */}
        <g
          className={`bus ${dimNode('bus') ? 'is-dim' : ''}`}
          aria-label={`${tr(memoryBus.title, lang)}: ${tr(memoryBus.sub, lang)}`}
          {...handlers('bus')}
        >
          <rect className="bus-bg" x={L.bus.x} y={L.bus.y} width={L.bus.w} height={L.bus.h} rx={Math.min(L.bus.w, L.bus.h) / 2} />
          {L.busLabelAt ? (
            <text className="mono" x={L.busLabelAt[0]} y={L.busLabelAt[1] + 3.5}>
              {tr(memoryBus.label, lang)}
            </text>
          ) : (
            <text
              className="mono"
              x={0}
              y={0}
              textAnchor="middle"
              transform={`translate(${L.bus.x + L.bus.w / 2 + 3.5} ${L.bus.y + L.bus.h * 0.62}) rotate(-90)`}
              style={{ fontSize: 9 }}
            >
              {tr(memoryBus.short, lang)}
            </text>
          )}
        </g>

        {/* Edges */}
        {edges.map((e) => {
          const pts = e.path[layout];
          if (!pts) return null;
          const d = orthPath(pts);
          const hot = hotEdge === e.id || (focusEdges?.has(e.id) && !!focusNodes);
          const lab = e.labelAt?.[layout];
          const text = e.label ? tr(e.label, lang) : '';
          const tw = monoWidth(text);
          return (
            <g
              key={e.id}
              className={`edge k-${e.kind} ${dimEdge(e.id) ? 'is-dim' : ''} ${hot ? 'is-hot' : ''}`}
              aria-hidden="true"
            >
              <path className="base" d={d} style={{ stroke: kindColor[e.kind] }} markerEnd={`url(#${idPrefix}-arrow-${e.kind})`} />
              <path className="flow" d={d} style={{ stroke: flowColor[e.kind] }} />
              {lab && text && (
                <g className="elabel">
                  <rect
                    x={lab[0] - tw / 2 - 8}
                    y={lab[1] - 10}
                    width={tw + 16}
                    height={20}
                    rx={10}
                    style={{ stroke: e.kind === 'data' || e.kind === 'env' ? 'var(--hairline-2)' : kindColor[e.kind] }}
                  />
                  <text
                    className="mono"
                    x={lab[0]}
                    y={lab[1] + 3.5}
                    textAnchor="middle"
                    style={{ fill: e.kind === 'data' || e.kind === 'env' ? 'var(--ink-2)' : kindColor[e.kind] }}
                  >
                    {text}
                  </text>
                </g>
              )}
            </g>
          );
        })}

        {/* Nodes */}
        {nodes.map((n) => {
          const r = L.nodes[n.id];
          if (!r) return null;
          const cls = [
            'node',
            `lane-${n.lane}`,
            n.id === 'skill' || n.id === 'reticle' ? 'is-key' : '',
            dimNode(n.id) ? 'is-dim' : '',
            hotNode === n.id ? 'is-hot' : '',
            selected === n.id ? 'is-selected' : '',
            pulse?.id === n.id ? 'is-pulse' : '',
          ]
            .filter(Boolean)
            .join(' ');
          return (
            <g
              key={pulse?.id === n.id ? `${n.id}-${pulse.n}` : n.id}
              className={cls}
              aria-label={`${tr(n.title, lang)}: ${tr(n.sub, lang)}`}
              {...handlers(n.id)}
            >
              <rect className="bg" x={r.x} y={r.y} width={r.w} height={r.h} rx={10} />
              <NodeBody spec={n} r={r} layout={layout} lang={lang} />
              {n.vlm?.map((v, i) => (
                <Badge key={v} n={v} x={r.x + r.w - 16 - i * 21} y={r.y} />
              ))}
            </g>
          );
        })}

        {/* Playback particle */}
        {particleRef && (
          <g ref={particleRef} className="particle" style={{ opacity: 0 }} aria-hidden="true">
            <circle className="halo" r={10} />
            <circle className="core" r={4} />
          </g>
        )}
      </g>
    </svg>
  );
}
