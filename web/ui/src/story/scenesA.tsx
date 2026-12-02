// Scenes 0-4: the hook, tokens, the cable, the weights in memory, the speed limit.
import { createEffect, createMemo, createSignal, For, Index, onCleanup, onMount } from "solid-js";
import { taps } from "../data";
import { SNum } from "./num";
import type { SceneDef, SceneProps } from "./types";
import { ease, fmtInt, lerp, paintWeights, seg, story, WCOLS, weightAt, WROWS } from "./util";

/** width and height of an element, kept up to date */
export function useSize(el: () => HTMLElement | undefined) {
  const [size, setSize] = createSignal({ w: 0, h: 0 });
  onMount(() => {
    const e = el();
    if (!e) return;
    const ro = new ResizeObserver(() => setSize({ w: e.clientWidth, h: e.clientHeight }));
    ro.observe(e);
    onCleanup(() => ro.disconnect());
  });
  return size;
}

// ------------------------------------------------------------------ 0: hook
function HookView(p: SceneProps) {
  let box!: HTMLDivElement;
  let cv!: HTMLCanvasElement;
  const size = useSize(() => box);
  onMount(() => paintWeights(cv, WCOLS, WROWS));
  // Scrolling zooms out of the patch of real weights, about a fixed point right of the caption.
  const transform = createMemo(() => {
    const { w, h } = size();
    if (!w || !h) return "";
    const s0 = Math.max(w / WCOLS, h / WROWS);                 // the whole patch, covering the screen
    const S = s0 * lerp(6.5, 1.25, ease(seg(p.t(), 0, 0.92)));
    const fx = w * 0.7, fy = h * 0.5;                           // this screen point stays put
    const ox = (w - WCOLS * s0) / 2, oy = (h - WROWS * s0) / 2;
    const px = (fx - ox) / s0, py = (fy - oy) / s0;             // the weight under it
    return `translate(${fx - px * S}px, ${fy - py * S}px) scale(${S})`;
  });
  const vs = () => ease(seg(p.t(), 0.42, 0.56));
  return (
    <div ref={box} style={{ position: "absolute", inset: 0 }}>
      <canvas class="field" ref={cv} style={{ width: `${WCOLS}px`, height: `${WROWS}px`, transform: transform() }} />
      <div class="legend">
        <span>Every square is one real weight of the model:</span>
        <span><i class="trit neg" /> −1</span><span><i class="trit zero" /> 0</span><span><i class="trit pos" /> +1</span>
      </div>
      <table class="versus" style={{ opacity: vs(), transform: `translateY(calc(-50% + ${(1 - vs()) * 40}px))`, visibility: vs() > 0 ? "visible" : "hidden" }}>
        <thead><tr><th /><th>A cloud chatbot</th><th>This board</th></tr></thead>
        <tbody>
          <tr><th>Where it thinks</th><td>racks of graphics cards in a data centre</td><td>one chip, on the board beside you</td></tr>
          <tr><th>Internet</th><td>required</td><td>none</td></tr>
          <tr><th>Power</th><td>hundreds of watts for each graphics card</td><td>what one USB port can supply</td></tr>
          <tr><th>The model</th><td>far larger</td><td>2.4 billion weights, all stored on the board</td></tr>
          <tr><th>How clever</th><td>much cleverer</td><td>short factual answers, sometimes wrong</td></tr>
          <tr><th>Speed</th><td>faster</td><td>7 to 8 tokens a second, a little faster than you read</td></tr>
        </tbody>
      </table>
    </div>
  );
}

const hook: SceneDef = {
  key: "hook", title: "A chatbot that runs on this table", world: "paper",
  beats: [
    { at: 0, body: () => (<>
      <p>Most chatbots answer from a data centre full of graphics cards. This one answers from the small board next to this laptop.</p>
      <p class="go">Scroll to follow one question through it.</p></>) },
    { at: 0.42, body: () => (<>
      <p>It is smaller and slower than the chatbots you know. What is unusual is where it runs.</p>
      <p class="go">Keep scrolling: the question is about to leave the laptop.</p></>) },
  ],
  View: HookView,
};

// ------------------------------------------------------------------ 1: tokens
const PROMPT = story.prompt;
const START = [0, 1, 2];                                    // <|begin_of_text|> User :
const END = [PROMPT.length - 4, PROMPT.length - 3, PROMPT.length - 2, PROMPT.length - 1]; // <|eot_id|> Assistant : space
const WORDS = PROMPT.map((_, i) => i).filter((i) => !START.includes(i) && !END.includes(i));
const label = (s: string) => (s === " " ? "space" : s.replace(/^ /, ""));

function Tile(props: { i: number; mark?: boolean; k: number; id: number }) {
  const pc = PROMPT[props.i];
  return (
    <span class="tile" classList={{ mark: props.mark }}
          style={{ opacity: props.k, transform: `translateY(${(1 - props.k) * -18}px)`, visibility: props.k > 0 ? "visible" : "hidden" }}>
      <span class="tx" classList={{ word: pc.text === " " }}>{label(pc.text)}</span>
      <span class="id" style={{ color: `rgba(20,20,20,${props.id})` }}>{pc.id}</span>
    </span>
  );
}

function TokensView(p: SceneProps) {
  const q = story.question;
  const typed = () => Math.round(seg(p.t(), 0.02, 0.17) * q.length);
  const tileK = (i: number) => {
    const w = WORDS.indexOf(i);
    if (w >= 0) return ease(seg(p.t(), 0.22 + w * 0.018, 0.28 + w * 0.018));
    const s = START.indexOf(i);
    if (s >= 0) return ease(seg(p.t(), 0.36 + s * 0.02, 0.42 + s * 0.02));
    return ease(seg(p.t(), 0.4 + END.indexOf(i) * 0.02, 0.46 + END.indexOf(i) * 0.02));
  };
  const idK = (i: number) => seg(p.t(), 0.5 + i * 0.012, 0.55 + i * 0.012);
  const cmd = story.command;
  const cmdN = () => Math.round(seg(p.t(), 0.8, 0.96) * cmd.length);
  const cmdK = () => seg(p.t(), 0.77, 0.81);
  return (
    <div class="tk">
      <div class="tk-in" style={{ opacity: lerp(1, 0.45, seg(p.t(), 0.22, 0.3)) }}>
        <span class="lbl">typed on the laptop</span>
        <div class="box">{q.slice(0, typed())}<i class="caret" classList={{ blink: typed() === 0 || typed() === q.length }}
             style={{ visibility: p.t() < 0.22 ? "visible" : "hidden" }} /></div>
      </div>
      <div class="tk-rows">
        <div class="tk-row"><For each={START}>{(i) => <Tile i={i} mark k={tileK(i)} id={idK(i)} />}</For></div>
        <div class="tk-row"><For each={WORDS}>{(i) => <Tile i={i} k={tileK(i)} id={idK(i)} />}</For></div>
        <div class="tk-row"><For each={END}>{(i) => <Tile i={i} mark k={tileK(i)} id={idK(i)} />}</For></div>
      </div>
      <div class="tk-cmd" style={{ opacity: cmdK(), visibility: cmdK() > 0 ? "visible" : "hidden" }}>
        <span class="lbl">sent down the cable to the board</span>
        <div class="strip">
          <span>{cmd.slice(0, cmdN())}</span>
          <span class="cur">{cmdN() < cmd.length ? cmd[cmdN()] : "⏎"}</span>
          <span class="rest">{cmd.slice(cmdN() + 1)}</span>
        </div>
      </div>
    </div>
  );
}

const tokens: SceneDef = {
  key: "tokens", title: "Your question becomes 14 numbers", world: "paper",
  beats: [
    { at: 0, body: () => <p>You type a question on the laptop.</p> },
    { at: 0.22, body: () => (<>
      <p>The laptop cuts it into <b>tokens</b>: common words and pieces of words. Most tokens include the space in
        front of the word.</p>
      <p>Then it adds the markers the model was trained with: where the conversation starts, who is speaking, and
        that it is now the model's turn to answer.</p></>) },
    { at: 0.5, body: () => (
      <p>Each token is swapped for its row number in the model's list of {fmtInt(story.vocab)} tokens.
        “France” is number {story.beat.token_id}. The model never sees letters, only these numbers.</p>) },
    { at: 0.77, body: () => (
      <p>Fourteen numbers on one line. <b>That is the laptop's whole contribution.</b> Everything after this
        happens on the board.</p>) },
  ],
  View: TokensView,
};

// ------------------------------------------------------------------ 2: the cable
const LINE = story.command + "\n";
const BW = 11;                 // width of one bit in the drawing
const X0 = 205, X1 = 805;      // the stretch of cable the pulses ride on
const bitAt = (k: number) => {
  const pos = k % 10, code = LINE.charCodeAt(Math.floor(k / 10));
  return pos === 0 ? 0 : pos === 9 ? 1 : (code >> (pos - 1)) & 1;
};
const showChar = (ch: string) => (ch === "\n" ? "⏎" : ch === " " ? "␣" : ch);

function CableView(p: SceneProps) {
  const sent = () => seg(p.t(), 0.12, 0.74) * LINE.length;     // characters sent so far (fractional)
  const cur = () => Math.min(LINE.length - 1, Math.floor(sent()));
  const bits = () => sent() * 10;
  const wave = createMemo(() => {
    const B = bits(), hi = 196, lo = 262;
    let d = "", prev = -1;
    for (let k = Math.floor(B) - 1; k >= 0; k--) {
      const x = X0 + (B - k - 1) * BW;
      if (x > X1) break;
      const y = bitAt(k) ? hi : lo;
      d += prev < 0 ? `M${x.toFixed(1)},${y}` : `L${x.toFixed(1)},${prev}L${x.toFixed(1)},${y}`;
      d += `L${Math.min(X1, x + BW).toFixed(1)},${y}`;
      prev = y;
    }
    return d;
  });
  const frames = createMemo(() => {                              // one label per character on the cable
    const B = bits(), out: { x: number; ch: string }[] = [];
    for (let c = cur(); c >= 0; c--) {
      const x = X0 + (B - (c * 10 + 5)) * BW;
      if (x > X1 - 40) break;
      if (x > X0 + 40) out.push({ x, ch: showChar(LINE[c]) });
    }
    return out;
  });
  const done = () => seg(p.t(), 0.76, 0.84);
  const ch = () => LINE[cur()];
  const code = () => LINE.charCodeAt(cur());
  return (
    <svg viewBox="0 0 1000 720" role="img" aria-label="The question travels down the serial cable one character at a time">
      {/* the line being sent */}
      <text x="30" y="60" class="m" font-size="19.5">
        <tspan fill="var(--dim)">{LINE.slice(0, cur()).replace("\n", "")}</tspan>
        <tspan fill="var(--amber)" font-weight="500">{showChar(ch())}</tspan>
        <tspan>{LINE.slice(cur() + 1).replace("\n", "⏎")}</tspan>
      </text>
      <text x="30" y="92" font-size="16" class="dim">the line the laptop sends: G for “generate”, at most 64 tokens, then the 14 numbers</text>

      {/* laptop, cable, board */}
      <g fill="none" stroke="var(--fg)" stroke-width="4">
        <rect x="52" y="250" width="124" height="86" />
        <path d="M30,356 H198 L186,336 H42 Z" />
        <rect x="826" y="232" width="150" height="124" />
        <rect x="872" y="268" width="56" height="56" fill="var(--red)" stroke="var(--red)" />
      </g>
      <text x="114" y="388" text-anchor="middle" font-size="16" font-weight="700">laptop</text>
      <text x="901" y="388" text-anchor="middle" font-size="16" font-weight="700">the board</text>
      <line x1={X0 - 8} y1="300" x2={X1 + 20} y2="300" stroke="var(--dim)" stroke-width="7" />
      <path d={wave()} fill="none" stroke="var(--amber)" stroke-width="3.5" stroke-linejoin="miter" />
      <For each={frames()}>{(f) => (
        <text x={f.x} y="182" text-anchor="middle" class="m" font-size="17" fill="var(--amber)">{f.ch}</text>
      )}</For>
      <text x={X0} y="150" font-size="15.5" class="dim">pulses on the wire, newest on the left</text>

      {/* the character being sent, as its ten pulses */}
      <g opacity={1 - done()}>
        <text x="60" y="520" class="d" font-size={/[ \n]/.test(ch()) ? "34" : "92"}>{ch() === " " ? "space" : ch() === "\n" ? "enter" : ch()}</text>
        <text x="196" y="486" font-size="17" class="dim">character code</text>
        <text x="196" y="520" class="n" font-size="38" fill="var(--amber)">{code()}</text>
        <Index each={Array.from({ length: 10 })}>{(_, k) => {
          const v = () => (k === 0 ? 0 : k === 9 ? 1 : (code() >> (k - 1)) & 1);
          const live = () => Math.floor((sent() - cur()) * 10) === k && sent() < LINE.length;
          return (
            <g transform={`translate(${330 + k * 62},452)`}>
              <rect width="54" height="74" fill={v() ? "var(--amber)" : "none"} stroke={live() ? "var(--red)" : "var(--amber)"} stroke-width={live() ? 5 : 2.5} />
              <text x="27" y="48" text-anchor="middle" class="n" font-size="36" fill={v() ? "var(--night)" : "var(--amber)"}>{v()}</text>
              <text x="27" y="96" text-anchor="middle" font-size="13" class="dim">{k === 0 ? "start" : k === 9 ? "stop" : `bit ${k - 1}`}</text>
            </g>
          );
        }}</Index>
        <text x="330" y="436" font-size="15" class="dim">sent left to right: a start pulse, the code's eight bits, a stop pulse</text>

        <text x="60" y="640" class="n" font-size="50" fill="var(--amber)">{Math.min(LINE.length, Math.floor(sent()))}</text>
        <text x="64" y="668" font-size="15" class="dim">of {LINE.length} characters sent</text>
        <text x="330" y="640" class="n" font-size="50" fill="var(--amber)"><SNum v={((Math.min(LINE.length, sent()) * 10) / 115.2).toFixed(1)} /></text>
        <text x="334" y="668" font-size="15" class="dim">thousandths of a second</text>
      </g>

      <g opacity={done()}>
        <text x="60" y="478" class="d" font-size="40">The whole question took</text>
        <text x="60" y="528" class="d" font-size="40" fill="var(--amber)">6 thousandths of a second.</text>
        <text x="60" y="594" font-size="21">The model itself is 782 MiB. Sent down this cable, it would take</text>
        <text x="60" y="644" class="d" font-size="40" fill="var(--amber)">19.8 hours.</text>
        <text x="60" y="684" font-size="21">So it never travels. It already lives on the board.</text>
      </g>
    </svg>
  );
}

const cable: SceneDef = {
  key: "cable", title: "Across the only cable", world: "night",
  beats: [
    { at: 0, body: () => <p>The 14 numbers leave the laptop as one line of plain text, down the USB cable.</p> },
    { at: 0.12, body: () => (
      <p>It is a serial link, the simplest kind there is: one character at a time, each one sent as ten pulses.
        115,200 pulses fit in a second, so about 11,500 characters.</p>) },
    { at: 0.76, body: () => (
      <p>That is slow, and it does not matter. A question is about 70 characters and each token of the answer
        comes back as about 12. <b>The model's weights never cross this cable.</b> Our first design did send its
        matrices this way, and needed 519 seconds for every token.</p>) },
  ],
  View: CableView,
};

// ------------------------------------------------------------------ 3: memory
const INK = "#141414", PAPER = "#f4f0e6", RED = "#ce341c";

function MemoryView(p: SceneProps) {
  let cv!: HTMLCanvasElement;
  let frame!: HTMLDivElement;
  let off: HTMLCanvasElement | undefined;
  const size = useSize(() => frame);
  const cols = () => Math.round(8 * Math.pow(WCOLS / 8, ease(seg(p.t(), 0.04, 0.58))));   // 8 ... 320 across
  const inView = () => cols() * Math.round((cols() * 9) / 16);
  createEffect(() => {
    if (!p.on()) return;
    const n = cols();
    const { w, h } = size();
    if (!w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (cv.width !== Math.round(w * dpr)) cv.width = Math.round(w * dpr);
    if (cv.height !== Math.round(h * dpr)) cv.height = Math.round(h * dpr);
    const ctx = cv.getContext("2d")!;
    const cell = cv.width / n, rows = Math.ceil(cv.height / cell);
    if (cell < 5) {                                  // far out: one pixel per weight, scaled up
      off ??= document.createElement("canvas");
      paintWeights(off, n, rows);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, n, rows, 0, 0, n * cell, rows * cell);
      return;
    }
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, cv.width, cv.height);
    const gap = cell > 14 ? Math.max(1, cell * 0.04) : 0;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `500 ${cell * 0.34}px "IBM Plex Mono", monospace`;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) {
        const v = weightAt(c, r);
        if (v !== 0) { ctx.fillStyle = v > 0 ? RED : INK; ctx.fillRect(c * cell + gap, r * cell + gap, cell - 2 * gap, cell - 2 * gap); }
        else if (gap) { ctx.strokeStyle = "#cfc8b6"; ctx.lineWidth = gap; ctx.strokeRect(c * cell + gap, r * cell + gap, cell - 2 * gap, cell - 2 * gap); }
        if (cell > 34 * dpr) {
          ctx.fillStyle = v === 0 ? INK : PAPER;
          ctx.fillText(v > 0 ? "+1" : v < 0 ? "−1" : "0", (c + 0.5) * cell, (r + 0.52) * cell);
        }
      }
    }
  });
  const total = () => seg(p.t(), 0.6, 0.68);
  const sizes = () => seg(p.t(), 0.8, 0.88);
  const grow = () => ease(seg(p.t(), 0.82, 0.95));
  return (
    <div class="mem">
      <div class="frame" ref={frame}><canvas ref={cv} /></div>
      <div class="line">
        <b class="dots">{fmtInt(inView())}</b><span>weights in view</span>
        <span class="total" style={{ opacity: total() }}>
          <span>× 36,000 screens like this =</span><b class="dots">2,084,044,800</b><span>in the model's 30 layers</span>
        </span>
      </div>
      <div class="sizes" style={{ opacity: sizes() }}>
        <div class="bar"><span>as ordinary 16-bit numbers: 4.8 GB</span><span><i style={{ width: "100%", transform: `scaleX(${grow()})` }} /></span></div>
        <div class="bar ok"><span>as stored on this board: 782 MiB</span><span><i style={{ width: "17%", transform: `scaleX(${grow()})` }} /></span></div>
        <div class="gb">the board's memory: 1 GB</div>
      </div>
    </div>
  );
}

const memory: SceneDef = {
  key: "memory", title: "Where the model lives", world: "night",
  beats: [
    { at: 0, body: () => (<>
      <p>Now we are inside the board's memory chip. A language model is a long list of numbers called weights.
        This one is special: every weight is one of just three values.</p>
      <p><i class="trit neg" /> −1 &nbsp; <i class="trit zero" /> 0 &nbsp; <i class="trit pos" /> +1</p></>) },
    { at: 0.3, body: () => (
      <p>These are real. You are looking at a patch of one matrix from the model's first layer, decoded by this
        page the same way the FPGA decodes it. About half of all its weights are zero.</p>) },
    { at: 0.6, body: () => (
      <p>A full screen is 57,600 weights. The 30 layers of the model hold 2,084,044,800 of them.</p>) },
    { at: 0.8, body: () => (
      <p>Three values take very little room. Stored as ordinary 16-bit numbers this model would need 4.8 GB and
        would not fit. Stored the way we do it, everything the board needs is 782 MiB.</p>) },
  ],
  View: MemoryView,
};

// ------------------------------------------------------------------ 4: the speed limit
function LimitView(p: SceneProps) {
  const sub = () => ease(seg(p.t(), 0.3, 0.38));
  const res = () => seg(p.t(), 0.38, 0.5);
  const show = () => seg(p.t(), 0.55, 0.6);
  const grow = () => ease(seg(p.t(), 0.58, 0.76));
  const max = taps[taps.length - 1].gbs;
  const gbs = (v: number) => (v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : fmtInt(v));
  return (
    <div class="lim">
      <svg class="eq" viewBox="0 0 1000 230" role="img" aria-label="tokens a second is about memory read speed divided by bytes per token: 4.05 GB/s over 490 MB, about 8.3">
        <text x="0" y="128" class="d" font-size="30">tokens a second ≈</text>
        <line x1="318" y1="116" x2="758" y2="116" stroke="var(--fg)" stroke-width="5" />
        <g opacity={1 - sub()} text-anchor="middle">
          <text x="538" y="92" font-size="27" font-weight="600">how fast the memory can be read</text>
          <text x="538" y="160" font-size="27" font-weight="600">bytes needed for one token</text>
        </g>
        <g opacity={sub()} text-anchor="middle">
          <text x="538" y="94" class="d" font-size="36" fill="var(--amber)">4.05 GB a second</text>
          <text x="538" y="164" class="d" font-size="36" fill="var(--amber)">490 MB</text>
        </g>
        <g opacity={seg(p.t(), 0.36, 0.4)}>
          <text x="782" y="140" class="d" font-size="40">=</text>
          <text x="830" y="152" class="n" font-size="86" fill="var(--amber)"><SNum v={(8.3 * ease(res())).toFixed(1)} /></text>
        </g>
        <text x="0" y="214" font-size="19" class="dim" opacity={seg(p.t(), 0.42, 0.48)}>
          the most passes over the weights this board can make in a second, and so (without tricks) its top speed
        </text>
      </svg>
      <div class="taps" style={{ opacity: show(), visibility: show() > 0 ? "visible" : "hidden" }}>
        <For each={taps}>{(r, i) => (
          <div class="tap" classList={{ us: i() === 0 }}>
            <span><b>{r.who}</b><small>{r.what}</small></span>
            <span class="w"><i style={{ width: `${(r.gbs / max) * 80 * grow()}%` }} /><em>{gbs(r.gbs * grow())} GB/s</em></span>
          </div>
        )}</For>
      </div>
      <p class="punch" style={{ opacity: seg(p.t(), 0.82, 0.88) }}>
        The board's memory is <i>18 times slower</i> than this laptop's. Its answers come only <i>3.4 times slower</i>.
      </p>
    </div>
  );
}

const limit: SceneDef = {
  key: "limit", title: "The speed limit is memory, not maths", world: "night",
  beats: [
    { at: 0, body: () => (
      <p>Here is the catch that shapes the whole design. To write one token, the model has to use <b>every weight
        once</b>. So the board must read all of them out of memory again for every single token.</p>) },
    { at: 0.3, body: () => (
      <p>That turns speed into plumbing. This memory chip can deliver about 4 GB a second, and one token needs
        490 MB. However clever the logic, about 8 passes a second is the ceiling.</p>) },
    { at: 0.55, body: () => (
      <p>Every computer that runs a language model hits the same wall. The others simply have a wider tap: a
        graphics card reads its memory about 240 times faster than this board can.</p>) },
    { at: 0.82, body: () => (
      <p>So the job was to waste nothing. The engine in the next scenes reads this memory at 95% of the chip's
        top speed. This laptop, running Microsoft's own software for the same model, writes 28 tokens a second.</p>) },
  ],
  View: LimitView,
};

export const scenesA: SceneDef[] = [hook, tokens, cable, memory, limit];
