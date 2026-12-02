// Scenes 5-9: the four doors to memory, one clock tick inside an engine, a whole pass,
// picking the token, and the trip back to the laptop.
import { createMemo, For, Index, Show } from "solid-js";
import { SNum } from "./num";
import type { SceneDef, SceneProps } from "./types";
import { clamp, ease, paintWeights, seg, story, unpackT5 } from "./util";

const fmtSigned = (v: number) => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0");

// ------------------------------------------------------------------ 5: four doors
let memTexture = "";
function weightTexture() {
  if (!memTexture) {
    const c = document.createElement("canvas");
    paintWeights(c, 35, 80);
    memTexture = c.toDataURL();
  }
  return memTexture;
}

function PipesView(p: SceneProps) {
  const ys = [170, 290, 410, 530];
  const flow = () => (p.on() && p.t() > 0.05 ? p.clock() : 0);
  const bx = (u: number, k: number) => 196 + ((flow() * 200 + k * 100 + u * 27) % 400);
  const b = () => seg(p.t(), 0.22, 0.28);
  const b2 = () => seg(p.t(), 0.32, 0.38);
  const c = (i: number) => seg(p.t(), 0.45 + i * 0.055, 0.49 + i * 0.055);
  const d = () => seg(p.t(), 0.755, 0.8);
  return (
    <svg viewBox="0 0 1000 720" role="img" aria-label="Four 64-bit ports connect the memory chip to four engines in the FPGA">
      <defs><clipPath id="pipeclip"><rect x="204" y="0" width="392" height="720" /></clipPath></defs>

      {/* the memory chip, with a little of what it holds */}
      <rect x="30" y="110" width="170" height="480" fill="var(--bg)" stroke="var(--fg)" stroke-width="4" />
      <text x="44" y="146" class="d" font-size="21">memory chip</text>
      <text x="44" y="170" font-size="15.5" class="dim">1 GB. Top speed:</text>
      <text x="44" y="204" class="n" font-size="30" fill="var(--amber)"><SNum v="4.27" /></text>
      <text x="124" y="204" font-size="15.5" class="dim">GB/s</text>
      <image href={weightTexture()} x="45" y="226" width="140" height="350" preserveAspectRatio="none" style={{ "image-rendering": "pixelated" }} />

      {/* the Zynq chip */}
      <rect x="262" y="62" width="712" height="556" fill="none" stroke="var(--dim)" stroke-width="2.5" stroke-dasharray="10 7" />
      <text x="278" y="88" font-size="16.5" class="dim">inside the Zynq chip</text>
      <text x="960" y="88" text-anchor="end" font-size="16.5" font-weight="700" fill="var(--red)">the four engines are the part we designed</text>

      <For each={ys}>{(y, u) => (
        <g>
          <rect x="200" y={y - 16} width="400" height="32" fill="var(--soft)" />
          <g clip-path="url(#pipeclip)">
            <For each={[0, 1, 2, 3]}>{(k) => (
              <g transform={`translate(${bx(u(), k)},${y - 10})`} opacity={p.t() > 0.05 ? 1 : 0.25}>
                <For each={[0, 1, 2, 3, 4, 5, 6, 7]}>{(j) => <rect x={j * 8} y="0" width="6.5" height="20" fill="var(--red)" />}</For>
              </g>
            )}</For>
          </g>
          <rect x="254" y={y - 26} width="16" height="52" fill="var(--fg)" />
          <text x="246" y={y - 30} text-anchor="end" font-size="14.5" class="dim">door {u()}</text>
          <rect x="600" y={y - 40} width="340" height="80" fill="var(--bg)" stroke="var(--red)" stroke-width="3.5" />
          <text x="618" y={y - 6} class="d" font-size="20">engine {u()}</text>
          <text x="618" y={y + 20} font-size="15.5" class="dim">takes a quarter of every matrix</text>
        </g>
      )}</For>

      {/* what a door is */}
      <g opacity={b()}>
        <path d="M300,132 v14 M300,139 H580 M580,132 v14" fill="none" stroke="var(--amber)" stroke-width="2.5" />
        <text x="300" y="124" font-size="16" fill="var(--amber)" font-weight="700">64 bits: 8 bytes on every tick</text>
      </g>
      <g opacity={b2()} font-size="16.5">
        <text x="290" y="236">the engine asks: “16 words, starting at this address”</text>
        <path d="M585,250 H296 m10,-6 l-10,6 l10,6" fill="none" stroke="var(--fg)" stroke-width="2" />
        <text x="290" y="356">the memory answers: 16 words, one per tick</text>
        <path d="M296,370 H585 m-10,-6 l10,6 l-10,6" fill="none" stroke="var(--fg)" stroke-width="2" />
        <text x="290" y="466">That etiquette is called AXI. Eight requests are kept</text>
        <text x="290" y="488">in flight at each door, so the memory never waits.</text>
      </g>

      {/* the sum */}
      <text x="30" y="662" class="d" font-size="27" opacity={c(0)}>4 doors</text>
      <text x="150" y="662" class="d" font-size="27" opacity={c(1)}>× 8 bytes</text>
      <text x="298" y="662" class="d" font-size="27" opacity={c(2)}>× 142,857,143 ticks a second</text>
      <text x="758" y="662" class="d" font-size="27" opacity={c(3)} fill="var(--red)">= 4.57 GB/s</text>
      <text x="30" y="700" font-size="18" opacity={c(3) * (1 - seg(p.t(), 0.72, 0.745))}>More than the memory's 4.27. The pipes are wider than the tap, so only the memory can hold us back.</text>
      <text x="30" y="700" font-size="18" opacity={d()} fill="var(--amber)" font-weight="700">On USB power the clock is turned down to 83 or 100 million ticks a second: 2.7 or 3.2 GB/s.</text>
    </svg>
  );
}

const pipes: SceneDef = {
  key: "pipes", title: "Four doors to the memory", world: "night",
  beats: [
    { at: 0, body: () => (
      <p>The FPGA part of the chip cannot touch the memory directly. The chip gives it exactly <b>four doors</b>,
        called HP ports. That is why there are four engines: one stands at each door.</p>) },
    { at: 0.22, body: () => (
      <p>Each door is 64 bits wide, so 8 bytes pass on every tick of the clock. <b>AXI</b> is only the etiquette
        at the door: the engine asks for 16 words from an address, and the memory sends them.</p>) },
    { at: 0.45, body: () => (
      <p>Four doors, 8 bytes each, 142,857,143 ticks a second: room for 4.57 GB a second. The memory tops out at
        4.27. The pipes were made wider than the tap on purpose.</p>) },
    { at: 0.75, body: () => (
      <p>One honest footnote. A USB port cannot power the board at that speed, so on USB the clock is turned
        down to between 83 and 100 MHz. It still writes 7 to 8 tokens a second; a 5 V supply would lift that
        to about 10.</p>) },
  ],
  View: PipesView,
};

// ------------------------------------------------------------------ 6: one tick
const BEAT = story.beat;
const RES = BEAT.w.map((w, k) => w * BEAT.x[k]);
const S4 = Array.from({ length: 10 }, (_, g) => RES.slice(g * 4, g * 4 + 4).reduce((a, v) => a + v, 0));
const S8 = Array.from({ length: 5 }, (_, h) => S4[2 * h] + S4[2 * h + 1]);
const TRIT_FILL = (w: number) => (w > 0 ? "#ce341c" : w < 0 ? "#141414" : "#f4f0e6");

function BeatView(p: SceneProps) {
  const card = (j: number) => ({ x: 16 + (j % 4) * 244, y: 46 + Math.floor(j / 4) * 196 });
  const x1 = (g: number) => 64 + g * 96.4;
  const x2 = (h: number) => 112.2 + h * 192.8;
  const r1 = () => seg(p.t(), 0.67, 0.72), r2 = () => seg(p.t(), 0.74, 0.79), r3 = () => seg(p.t(), 0.82, 0.87);
  return (
    <svg viewBox="0 0 1000 720" role="img" aria-label="One 64-bit word is decoded into 40 weights and summed against 40 inputs">
      <Index each={BEAT.bytes}>{(byte, j) => {
        const { x, y } = card(j);
        const digits = unpackT5(byte()).map((t) => t + 1).join(" ");
        const open = () => seg(p.t(), 0.17 + j * 0.02, 0.21 + j * 0.02);
        return (
          <g opacity={seg(p.t(), j * 0.012, 0.05 + j * 0.012)}>
            <rect x={x} y={y} width="230" height="182" fill="#f4f0e6" />
            <text x={x + 12} y={y + 22} font-size="14" fill="#55514a">byte {j}</text>
            <text x={x + 12} y={y + 56} class="n" font-size="38" fill="#141414">{byte()}</text>
            <g opacity={open()}>
              <text x={x + 218} y={y + 34} text-anchor="end" class="m" font-size="16.5" fill="#141414">{digits}</text>
              <text x={x + 218} y={y + 52} text-anchor="end" font-size="13" fill="#55514a">its five base-3 digits</text>
            </g>
            <For each={[0, 1, 2, 3, 4]}>{(k) => {
              const L = j * 5 + k, lx = x + 12 + k * 43;
              const w = BEAT.w[L], v = RES[L];
              const pop = () => ease(seg(p.t(), 0.18 + L * 0.0045, 0.22 + L * 0.0045));
              const inp = () => ease(seg(p.t(), 0.43 + L * 0.002, 0.47 + L * 0.002));
              const out = () => seg(p.t(), 0.52 + L * 0.002, 0.56 + L * 0.002);
              return (
                <g>
                  <rect x={lx + 17 - 17 * pop()} y={y + 82 - 17 * pop()} width={34 * pop()} height={34 * pop()}
                        fill={TRIT_FILL(w)} stroke="#141414" stroke-width={w === 0 ? 1.5 : 0} />
                  <text x={lx + 17} y={y + 132 - (1 - inp()) * 14} text-anchor="middle" class="m" font-size="15.5" fill="#141414" opacity={inp()}>{BEAT.x[L]}</text>
                  <text x={lx + 17} y={y + 164} text-anchor="middle" class="m" font-size="15.5" font-weight="500" opacity={out()}
                        fill={w === 0 ? "#9a9484" : w > 0 ? "#ce341c" : "#141414"}>{w === 0 ? "skip" : fmtSigned(v)}</text>
                </g>
              );
            }}</For>
          </g>
        );
      }}</Index>

      {/* the adder tree: 40 -> 10 -> 5 -> 1 */}
      <g opacity={r1()}>
        <For each={S4}>{(v, g) => (<>
          <text x={x1(g())} y="474" text-anchor="middle" class="m" font-size="18">{fmtSigned(v)}</text>
          <line x1={x1(g())} y1="482" x2={x2(Math.floor(g() / 2))} y2="518" stroke="var(--dim)" stroke-width="1.5" opacity={r2()} />
        </>)}</For>
      </g>
      <g opacity={r2()}>
        <For each={S8}>{(v, h) => (<>
          <text x={x2(h())} y="540" text-anchor="middle" class="m" font-size="20">{fmtSigned(v)}</text>
          <line x1={x2(h())} y1="548" x2="496" y2="600" stroke="var(--dim)" stroke-width="1.5" opacity={r3()} />
        </>)}</For>
      </g>
      <g opacity={r3()}>
        <text x="496" y="664" text-anchor="middle" class="n" font-size="70" fill="var(--amber)">{fmtSigned(BEAT.sum)}</text>
        <text x="590" y="640" font-size="18" font-weight="700">this tick's total: 40 results in, one number out</text>
        <text x="590" y="666" font-size="17" opacity={seg(p.t(), 0.9, 0.95)}>
          64 ticks later the whole row of the matrix is done: {fmtSigned(BEAT.row_sum)}
        </text>
      </g>
    </svg>
  );
}

const beat: SceneDef = {
  key: "beat", title: "One tick of the clock", world: "night",
  beats: [
    { at: 0, body: () => (
      <p>Zoom in on one engine for a single tick: ten billionths of a second. One 64-bit word has just come
        through its door. These are its 8 bytes, straight from the model.</p>) },
    { at: 0.16, body: () => (
      <p>Each byte hides <b>five weights</b>. Five three-way choices make 3×3×3×3×3 = 243 combinations, and a
        byte can count to 255, so five weights fit. A small lookup table unpacks them: 40 weights per word.</p>) },
    { at: 0.42, body: () => (
      <p>The 40 weights meet 40 of the numbers that stand for the token “France” at this point.{" "}
        <i class="trit pos" /> add the number. <i class="trit neg" /> subtract it. <i class="trit zero" /> skip
        it. <b>Nothing is ever multiplied.</b></p>) },
    { at: 0.66, body: () => (
      <p>A tree of adders folds the 40 results into one total, while the next word is already arriving. All four
        engines do this on every tick, each with a second set of adders working on a second token.</p>) },
  ],
  View: BeatView,
};

// ------------------------------------------------------------------ 7: a whole pass
const PARTS = [                      // one layer's four engine commands, MB of packed weights
  { name: "query, key, value", mb: 1.97 },
  { name: "attention output", mb: 1.31 },
  { name: "feed-forward in", mb: 7.08 },
  { name: "feed-forward out", mb: 3.54 },
];
const LAYER_MB = 424 / 30, HEAD_MB = 66, PASS_MB = 490, PASS_MS = 154;
const PX_PER_MB = 15.6;

function PassView(p: SceneProps) {
  const f = () => seg(p.t(), 0.08, 0.7);
  const mb = () => f() * PASS_MB;
  const k = LAYER_MB / PARTS.reduce((a, s) => a + s.mb, 0);          // padding and skew, spread evenly
  const segs = createMemo(() => {
    const out: { x: number; y: number; w: number; h: number; a: number; b: number }[] = [];
    let at = 0;
    for (let l = 0; l < 30; l++) {
      let y = 150;
      for (const s of PARTS) {
        const m = s.mb * k;
        out.push({ x: 40 + l * 27, y, w: 22, h: s.mb * PX_PER_MB, a: at, b: at + m });
        y += s.mb * PX_PER_MB + 2;
        at += m;
      }
    }
    out.push({ x: 856, y: 150, w: 104, h: 13.9 * PX_PER_MB + 6, a: at, b: at + HEAD_MB });
    return out;
  });
  const lx = (l: number) => 40 + 920 * ((l * LAYER_MB) / PASS_MB);
  const done = () => seg(p.t(), 0.8, 0.86);
  return (
    <svg viewBox="0 0 1000 720" role="img" aria-label="One pass streams 30 layers and the vocabulary matrix while the ARM cores work underneath">
      <text x="40" y="70" class="n" font-size="60" fill="var(--amber)">{Math.round(mb())}</text>
      <text x="44" y="98" font-size="16.5" class="dim">MB read from memory</text>
      <text x="300" y="70" class="n" font-size="60" fill="var(--amber)">{Math.round(f() * PASS_MS)}</text>
      <text x="304" y="98" font-size="16.5" class="dim">thousandths of a second, at 100 MHz</text>
      <text x="560" y="52" font-size="16.5" class="dim">each column: one layer, four matrices</text>
      <text x="560" y="74" font-size="16.5" class="dim">the wide block: scoring all 128,256 tokens</text>

      <For each={segs()}>{(s) => (<>
        <rect x={s.x} y={s.y} width={s.w} height={s.h} fill="var(--soft)" />
        <rect x={s.x} y={s.y} width={s.w} height={s.h * clamp((mb() - s.a) / (s.b - s.a))} fill="var(--red)" />
      </>)}</For>
      <For each={[1, 10, 20, 30]}>{(l) => <text x={40 + (l - 1) * 27 + 11} y="386" text-anchor="middle" font-size="14.5" class="dim">{l}</text>}</For>
      <text x="908" y="386" text-anchor="middle" font-size="14.5" class="dim">vocabulary</text>
      <text x="40" y="136" font-size="14.5" class="dim">layer</text>

      {/* who is busy when */}
      <g opacity={seg(p.t(), 0.28, 0.34)}>
        <text x="40" y="424" font-size="16.5" font-weight="700">FPGA engines: streaming the weights</text>
        <rect x="40" y="432" width="920" height="24" fill="var(--soft)" />
        <rect x="40" y="432" width={920 * f()} height="24" fill="var(--red)" />
        <For each={Array.from({ length: 30 }, (_, i) => i + 1)}>{(l) => (
          <rect x={lx(l) - 1.5} y="432" width="3" height="24" fill="var(--bg)" opacity={lx(l) < 40 + 920 * f() ? 1 : 0} />
        )}</For>
      </g>
      <g opacity={seg(p.t(), 0.55, 0.61)}>
        <text x="40" y="492" font-size="16.5" font-weight="700" fill="#6ea2f0">ARM core 0: finishes each row of results as it lands in memory</text>
        <rect x="40" y="500" width="920" height="24" fill="var(--soft)" />
        <rect x="40" y="500" width={920 * Math.max(0, f() - 0.02)} height="24" fill="var(--blue)" />
        <text x="40" y="560" font-size="16.5" font-weight="700" fill="#6ea2f0">ARM core 1: takes part of each layer's attention</text>
        <rect x="40" y="568" width="920" height="24" fill="var(--soft)" />
        <For each={Array.from({ length: 30 }, (_, i) => i + 1)}>{(l) => (
          <rect x={lx(l) - 9} y="568" width="9" height="24" fill="var(--blue)" opacity={lx(l) < 40 + 920 * f() ? 1 : 0} />
        )}</For>
      </g>
      <g opacity={done()}>
        <text x="40" y="646" class="d" font-size="27">52.7 ms of ARM work hides underneath the stream.</text>
        <text x="40" y="684" font-size="19">Only 18.6 ms of each pass is left over, at the thin gaps between layers.</text>
      </g>
    </svg>
  );
}

const pass: SceneDef = {
  key: "pass", title: "One token, the whole model", world: "night",
  beats: [
    { at: 0, body: () => (
      <p>Now pull back. Writing one token means walking through all 30 layers of the model, four matrices in
        each, and then scoring the whole vocabulary.</p>) },
    { at: 0.28, body: () => (
      <p>That is 490 MB streaming through the four doors in 154 thousandths of a second with the clock at
        100 MHz. With a proper power supply it would be 121; at the 83 MHz the board starts up with, 184.</p>) },
    { at: 0.55, body: () => (
      <p>The chip's two ARM processor cores do not wait for the stream to end. As rows of results land in
        memory, they do the model's smaller jobs underneath it: attention, normalising, rounding.</p>) },
    { at: 0.8, body: () => (
      <p>The memory chip is the bottleneck, and it is kept busy 89% of the time.</p>) },
  ],
  View: PassView,
};

// ------------------------------------------------------------------ 8: picking the token
type Pick = { cands?: { text: string; logit: number }[]; spec?: { cur: string; guess: string; next: string }; bonus?: number[]; line?: string };
const PICK: Pick = (story as { pick?: Pick }).pick ?? {};
const SPEC = PICK.spec ?? { cur: " is", guess: " Paris", next: "." };
const q = (s: string) => `“${s.trim() || s}”`;

let vocabTexture = "";
function vocabImage() {                       // 256 x 501 = 128,256 dots; brightness is illustrative, not real scores
  if (!vocabTexture) {
    const c = document.createElement("canvas");
    c.width = 256; c.height = 501;
    const ctx = c.getContext("2d")!, img = ctx.createImageData(256, 501);
    let s = 12345;
    for (let i = 0; i < 256 * 501; i++) {
      s = (s * 1103515245 + 12345) & 0x7fffffff;
      const v = 26 + ((s >> 8) % 64) + ((s >> 16) % 5 === 0 ? 46 : 0);
      img.data[i * 4] = v; img.data[i * 4 + 1] = v * 0.95; img.data[i * 4 + 2] = v * 0.86; img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    vocabTexture = c.toDataURL();
  }
  return vocabTexture;
}
const TOP64 = (() => { let s = 99; return Array.from({ length: 64 }, () => { s = (s * 1103515245 + 12345) & 0x7fffffff; const x = (s >> 4) % 240; s = (s * 1103515245 + 12345) & 0x7fffffff; return { x, y: (s >> 4) % 480 }; }); })();

function PickView(p: SceneProps) {
  const cands = PICK.cands ?? [];
  const top = cands[0]?.logit ?? 0;
  const list = () => seg(p.t(), 0.5, 0.56);
  const g = (a: number) => seg(p.t(), a, a + 0.05);
  return (
    <svg viewBox="0 0 1000 720" role="img" aria-label="All 128,256 tokens are ranked, the best 64 are rescored, and a guess for the next token is checked in the same pass">
      <defs><clipPath id="vocclip"><rect x="30" y="60" width="252" height={493 * seg(p.t(), 0.02, 0.22)} /></clipPath></defs>
      <text x="30" y="44" font-size="16.5" class="dim">128,256 tokens, one dot each (brightness is only an illustration)</text>
      <image href={vocabImage()} x="30" y="60" width="252" height="493" preserveAspectRatio="none" clip-path="url(#vocclip)" style={{ "image-rendering": "pixelated" }} />
      <rect x="30" y="60" width="252" height="493" fill="none" stroke="var(--dim)" stroke-width="2" />
      <For each={TOP64}>{(d, i) => (
        <rect x={34 + d.x} y={64 + d.y} width="7" height="7" fill="var(--amber)" opacity={seg(p.t(), 0.29 + i() * 0.002, 0.32 + i() * 0.002)} />
      )}</For>

      <g opacity={g(0.3)}>
        <text x="320" y="92" class="d" font-size="24">The FPGA ranks all of them roughly</text>
        <text x="320" y="120" font-size="16.5" class="dim">with a light 66 MB copy of the matrix, and keeps the best 64.</text>
        <text x="320" y="146" font-size="16.5" class="dim">An ARM core then re-scores those 64 exactly.</text>
      </g>

      <g opacity={list()}>
        <text x="320" y="204" font-size="16.5" class="dim">the board's exact scores for the token after {q(SPEC.cur)} (winner = 100%)</text>
        <Show when={cands.length} fallback={<text x="320" y="270" class="d" font-size="54" fill="var(--red)">{q(SPEC.guess)}</text>}>
          <For each={cands}>{(c, i) => (
            <g transform={`translate(320,${222 + i() * 34})`}>
              <text x="0" y="20" class="m" font-size="19" font-weight={i() === 0 ? 500 : 400} fill={i() === 0 ? "var(--red)" : "var(--fg)"}>{c.text.replace(/ /g, "␣")}</text>
              <rect x="170" y="4" width={Math.max(4, 380 * (top > 0 ? Math.max(0, c.logit) / top : 0) * ease(seg(p.t(), 0.52, 0.64)))} height="20" fill={i() === 0 ? "var(--red)" : "var(--fg)"} />
              <text x={180 + Math.max(4, 380 * (top > 0 ? Math.max(0, c.logit) / top : 0) * ease(seg(p.t(), 0.52, 0.64)))} y="20" class="m" font-size="16.5" fill="var(--dim)"
                    opacity={seg(p.t(), 0.6, 0.64)}>{top > 0 ? Math.round((Math.max(0, c.logit) / top) * 100) : 0}%</text>
            </g>
          )}</For>
        </Show>
      </g>

      {/* the same pass also checks a guess */}
      <g opacity={g(0.72)}>
        <line x1="320" y1="420" x2="975" y2="420" stroke="var(--dim)" stroke-width="2" />
        <text x="320" y="452" class="d" font-size="22">One pass, two tokens' worth of adders</text>
        <rect x="320" y="474" width="150" height="60" fill="none" stroke="var(--fg)" stroke-width="3" />
        <text x="395" y="499" text-anchor="middle" font-size="14.5" class="dim">the last token</text>
        <text x="395" y="522" text-anchor="middle" class="d" font-size="19">{q(SPEC.cur)}</text>
        <rect x="320" y="556" width="150" height="60" fill="none" stroke="var(--amber)" stroke-width="3" stroke-dasharray="7 5" />
        <text x="395" y="581" text-anchor="middle" font-size="14.5" fill="var(--amber)">a guess at the next</text>
        <text x="395" y="604" text-anchor="middle" class="d" font-size="19" fill="var(--amber)">{q(SPEC.guess)}</text>
        <rect x="500" y="474" width="130" height="142" fill="var(--red)" />
        <text x="565" y="538" text-anchor="middle" font-size="16.5" fill="#f4f0e6" font-weight="700">one pass over</text>
        <text x="565" y="558" text-anchor="middle" font-size="16.5" fill="#f4f0e6" font-weight="700">the weights</text>
        <path d="M470,504 H500 M470,586 H500 M630,504 H660 M630,586 H660" stroke="var(--fg)" stroke-width="3" />
      </g>
      <g opacity={g(0.8)}>
        <text x="668" y="499" font-size="16.5">the model's own choice:</text>
        <text x="668" y="524" class="d" font-size="20">{q(SPEC.guess)} <tspan fill="var(--amber)">same as the guess</tspan></text>
        <text x="668" y="581" font-size="16.5">so its choice after that counts too:</text>
        <text x="668" y="606" class="d" font-size="20">{q(SPEC.next)} <tspan fill="var(--red)">a free token</tspan></text>
      </g>
      <text x="320" y="668" font-size="17" opacity={g(0.88)}>
        A wrong guess costs only a little ARM work. The text is exactly the same either way.
      </text>
    </svg>
  );
}

const pick: SceneDef = {
  key: "pick", title: "Choosing the next token", world: "night",
  beats: [
    { at: 0, body: () => (
      <p>The last matrix of the pass is the biggest. It gives a score to every one of the 128,256 tokens the
        model knows.</p>) },
    { at: 0.28, body: () => (
      <p>Reading that matrix exactly would cost 328 MB per token. So the engines rank the vocabulary with a
        light copy, and an ARM core re-scores only the best 64 exactly. In 250 test steps the right token was
        always among the top 16.</p>) },
    { at: 0.5, body: () => <p>The highest score wins, and becomes the next token of the answer.</p> },
    { at: 0.72, body: () => (
      <p>One more trick. Because each engine has two sets of adders, the same pass also checks a <b>guess</b> for
        the token after. When the guess is right, one pass over the memory yields two tokens. On this question
        the board averages 1.4 tokens per pass.</p>) },
  ],
  View: PickView,
};

// ------------------------------------------------------------------ 9: home
const ANSWER = story.answer;
const WINNER = ANSWER.find((a) => a.text === SPEC.guess) ?? ANSWER[ANSWER.length - 2];
const TLINE = PICK.line ?? `T ${WINNER.id} 86`;

function BackView(p: SceneProps) {
  const typed = () => Math.round(seg(p.t(), 0.02, 0.1) * TLINE.length);
  const shown = () => Math.round(seg(p.t(), 0.27, 0.66) * ANSWER.length);
  const free = new Set(PICK.bonus ?? []);
  return (
    <div class="home">
      <div class="wire">
        <span class="ln" style={{ visibility: typed() > 0 ? "visible" : "hidden" }}>{TLINE.slice(0, typed())}</span>
        <span style={{ opacity: seg(p.t(), 0.11, 0.15) }}>the laptop looks up row</span>
        <span class="idc" style={{ opacity: seg(p.t(), 0.13, 0.17) }}>{WINNER.id}</span>
        <span class="word" style={{ opacity: seg(p.t(), 0.17, 0.22) }}>{q(WINNER.text)}</span>
      </div>
      <div class="say">
        <For each={ANSWER}>{(a, i) => {
          const lead = a.text.match(/^ */)![0];
          return (
            <span style={{ opacity: i() < shown() ? 1 : 0.08 }}>
              {lead}{free.has(i()) ? <u>{a.text.slice(lead.length)}</u> : a.text.slice(lead.length)}
            </span>
          );
        }}</For>
      </div>
      <div class="end" style={{ opacity: seg(p.t(), 0.72, 0.8) }}>
        <div class="big">8.25</div>
        <p><b>tokens a second</b> is our best measured run on this board, powered by a USB port. For every
          token, a chip 17 mm wide reads 2.4 billion weights out of its memory.</p>
        <div class="cta">
          <a class="btn" href="#/ask">Ask the board a question</a>
          <a class="btn quiet" href="#/how">Read how it works</a>
        </div>
      </div>
    </div>
  );
}

const back: SceneDef = {
  key: "back", title: "And home again", world: "paper",
  beats: [
    { at: 0, body: () => (
      <p>The token goes home the way the question came: one short line, back up the cable. The laptop looks the
        number up in the same list and prints the word.</p>) },
    { at: 0.25, body: () => (
      <p>Then the board walks the whole model again for the next token, and again, until the model itself says
        the answer is finished.</p>) },
    { at: 0.72, body: () => <p>The whole trip you just scrolled through happens seven or eight times a second.</p> },
  ],
  View: BackView,
};

export const scenesB: SceneDef[] = [pipes, beat, pass, pick, back];
