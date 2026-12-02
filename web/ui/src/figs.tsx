// Figures for the docs page (measured numbers come from data.ts).
import { For } from "solid-js";
import { bytesPerToken, milestones, profile } from "./data";

export function TokenTrip() {
  const steps = [
    { x: 10, w: 110, t: "token id", s: "791 (\"The\")" },
    { x: 140, w: 130, t: "embedding", s: "2560 numbers" },
    { x: 290, w: 240, t: "30 × transformer layer", s: "attention + feed-forward" },
    { x: 550, w: 130, t: "LM head", s: "128,256 scores" },
    { x: 700, w: 110, t: "argmax", s: "next token" },
  ];
  return (
    <svg viewBox="0 0 820 150" role="img" aria-label="A token becomes a vector, passes through 30 layers, is scored against the vocabulary, and the best score is the next token">
      <For each={steps}>{(s, i) => (
        <g>
          <rect x={s.x} y="40" width={s.w} height="64" rx="10" fill="var(--surface-2)"
                stroke={i() === 2 ? "var(--accent)" : "var(--line)"} stroke-width={i() === 2 ? 2 : 1} />
          <text x={s.x + s.w / 2} y="68" text-anchor="middle" font-weight="600" font-size="14">{s.t}</text>
          <text x={s.x + s.w / 2} y="88" text-anchor="middle" class="muted" font-size="12.5">{s.s}</text>
          {i() < steps.length - 1 && (
            <path d={`M${s.x + s.w + 3} 72 l12 0 m-5 -5 l5 5 l-5 5`} fill="none" stroke="var(--muted)" stroke-width="1.6" />
          )}
        </g>
      )}</For>
      <path d="M760 106 C 760 140, 60 140, 60 106" fill="none" stroke="var(--muted)" stroke-dasharray="4 4" />
      <text x="410" y="146" text-anchor="middle" class="muted" font-size="12">the new token is appended and the loop runs again</text>
      <text x="410" y="26" text-anchor="middle" class="muted" font-size="12">each layer: 4 matrix-vector products (ternary weights) + small elementwise math</text>
    </svg>
  );
}

export function BytesChart() {
  const max = 860;
  const w = (mb: number) => (mb / max) * 520;
  return (
    <svg viewBox="0 0 820 190" role="img" aria-label="Megabytes read from memory per generated token, by design version">
      <For each={bytesPerToken}>{(r, i) => {
        const y = 20 + i() * 52;
        const total = r.layers + r.head;
        return (
          <g>
            <text x="0" y={y + 14} font-size="12.5">{r.label}</text>
            <rect x="0" y={y + 22} width={w(r.layers)} height="18" rx="3" fill="var(--accent)" />
            <rect x={w(r.layers)} y={y + 22} width={w(r.head)} height="18" rx="3" fill="var(--accent-2)" />
            <text x={w(total) + 8} y={y + 36} font-size="12.5">{total} MB → {(total / 4.05).toFixed(0)} ms at 4.05 GB/s</text>
          </g>
        );
      }}</For>
      <rect x="560" y="2" width="12" height="12" fill="var(--accent)" /><text x="578" y="12" font-size="12">30 layers</text>
      <rect x="660" y="2" width="12" height="12" fill="var(--accent-2)" /><text x="678" y="12" font-size="12">LM head</text>
    </svg>
  );
}

export function TernaryFig() {
  const xs = [37, -12, 85, 4, -66];
  const ws = [1, 0, -1, 1, 0];
  return (
    <svg viewBox="0 0 820 176" role="img" aria-label="With ternary weights a dot product is only additions and subtractions">
      <text x="0" y="20" font-weight="600" font-size="13">activations x (int8)</text>
      <text x="0" y="78" font-weight="600" font-size="13">weights w ∈ {"{-1, 0, +1}"}</text>
      <For each={xs}>{(x, i) => {
        const cx = 210 + i() * 92;
        const w = ws[i()];
        return (
          <g>
            <rect x={cx} y="4" width="70" height="26" rx="5" fill="var(--surface-2)" stroke="var(--line)" />
            <text x={cx + 35} y="22" text-anchor="middle" font-family="var(--mono)" font-size="13">{x}</text>
            <rect x={cx} y="62" width="70" height="26" rx="5" fill={w === 0 ? "var(--surface-2)" : "color-mix(in srgb, var(--accent) 20%, var(--surface-2))"} stroke="var(--line)" />
            <text x={cx + 35} y="80" text-anchor="middle" font-family="var(--mono)" font-size="13">{w > 0 ? "+1" : w}</text>
            <text x={cx + 35} y="116" text-anchor="middle" font-size="12.5" class="muted">{w === 1 ? `+${x}` : w === -1 ? `−(${x})` : "skip"}</text>
          </g>
        );
      }}</For>
      <text x="0" y="116" font-weight="600" font-size="13">what the hardware does</text>
      <text x="0" y="148" font-size="13">y = 37 − 85 + 4 = <tspan font-weight="700">−44</tspan>: no multipliers. One 64-bit word carries 40 weights (5 per byte, base 3),</text>
      <text x="0" y="166" font-size="13">so a 40-input adder tree per unit consumes one word every clock.</text>
    </svg>
  );
}

export function Pipeline() {
  const st = [
    ["AXI3 HP port", "16-beat bursts"],
    ["512-deep FIFO", "never stalls DDR"],
    ["T5 decode", "8 bytes → 40 weights"],
    ["40 lanes", "+x, −x or 0"],
    ["adder tree", "40 → 10 → 5 → 1"],
    ["accumulate", "one int32 per row"],
  ];
  return (
    <svg viewBox="0 0 820 110" role="img" aria-label="Engine unit pipeline">
      <For each={st}>{([t, s], i) => (
        <g>
          <rect x={4 + i() * 136} y="20" width="124" height="62" rx="8" fill="var(--surface-2)" stroke="var(--accent)" />
          <text x={66 + i() * 136} y="46" text-anchor="middle" font-size="13" font-weight="600">{t}</text>
          <text x={66 + i() * 136} y="64" text-anchor="middle" font-size="11" class="muted">{s}</text>
          {i() < st.length - 1 && <path d={`M${128 + i() * 136} 51 l10 0`} stroke="var(--muted)" stroke-width="1.6" />}
        </g>
      )}</For>
      <text x="410" y="104" text-anchor="middle" class="muted" font-size="12">one 64-bit word per clock per unit × 4 units × 142.9 MHz = 4.57 GB/s of capacity (DDR peak is 4.27 GB/s)</text>
    </svg>
  );
}

export function Milestones() {
  const lo = Math.log10(100), hi = Math.log10(1e6);
  const x = (ms: number) => ((Math.log10(ms) - lo) / (hi - lo)) * 560;
  return (
    <svg viewBox="0 0 820 215" role="img" aria-label="Milliseconds per generated token over the project, log scale">
      <For each={milestones}>{(m, i) => (
        <g>
          <text x="0" y={22 + i() * 46} font-size="12.5">{m.step}</text>
          <rect x="0" y={30 + i() * 46} width={Math.max(4, x(m.ms))} height="14" rx="3" fill={i() === 0 ? "var(--muted)" : "var(--accent)"} />
          <text x={Math.max(4, x(m.ms)) + 8} y={42 + i() * 46} font-size="12.5" font-weight="600">
            {m.ms >= 1000 ? `${(m.ms / 1000).toFixed(0)} s` : `${m.ms} ms`} / token
          </text>
        </g>
      )}</For>
      <text x="0" y="210" class="muted" font-size="11.5">log scale: each bar step to the left is 10× faster</text>
    </svg>
  );
}

export function SpecFig() {
  const box = (x: number, y: number, w: number, t: string, s: string, c = "var(--line)") => (
    <g>
      <rect x={x} y={y} width={w} height="46" rx="8" fill="var(--surface-2)" stroke={c} />
      <text x={x + w / 2} y={y + 20} text-anchor="middle" font-size="13" font-weight="600">{t}</text>
      <text x={x + w / 2} y={y + 37} text-anchor="middle" font-size="11.5" class="muted">{s}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 820 200" role="img" aria-label="Speculative decoding with two positions per pass">
      {box(10, 20, 150, '"capital"', "current token")}
      {box(10, 100, 150, '"of"', "guess (n-gram table)", "var(--accent-2)")}
      <rect x="200" y="14" width="300" height="140" rx="12" fill="color-mix(in srgb, var(--accent) 10%, transparent)" stroke="var(--accent)" />
      <text x="350" y="40" text-anchor="middle" font-weight="700">one pass over 490 MB</text>
      <text x="350" y="62" text-anchor="middle" font-size="12" class="muted">every weight beat is multiplied</text>
      <text x="350" y="78" text-anchor="middle" font-size="12" class="muted">with both activation vectors</text>
      <text x="350" y="112" text-anchor="middle" font-size="12">position 2 attends to position 1</text>
      <path d="M160 43 L200 60 M160 123 L200 105" stroke="var(--muted)" fill="none" />
      {box(540, 20, 270, 'predicts "of"  ✓ = the guess', "so the 2nd output is valid too", "var(--accent-3)")}
      {box(540, 100, 270, 'predicts "France"', "2 tokens from 1 pass", "var(--accent-3)")}
      <path d="M500 50 L540 43 M500 110 L540 123" stroke="var(--muted)" fill="none" />
      <text x="410" y="190" text-anchor="middle" class="muted" font-size="12">if the first prediction differs from the guess, the second output is discarded: never a wrong answer, only wasted work</text>
    </svg>
  );
}

export function ProfileBars() {
  const entries = Object.entries(profile).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  return (
    <div class="bars">
      <For each={entries}>{([k, v]) => (
        <div class="bar">
          <span>{k.replace("_", " ")}</span>
          <div class="track"><div class="fill" style={{ width: `${(v / total) * 100}%`, background: k === "engine stream" ? "var(--accent)" : "var(--accent-2)" }} /></div>
          <span class="v">{(v / 1000).toFixed(1)} ms</span>
        </div>
      )}</For>
    </div>
  );
}

