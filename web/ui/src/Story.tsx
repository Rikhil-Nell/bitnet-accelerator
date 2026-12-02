import { createEffect, createMemo, createSignal, For, onCleanup, onMount, Show } from "solid-js";
import { SCENES } from "./story/scenes";
import type { SceneDef } from "./story/types";
import { BAYER8, clamp, seg } from "./story/util";
import "./styles/story.css";

const SCENE_VH = 240;   // scroll distance per scene, in viewport heights
const IN = 0.06;        // each scene's own 0..1 runs between these fractions of its scroll span;
const OUT = 0.93;       // the rest is the cut to the neighbouring scene
const CELL = 14;        // pixel size of the dither wipe between the paper world and the board's inside
const IDLE_MS = 45_000; // untouched this long, the story plays by itself (the stand is often unattended)

const RGB = { paper: [244, 240, 230], night: [16, 14, 10] } as const;
const WIPE_A = 0.045, WIPE_B = 0.012;   // the wipe runs from boundary - A to boundary + B

export default function Story() {
  const N = SCENES.length;
  const [p, setP] = createSignal(0);
  const [clock, setClock] = createSignal(0);
  const [auto, setAuto] = createSignal(false);
  let wrap!: HTMLDivElement;
  let bg!: HTMLCanvasElement;
  const per = () => (window.innerHeight * SCENE_VH) / 100;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // every caption is a place to rest: arrow keys and auto-play move between them
  const stops = SCENES.flatMap((s, i) =>
    s.beats.map((_, j) => i + IN + (j + 1 < s.beats.length ? s.beats[j + 1].at - 0.03 : 1) * (OUT - IN)));
  const world = createMemo(() => SCENES[clamp(Math.floor(p() + 0.02), 0, N - 1)].world);

  // ---- scroll position -> p, and a clock for the few things that move on their own
  let dirty = true, raf = 0, glide = 0, autoTimer = 0, idleTimer = 0, lastKey = "";
  const frame = (now: number) => {
    if (dirty) { dirty = false; setP(clamp(-wrap.getBoundingClientRect().top / per(), 0, N - 0.0001)); }
    setClock(now / 1000);
    raf = requestAnimationFrame(frame);
  };

  const yOf = (pos: number) => wrap.offsetTop + pos * per();
  const stopGlide = () => { cancelAnimationFrame(glide); glide = 0; };
  const glideTo = (pos: number, ms: number, then?: () => void) => {
    stopGlide();
    const y0 = window.scrollY, y1 = yOf(pos), t0 = performance.now();
    if (reduced || ms <= 0) { window.scrollTo(0, y1); then?.(); return; }
    const step = (now: number) => {
      const x = clamp((now - t0) / ms);
      window.scrollTo(0, y0 + (y1 - y0) * (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2));
      if (x < 1) glide = requestAnimationFrame(step); else { glide = 0; then?.(); }
    };
    glide = requestAnimationFrame(step);
  };
  const go = (dir: 1 | -1, then?: () => void) => {
    const here = p();
    const next = dir > 0 ? stops.find((s) => s > here + 0.012) : [...stops].reverse().find((s) => s < here - 0.012);
    const target = next ?? (dir > 0 ? N - 0.001 : 0);
    glideTo(target, clamp(Math.abs(target - here) * 2400, 450, 1500), then);
  };

  // ---- plays by itself until somebody touches it
  const stopAuto = () => { clearTimeout(autoTimer); if (auto()) { setAuto(false); stopGlide(); } };
  const autoStep = () => {
    if (!auto()) return;
    if (p() > N - 0.08) {
      autoTimer = window.setTimeout(() => glideTo(0, 1400, () => { autoTimer = window.setTimeout(autoStep, 2600); }), 5000);
      return;
    }
    go(1, () => { autoTimer = window.setTimeout(autoStep, 3200); });
  };
  const startAuto = () => { if (reduced || auto()) return; setAuto(true); autoStep(); };
  const armIdle = () => { clearTimeout(idleTimer); idleTimer = window.setTimeout(startAuto, IDLE_MS); };
  const touched = () => { stopAuto(); armIdle(); };

  const onKey = (e: KeyboardEvent) => {
    if ((e.target as HTMLElement | null)?.closest?.("input, textarea")) return;
    const fwd = ["ArrowDown", "ArrowRight", "PageDown", " "].includes(e.key);
    const back = ["ArrowUp", "ArrowLeft", "PageUp"].includes(e.key);
    if (!fwd && !back && e.key !== "Home" && e.key !== "End") return;
    e.preventDefault();
    touched();
    if (e.key === "Home") glideTo(0, 700);
    else if (e.key === "End") glideTo(N - 0.001, 700);
    else go(fwd ? 1 : -1);
  };
  const onWheel = () => { if (glide) stopGlide(); touched(); };
  const onScroll = () => { dirty = true; };

  // ---- the cut between worlds: an ordered-dither wipe, one screen cell at a time
  const drawWorld = () => {
    const x = p(), b = Math.round(x);
    let from = SCENES[Math.min(N - 1, Math.floor(x))].world, to = from, k = 0;
    if (b >= 1 && b <= N - 1 && Math.abs(x - b) < 0.06 && SCENES[b - 1].world !== SCENES[b].world) {
      from = SCENES[b - 1].world; to = SCENES[b].world; k = seg(x, b - WIPE_A, b + WIPE_B);
    }
    const cols = Math.ceil(window.innerWidth / CELL), rows = Math.ceil(window.innerHeight / CELL);
    const key = `${from}${to}${Math.round(k * 64)}:${cols}x${rows}`;
    if (key === lastKey || !bg) return;
    lastKey = key;
    if (bg.width !== cols) bg.width = cols;
    if (bg.height !== rows) bg.height = rows;
    const ctx = bg.getContext("2d")!;
    const img = ctx.createImageData(cols, rows);
    const A = RGB[from], B = RGB[to];
    const intoBoard = to === "night";          // into the board: sweep left to right; back to the laptop: right to left
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const along = intoBoard ? c / cols : 1 - c / cols;
        const C = 0.62 * along + 0.38 * ((BAYER8[(r & 7) * 8 + (c & 7)] + 0.5) / 64) < k ? B : A;
        const o = (r * cols + c) * 4;
        img.data[o] = C[0]; img.data[o + 1] = C[1]; img.data[o + 2] = C[2]; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  };
  createEffect(drawWorld);

  onMount(() => {
    const at = location.hash.match(/[?&]p=([\d.]+)/);      // #/?p=3.5 opens on a scene (used for screenshots)
    if (at) window.scrollTo(0, yOf(parseFloat(at[1])));
    raf = requestAnimationFrame(frame);
    const resize = () => { dirty = true; lastKey = ""; drawWorld(); };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", resize);
    window.addEventListener("keydown", onKey);
    window.addEventListener("wheel", onWheel, { passive: true });
    window.addEventListener("touchstart", onWheel, { passive: true });
    window.addEventListener("mousedown", touched);
    if (!at) armIdle();
    onCleanup(() => {
      cancelAnimationFrame(raf); stopGlide(); clearTimeout(autoTimer); clearTimeout(idleTimer);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", resize);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("wheel", onWheel);
      window.removeEventListener("touchstart", onWheel);
      window.removeEventListener("mousedown", touched);
    });
  });

  return (
    <div class="story" ref={wrap} style={{ height: `${N * SCENE_VH + 100}vh` }}>
      <div class="stage" data-world={world()}>
        <canvas class="world" ref={bg} />
        <For each={SCENES}>{(s, i) => (
          <Shell def={s} i={i()} n={N} p={p} clock={clock} prev={SCENES[i() - 1]?.world} next={SCENES[i() + 1]?.world} />
        )}</For>

        <nav class="rail" aria-label="Scenes">
          <For each={SCENES}>{(s, i) => (
            <button classList={{ on: Math.floor(p()) === i(), past: Math.floor(p()) > i() }} title={s.title} aria-label={s.title}
                    onClick={() => { touched(); glideTo(i() + IN + 0.02, 900); }} />
          )}</For>
        </nav>

        <div class="ctl">
          <Show when={auto()} fallback={<Show when={p() < 0.2}><span class="hint">Scroll, or press the down arrow</span></Show>}>
            <span class="hint">Playing by itself. Scroll or press a key to take over.</span>
          </Show>
          <button aria-label="Previous step" onClick={() => { touched(); go(-1); }}>◂</button>
          <button aria-label="Next step" onClick={() => { touched(); go(1); }}>▸</button>
          <button class="play" onMouseDown={(e) => e.stopPropagation()} onClick={() => (auto() ? touched() : startAuto())}>
            {auto() ? "Pause" : "Play"}
          </button>
        </div>
      </div>
    </div>
  );
}

function Shell(props: {
  def: SceneDef; i: number; n: number; p: () => number; clock: () => number;
  prev?: SceneDef["world"]; next?: SceneDef["world"];
}) {
  const r = createMemo(() => props.p() - props.i);
  const on = createMemo(() => r() > -0.05 && r() < 1.05);
  const t = createMemo(() => seg(r(), IN, OUT));
  // Same world: a quick fade out, then in (a cross-fade puts two scenes' text on top of each other).
  // Different worlds: out before the dither wipe, in after it.
  const fin = createMemo(() => props.i === 0 ? 1
    : props.prev !== props.def.world ? seg(r(), WIPE_B, WIPE_B + 0.035) : seg(r(), 0.002, 0.028));
  const fout = createMemo(() => props.i === props.n - 1 ? 1
    : props.next !== props.def.world ? 1 - seg(r(), 1 - WIPE_A - 0.03, 1 - WIPE_A) : 1 - seg(r(), 0.972, 0.998));
  const opacity = createMemo(() => fin() * fout());
  const shift = createMemo(() => (1 - fin()) * 22 - (1 - fout()) * 22);
  const beat = createMemo(() => {
    let k = 0;
    props.def.beats.forEach((b, j) => { if (t() >= b.at) k = j; });
    return k;
  });
  return (
    <section class="scene" data-world={props.def.world} data-scene={props.def.key}
             style={{ display: on() && opacity() > 0.001 ? "" : "none", opacity: opacity(), transform: shift() ? `translateY(${shift()}px)` : undefined }}>
      <div class="vis"><props.def.View t={t} clock={props.clock} on={on} /></div>
      <div class="cap">
        <Show when={props.i > 0}><div class="count">{props.i} of {props.n - 1}</div></Show>
        <h2>{props.def.title}</h2>
        <For each={props.def.beats}>{(b, j) => <div class="beat" classList={{ on: beat() === j() }}>{b.body()}</div>}</For>
        <Show when={props.def.beats.length > 1}>
          <div class="pips"><For each={props.def.beats}>{(_, j) => <i classList={{ on: j() <= beat() }} />}</For></div>
        </Show>
      </div>
    </section>
  );
}
