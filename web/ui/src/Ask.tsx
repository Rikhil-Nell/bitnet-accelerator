import { createEffect, createMemo, createSignal, For, Show } from "solid-js";
import {
  ask, bonusCount, busy, clearTurns, clockMhz, decodePasses, known, link, live, MB_PER_PASS, passTick,
  prefillPasses, tokPerSec, turns, WEIGHTS_PER_PASS, type Turn,
} from "./board";
import { ladder, profileLabel } from "./data";
import { Num } from "./story/num";
import "./styles/ask.css";

const SUGGEST = [
  "What is the capital of France?",
  "How many legs does a spider have?",
  "Who wrote Romeo and Juliet?",
  "What is 12 times 7?",
  "Name a planet in our solar system that has rings.",
];

const fmt = (n: number, d = 1) => n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const secs = (ms: number) => `${fmt(ms / 1000, 2)} s`;
const visible = (s: string) => s.replace(/ /g, "␣").replace(/\n/g, "⏎");

export default function Ask() {
  const [input, setInput] = createSignal("");
  const [multi, setMulti] = createSignal(false);
  const [sel, setSel] = createSignal<{ ti: number; ki: number } | null>(null);
  let scroller: HTMLDivElement | undefined;

  const cur = () => (turns.length ? turns[turns.length - 1] : undefined);
  const shown = createMemo(() => {              // the turn the side panel describes
    const s = sel();
    return s && turns[s.ti] ? turns[s.ti] : cur();
  });
  const selTok = () => {
    const s = sel();
    return s && turns[s.ti] ? turns[s.ti].toks[s.ki] : undefined;
  };

  createEffect(() => {                          // keep the newest words in view
    const t = cur();
    void (t && [t.toks.length, t.state]);
    queueMicrotask(() => scroller && (scroller.scrollTop = scroller.scrollHeight));
  });

  const send = (q?: string) => {
    if (ask(q ?? input(), multi())) { setInput(""); setSel(null); }
  };
  const suggestions = () => (live() === false && known().length ? known() : SUGGEST);
  const canAsk = () => link() === "open" && !busy();

  return (
    <div class="page ask">
      <section class="chat">
        <div class="msgs" ref={scroller}>
          <Show when={turns.length === 0}>
            <div class="empty">
              <h1>Ask the board a question</h1>
              <p>
                Every word of the answer is worked out on the small board next to this laptop. The laptop only
                turns your words into numbers and the board's numbers back into words.
              </p>
              <Show when={live() === false}>
                <p class="replay-note">
                  The board is not connected right now, so this page replays answers that were recorded on it,
                  with their real timing.
                </p>
              </Show>
              <div class="suggest">
                <For each={suggestions()}>{(s) => <button disabled={!canAsk()} onClick={() => send(s)}>{s}</button>}</For>
              </div>
            </div>
          </Show>

          <For each={turns}>{(t, ti) => (
            <article class="turn">
              <div class="q">{t.q}</div>
              <Show when={t.pieces.length}>
                <div class="sent">
                  <span>
                    What the laptop sent: <b>{t.pieces.length}</b> token numbers
                    <Show when={t.nPrompt > t.pieces.length}> (plus {t.nPrompt - t.pieces.length} fixed chat markers)</Show>
                  </span>
                  <span class="ids">
                    <For each={t.pieces}>{(p) => <span class="id" title={visible(p.text)}><i>{visible(p.text)}</i>{p.id}</span>}</For>
                  </span>
                </div>
              </Show>

              <div class="a" classList={{ err: t.state === "error" }}>
                <Show when={t.state === "sending"}><span class="wait">Sending to the board</span></Show>
                <Show when={t.state === "queued"}><span class="wait">The board is answering someone else. You are next.</span></Show>
                <Show when={t.state === "reading"}>
                  <span class="wait">
                    Reading your question, two tokens for each pass over its memory
                    <i class="readbar" style={{ "animation-duration": `${Math.max(0.4, Math.ceil(t.nPrompt / 2) * 0.155)}s` }} />
                  </span>
                </Show>
                <For each={t.toks}>{(k, ki) => (
                  <Show when={!k.stop}>
                    <span class="tok" classList={{ bonus: k.bonus, on: sel()?.ti === ti() && sel()?.ki === ki() }}
                          onClick={() => setSel({ ti: ti(), ki: ki() })}>{k.text}</span>
                  </Show>
                )}</For>
                <Show when={t.state === "writing"}><i class="caret" /></Show>
                <Show when={t.state === "error"}><span>{t.error}</span></Show>
                <Show when={t.state === "unavailable"}>
                  <span>
                    The board is not connected, and this question was never recorded on it. These were:
                    <span class="suggest inline">
                      <For each={known()}>{(s) => <button disabled={!canAsk()} onClick={() => send(s)}>{s}</button>}</For>
                    </span>
                  </span>
                </Show>
              </div>

              <Show when={t.done}>
                <p class="sum">
                  <Show when={t.done!.replay}><b class="tag">Recorded on the board{t.done!.recorded ? `, ${t.done!.recorded}` : ""}</b> </Show>
                  {t.done!.n_gen} tokens in {secs(t.done!.decode_ms)}: <b>{fmt(tokPerSec(t))} tokens a second</b>.
                  {" "}The board read its {MB_PER_PASS} MB of weights {prefillPasses(t) + decodePasses(t)} times to do it
                  <Show when={bonusCount(t) > 0} fallback=".">
                    , and {bonusCount(t)} of its guesses {bonusCount(t) === 1 ? "was" : "were"} right
                    (the <span class="tok bonus demo">underlined</span> tokens came free).
                  </Show>
                  <Show when={t.done!.capped}> It stopped at the {t.done!.n_gen}-token limit of this demo.</Show>
                </p>
              </Show>
            </article>
          )}</For>
        </div>

        <form class="composer" onSubmit={(e) => { e.preventDefault(); send(); }}>
          <input value={input()} onInput={(e) => setInput(e.currentTarget.value)} maxlength="300"
                 placeholder="Type a short factual question" aria-label="Your question" />
          <button class="btn" disabled={!canAsk() || !input().trim()}>Ask the board</button>
        </form>
        <div class="under">
          <label><input type="checkbox" checked={multi()} onChange={(e) => setMulti(e.currentTarget.checked)} /> Remember earlier questions</label>
          <Show when={turns.length > 0}><button class="plain" disabled={busy()} onClick={() => { clearTurns(); setSel(null); }}>Clear</button></Show>
          <span class="hint">Tap any word of an answer to see what else the model considered.</span>
        </div>
      </section>

      <aside class="side">
        <Engine turn={cur()} />
        <Show when={selTok()?.cands}><Why tok={selTok()!} /></Show>
        <Show when={shown()?.done}><Receipt turn={shown()!} /></Show>
        <Show when={shown()?.profile}><PassTime us={shown()!.profile!} /></Show>
        <Ladder turn={cur()} />
      </aside>
    </div>
  );
}

function Engine(props: { turn?: Turn }) {
  const t = () => props.turn;
  const passes = () => (t() ? prefillPasses(t()!) + decodePasses(t()!) : 0);
  const [flash, setFlash] = createSignal(false);
  const clock = () => t()?.done?.clock_mhz ?? clockMhz();
  createEffect(() => {
    if (passTick() === 0) return;
    setFlash(true);
    setTimeout(() => setFlash(false), 120);
  });
  const state = () => {
    const s = t()?.state;
    if (!s) return live() === false ? "Board not connected. Replaying recorded answers." : "Waiting for a question.";
    if (s === "sending" || s === "queued") return "Question on its way down the cable.";
    if (s === "reading") return `Reading the question: ${t()!.nPrompt || "the"} tokens, two per pass.`;
    if (s === "writing") return "Writing. Every token needs all the weights read from memory once.";
    if (s === "done") return "Done. The memory is idle until the next question.";
    if (s === "unavailable") return "No recording for that question.";
    return "The board stopped.";
  };
  return (
    <section class="panel engine" classList={{ run: busy(), flash: flash() }}>
      <h2>Inside the board right now</h2>
      <p class="state">{state()}</p>
      <div class="lanes" aria-hidden="true">
        <span class="mem">memory<br />1 GB</span>
        <div class="pipes"><i /><i /><i /><i /></div>
        <span class="fpga">4 engines<br />in the FPGA</span>
      </div>
      <Show when={clock()}>
        <p class="clock">
          Engine clock right now: <b>{fmt(clock()!, 0)} MHz</b>, so up to <b>{fmt(Math.min(0.032 * clock()!, 4.05))} GB</b> of
          weights a second. The design runs at 143 MHz; a USB port cannot power that.
        </p>
      </Show>
      <div class="counts">
        <div><b class="dots">{passes()}</b><span>passes over the whole model</span></div>
        <div><b class="dots"><Num v={fmt((passes() * MB_PER_PASS) / 1000)} /></b><span>GB read from memory</span></div>
        <div><b class="dots"><Num v={fmt((passes() * WEIGHTS_PER_PASS) / 1e9)} /></b><span>billion weights used</span></div>
      </div>
    </section>
  );
}

function Why(props: { tok: { text: string; cands: { text: string; logit: number }[] | null } }) {
  const c = () => props.tok.cands ?? [];
  const p = (l: number) => (c()[0].logit > 0 ? Math.max(0, l) / c()[0].logit : 0);   // share of the winner's score
  return (
    <section class="panel why">
      <h2>Why “{visible(props.tok.text)}”?</h2>
      <p>
        Before writing it, the model gave a score to each of the 128,256 tokens it knows. These five scored
        highest, shown against the winner's score. The board always takes the top one.
      </p>
      <For each={c()}>{(k, i) => (
        <div class="cand" classList={{ top: i() === 0 }}>
          <span class="w">{visible(k.text)}</span>
          <span class="bar"><i style={{ width: `${Math.max(2, p(k.logit) * 100)}%` }} /></span>
          <span class="v">{fmt(p(k.logit) * 100, 0)}%</span>
        </div>
      )}</For>
    </section>
  );
}

function Receipt(props: { turn: Turn }) {
  const t = () => props.turn;
  const d = () => t().done!;
  const pre = () => prefillPasses(t());
  const dec = () => decodePasses(t());
  const total = () => pre() + dec();
  return (
    <section class="receipt">
      <h2>This answer, itemised</h2>
      <dl>
        <dt>Question read</dt><dd>{d().n_prompt} tokens in {secs(d().prefill_ms)}</dd>
        <dt>Answer written</dt><dd>{d().n_gen} tokens in {secs(d().decode_ms)}</dd>
        <dt>Passes over memory</dt><dd>{pre()} to read + {dec()} to write = {total()}</dd>
        <Show when={d().guesses != null}>
          <dt>Guesses right</dt><dd>{d().hits} of {d().guesses}, so {d().hits} free {d().hits === 1 ? "token" : "tokens"}</dd>
        </Show>
        <dt>Read from memory</dt><dd>{fmt((total() * MB_PER_PASS) / 1000)} GB</dd>
        <dt>Weights used</dt><dd>{fmt((total() * WEIGHTS_PER_PASS) / 1e9)} billion</dd>
        <dt>The laptop's share</dt><dd>cut {t().pieces.length || d().n_prompt} tokens, print {d().n_gen}</dd>
      </dl>
      <p>
        Each of those weights is an add, a skip or a subtract. No multiplying, no internet, no graphics card:
        one chip and a memory chip, powered by this USB cable.
      </p>
    </section>
  );
}

function PassTime(props: { us: Record<string, number> }) {
  const stream = () => (props.us.PL_wait ?? 0) + (props.us.epilogue ?? 0);
  const total = () => props.us.total || Object.entries(props.us).filter(([k]) => k !== "total").reduce((s, [, v]) => s + v, 0);
  const rest = () =>
    Object.entries(props.us)
      .filter(([k, v]) => !["total", "PL_wait", "epilogue"].includes(k) && v > 0)
      .sort((a, b) => b[1] - a[1]);
  const ms = (us: number) => `${fmt(us / 1000)} ms`;
  return (
    <section class="panel passtime">
      <h2>Where one pass went: {ms(total())}</h2>
      <div class="row big">
        <span>FPGA streaming {MB_PER_PASS} MB of weights</span>
        <span class="track"><i class="s" style={{ width: `${(stream() / total()) * 100}%` }}>
          <i class="h" style={{ width: `${stream() ? ((props.us.epilogue ?? 0) / stream()) * 100 : 0}%` }} /></i></span>
        <span class="v">{ms(stream())}</span>
      </div>
      <Show when={(props.us.epilogue ?? 0) > 0}>
        <p class="note">Hatched: {ms(props.us.epilogue)} of ARM work done underneath the stream, so it costs no extra time.</p>
      </Show>
      <For each={rest()}>{([k, v]) => (
        <div class="row">
          <span>{profileLabel[k] ?? k.replace(/_/g, " ")} <em>ARM</em></span>
          <span class="track"><i class="a" style={{ width: `${(v / total()) * 100}%` }} /></span>
          <span class="v">{ms(v)}</span>
        </div>
      )}</For>
      <p class="note">The memory chip is the bottleneck: it is busy {fmt((stream() / total()) * 100, 0)}% of the time.</p>
    </section>
  );
}

function Ladder(props: { turn?: Turn }) {
  const mine = () => (props.turn?.done ? tokPerSec(props.turn) : 0);
  const cells = (tps: number) => Math.round(tps * 10);
  return (
    <section class="panel ladder">
      <h2>How fast is that? Tokens written in 10 seconds</h2>
      <For each={ladder}>{(r) => (
        <div class="rung" classList={{ us: !!r.us }}>
          <div class="who">
            <b>{r.who}</b>
            <span>{r.how}</span>
          </div>
          <div class="ten">
            <Show when={cells(r.tps) > 0} fallback={<em>not even one ({r.plain})</em>}>
              <span class="grid" style={{ "--n": cells(r.tps) }} aria-label={`${cells(r.tps)} tokens`}>
                <For each={Array.from({ length: cells(r.tps) })}>{() => <i />}</For>
              </span>
              <em>{cells(r.tps)} ({r.plain})</em>
            </Show>
            <Show when={r.us && mine() > 0}><em class="now">this answer: {fmt(mine())} a second</em></Show>
          </div>
        </div>
      )}</For>
      <p class="note">
        The laptop is faster, and so is any data-centre chatbot. The point is what this runs on: a chip family
        introduced in 2011, with the same kind of ARM cores as a phone of that year and 1 GB of memory. Our
        engine can read that memory at 95% of its top speed (less on USB power, which cannot feed the full
        clock). A desktop graphics card reads its memory about 240 times faster than this board can.
      </p>
    </section>
  );
}
