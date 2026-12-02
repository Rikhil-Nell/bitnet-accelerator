// One WebSocket to web/server.py for the whole app. It lives in module scope so that
// moving between pages never opens a second connection or drops an answer in progress.
import { createSignal } from "solid-js";
import { createStore, produce } from "solid-js/store";

export type Piece = { id: number; text: string };
export type Cand = { text: string; logit: number };
export type Tok = { id: number; text: string; ms: number; bonus: boolean; stop: boolean; cands: Cand[] | null };
export type Done = {
  n_prompt: number; prefill_ms: number; n_gen: number; decode_ms: number;
  passes?: number; guesses?: number; hits?: number; pl_prefill_ms?: number; pl_decode_ms?: number;
  replay?: boolean; recorded?: string; capped?: boolean; prefill_passes?: number; clock_mhz?: number;
};
export type Turn = {
  q: string;
  state: "sending" | "queued" | "reading" | "writing" | "done" | "error" | "unavailable";
  pieces: Piece[];
  nPrompt: number;
  toks: Tok[];
  done?: Done;
  error?: string;
  replay: boolean;
  profile?: Record<string, number>;
};

export const [link, setLink] = createSignal<"connecting" | "open" | "closed">("connecting");
export const [live, setLive] = createSignal<boolean | null>(null);
export const [mode, setMode] = createSignal<"board" | "replay">("board");
export const [known, setKnown] = createSignal<string[]>([]);
export const [busy, setBusy] = createSignal(false);
export const [clockMhz, setClockMhz] = createSignal<number | null>(null); // the engine clock the board reports
export const [passTick, setPassTick] = createSignal(0); // bumps once per pass over the weights
export const [turns, setTurns] = createStore<Turn[]>([]);

let ws: WebSocket | undefined;
let started = false;
let retry = 600;

const last = () => turns.length - 1;
const patch = (fn: (t: Turn) => void) => {
  if (turns.length) setTurns(last(), produce(fn));
};

function onEvent(ev: any) {
  switch (ev.type) {
    case "hello":
      setLive(!!ev.live); setMode(ev.mode); setKnown(ev.known ?? []);
      if (ev.clock_mhz) setClockMhz(ev.clock_mhz);
      break;
    case "status":
      setLive(!!ev.live);
      if (ev.clock_mhz) setClockMhz(ev.clock_mhz);
      patch((t) => { t.replay = !ev.live; });
      break;
    case "queued":
      patch((t) => { t.state = "queued"; });
      break;
    case "prompt":
      patch((t) => { t.pieces = ev.pieces ?? []; t.nPrompt = ev.n ?? 0; t.state = "reading"; });
      setPassTick((n) => n + 1);
      break;
    case "token":
      patch((t) => { t.toks.push(ev as Tok); t.state = "writing"; });
      if (!ev.bonus) setPassTick((n) => n + 1);
      break;
    case "profile":
      if (ev.phase === "decode") patch((t) => { t.profile = ev.us; });
      break;
    case "done":
      patch((t) => { t.done = ev as Done; t.state = "done"; if (ev.n_prompt) t.nPrompt = ev.n_prompt; });
      setBusy(false);
      break;
    case "unavailable":
      setKnown(ev.known ?? []);
      patch((t) => { t.state = "unavailable"; });
      setBusy(false);
      break;
    case "error":
      patch((t) => { t.error = ev.message; t.state = "error"; });
      setBusy(false);
      break;
  }
}

function connect() {
  setLink("connecting");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => { setLink("open"); retry = 600; };
  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
  ws.onclose = () => {
    setLink("closed"); setLive(null);
    if (busy()) {
      patch((t) => { if (t.state !== "done") { t.state = "error"; t.error = "Lost the connection to this laptop's server. Reconnecting."; } });
      setBusy(false);
    }
    setTimeout(connect, retry);
    retry = Math.min(retry * 1.6, 5000);
  };
}

export function startBoard() {
  if (started) return;
  started = true;
  connect();
}

export function ask(q: string, multi: boolean) {
  const text = q.trim();
  if (!text || busy() || !ws || ws.readyState !== WebSocket.OPEN) return false;
  setTurns(turns.length, { q: text, state: "sending", pieces: [], nPrompt: 0, toks: [], replay: mode() === "replay" || live() === false });
  setBusy(true);
  ws.send(JSON.stringify({ type: "ask", prompt: text, multi, max: 64 }));
  return true;
}

export function clearTurns() {
  if (!busy()) setTurns([]);
}

// ---- numbers derived from a turn (shared by the chat and its side panel) ----
export const MB_PER_PASS = 490;                 // bytes the engine reads per pass (docs/ARCHITECTURE.md)
export const WEIGHTS_PER_PASS = 2_412_380_160;  // 30 layers (2,084,044,800) + coarse head (128,256 x 2560)

export function prefillPasses(t: Turn) {
  if (t.done?.prefill_passes != null) return t.done.prefill_passes;
  return t.state === "reading" || t.state === "sending" || t.state === "queued" ? 0 : Math.ceil(t.nPrompt / 2);
}
export function decodePasses(t: Turn) {
  if (t.done?.passes != null) return t.done.passes;
  return Math.max(0, t.toks.filter((k) => !k.bonus).length - 1);
}
export function bonusCount(t: Turn) {
  return t.done?.hits ?? t.toks.filter((k) => k.bonus).length;
}
export function tokPerSec(t: Turn) {
  const d = t.done;
  if (!d || !d.decode_ms) return 0;
  return (Math.max(d.n_gen - 1, 1) * 1000) / d.decode_ms;
}
