#!/usr/bin/env python3
"""Web front end for the board: the scroll story, the chat with a live view of the
hardware, and the docs.

  python web/server.py                 # board on COM4, http://127.0.0.1:8000
  python web/server.py --replay        # no board: replays answers recorded on the board
  python web/server.py --host 0.0.0.0  # let phones on the same network open the page
  python web/server.py --fclk-div 10   # engine at 100 MHz instead of the 83 MHz it boots with

The board firmware (fpga/ps/bitnet_zybo) speaks a line protocol on the UART; this
server owns the port, tokenizes / detokenizes, and streams events to the browser
over a WebSocket:

  {"type": "hello",   "live": true, "mode": "board", "known": ["What is ..."]}
  {"type": "prompt",  "pieces": [{"id": 3639, "text": " What"}, ...], "n": 14}
  {"type": "token",   "id": 791, "text": "The", "ms": 86, "bonus": false, "stop": false,
                      "cands": [{"text": "The", "logit": 21.4}, ...]}
  {"type": "profile", "phase": "decode", "us": {"PL_wait": 118000, ...}}
  {"type": "done",    "n_prompt": 14, "prefill_ms": 1080, "n_gen": 8, "decode_ms": 970,
                      "passes": 5, "guesses": 5, "hits": 2, "pl_prefill_ms": 1000, ...}
  {"type": "error",   "message": "..."}

"bonus" marks the second token of a pass whose guess was right (two tokens from one
pass over the weights). The firmware prints both tokens back to back, so the server
tells them apart by arrival time: tokens of different passes are >= 100 ms apart.

Every answer the board gives to a single question is saved to web/recordings.json
(the raw UART lines with their timing). --replay, and the automatic fallback when the
board stops answering, play those lines back through the same code path.

While the board is idle the server pre-loads the three tokens every prompt starts with
("<|begin_of_text|>User:"), so a question only has to be read from its fourth token on.
Measured on the board: the first token arrives 0.18 to 0.34 s sooner and the answers are
identical (--no-prime turns it off).
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "bitnet"))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

HERE = Path(__file__).resolve().parent
STOP_IDS = {128001, 128009}
MAX_PROMPT_TOKENS = 300          # the board keeps 512 tokens of context in total
PAIR_GAP_S = 0.045               # two T lines closer than this came from one pass
SPEC_RE = re.compile(r"# speculation: (\d+) passes, (\d+) with a guess, (\d+) guesses right")
PL_RE = re.compile(r"# PL busy: prefill (\d+) ms, decode (\d+) ms")
PREFIX = "<|begin_of_text|>User:"   # every prompt starts with these tokens


def load_tokenizer():
    from tokenizers import Tokenizer
    from generate import HF_DIR
    return Tokenizer.from_file(str(HF_DIR / "tokenizer.json"))


def parse_profile(line: str) -> tuple[str, dict[str, int]] | None:
    # "# profile decode, us per token: embed=38 norm_stats=1479 ... total=172500"
    if not line.startswith("# profile"):
        return None
    head, _, body = line.partition(":")
    phase = head.split()[2].rstrip(",")
    us = {}
    for kv in body.split():
        k, _, v = kv.partition("=")
        if v.isdigit():
            us[k] = int(v)
    return phase, us


def cand_text(tok, tid: int) -> str:
    if tid in STOP_IDS:
        return "(end of answer)"
    return tok.decode([tid]) or f"(token {tid})"


def norm_question(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


class BoardDown(Exception):
    pass


class Board:
    """Serial link to bitnet_zybo. One command at a time (hold .lock)."""

    def __init__(self, port: str, baud: int, want_cands: bool = True):
        self.port, self.baud, self.want_cands = port, baud, want_cands
        self.lock = threading.Lock()
        self.ser = None
        self.buf = b""
        self.cands = False
        self.why_down = ""
        self.ctx_n = -1               # tokens in the board's context, from the last "I" reply
        self.clock_mhz = 0.0          # engine clock, read back with "F" (no argument = no change)

    # -- port handling ------------------------------------------------------
    def _open(self) -> None:
        import serial
        # Short timeout + read(in_waiting) below: a line reaches the browser as soon
        # as the board has sent it, not at the next 200 ms tick.
        self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self.buf = b""

    def _close(self) -> None:
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        self.ser = None
        self.cands = False
        self.clock_mhz = 0.0

    def _line(self, deadline: float) -> tuple[str, float] | None:
        while True:
            i = self.buf.find(b"\n")
            if i >= 0:
                raw, self.buf = self.buf[:i], self.buf[i + 1:]
                return raw.decode(errors="replace").strip(), time.monotonic()
            if time.monotonic() > deadline:
                return None
            self.buf += self.ser.read(self.ser.in_waiting or 1)

    def command(self, s: str, until: str, timeout: float = 10.0) -> list[str]:
        self.ser.reset_input_buffer()          # drop leftovers of the previous answer
        self.buf = b""
        self.ser.write((s + "\n").encode())
        out, end = [], time.monotonic() + timeout
        while True:
            got = self._line(end)
            if got is None:
                raise TimeoutError(f"no reply to {s!r}")
            out.append(got[0])
            if got[0].startswith(until):
                return out

    def ensure(self) -> bool:
        """True if the firmware answers. Reopens the port if it went away. Hold .lock."""
        for _ in range(2):
            try:
                if self.ser is None:
                    self._open()
                m = re.search(r"ctx (\d+)/", self.command("I", "I ", timeout=1.5)[-1])
                self.ctx_n = int(m[1]) if m else -1
                if not self.clock_mhz:
                    f = re.search(r"/ (\d+) / (\d+)", self.command("F", "OK fclk0", timeout=2)[-1])
                    if f:
                        self.clock_mhz = round(1000 / int(f[1]) / int(f[2]), 3)
                if self.want_cands and not self.cands:
                    for _ in range(2):         # 'C' toggles; ask until it says on
                        if "cands=1" in self.command("C", "OK cands=", timeout=2)[-1]:
                            self.cands = True
                            break
                self.why_down = ""
                return True
            except Exception as e:  # noqa: BLE001
                self.why_down = str(e) or type(e).__name__
                self._close()
        return False

    def generate(self, ids: list[int], max_new: int, emit) -> None:
        """Send G and call emit(line, t) for every reply line up to the E line."""
        self.ser.reset_input_buffer()
        self.buf = b""
        self.ser.write(("G " + " ".join(map(str, [max_new] + ids)) + "\n").encode())
        end = time.monotonic() + 600
        while True:
            got = self._line(end)
            if got is None:
                raise BoardDown("the board stopped answering")
            emit(*got)
            if got[0].startswith("X"):
                return
            if got[0].startswith("E "):
                tail = self._line(time.monotonic() + 0.3)   # "# PL busy: ..." follows E
                if tail is not None:
                    emit(*tail)
                return


class Session:
    """Turns board lines into browser events (shared by the board and the replay)."""

    def __init__(self, tok, send):
        self.tok, self.send = tok, send
        self.out: list[int] = []
        self.shown = ""
        self.cand = None
        self.last_id: int | None = None      # last token the board printed, stop tokens included
        self.last_t: float | None = None
        self.last_ms = 0
        self.t0 = time.monotonic()
        self.raw: list[tuple[int, str]] = []
        self.done: dict | None = None
        self.failed = False

    def line(self, ln: str, t: float | None = None) -> None:
        t = time.monotonic() if t is None else t
        self.raw.append((int((t - self.t0) * 1000), ln))
        if ln.startswith("T "):
            parts = ln.split()
            tid, ms = int(parts[1]), int(parts[2]) if len(parts) > 2 else 0
            self.last_id = tid
            bonus = self.last_t is not None and t - self.last_t < PAIR_GAP_S
            if bonus:                     # the firmware charges the pair's second token a
                ms = self.last_ms         # whole pass; each really cost half of it
            self.last_t, self.last_ms = t, ms
            cands, self.cand = self.cand, None
            ev = {"type": "token", "id": tid, "text": "", "ms": ms, "bonus": bonus,
                  "stop": tid in STOP_IDS, "cands": cands}
            if not ev["stop"]:
                self.out.append(tid)
                text = self.tok.decode(self.out)
                if text.endswith("�"):          # half a UTF-8 character: wait for the rest
                    text = self.shown
                ev["text"], self.shown = text[len(self.shown):], text
            self.send(ev)
        elif ln.startswith("C "):
            pairs = [p.split(":") for p in ln.split()[1:]]
            # "score" is the firmware's exact (unscaled) score: good for ranking, not a probability
            self.cand = [{"text": cand_text(self.tok, int(a)), "logit": float(b)} for a, b in pairs]
        elif ln.startswith("E "):
            n_prompt, prefill_ms, n_gen, decode_ms = (int(v) for v in ln.split()[1:5])
            self.done = {"type": "done", "n_prompt": n_prompt, "prefill_ms": prefill_ms,
                         "n_gen": n_gen, "decode_ms": decode_ms, **(self.done or {})}
        elif ln.startswith("X"):
            self.failed = True
            msg = ln[1:].strip()
            if msg.startswith("context full"):
                msg = "This conversation filled the board's 512-token memory. Ask again to start a new one."
            self.send({"type": "error", "message": msg})
        elif (m := SPEC_RE.match(ln)):
            self.done = {**(self.done or {}), "passes": int(m[1]), "guesses": int(m[2]), "hits": int(m[3])}
        elif (m := PL_RE.match(ln)):
            self.done = {**(self.done or {}), "pl_prefill_ms": int(m[1]), "pl_decode_ms": int(m[2])}
        else:
            p = parse_profile(ln)
            if p:
                self.send({"type": "profile", "phase": p[0], "us": p[1]})

    def finish(self, **extra) -> None:
        if self.done and "type" in self.done:
            self.send({**self.done, **{k: v for k, v in extra.items() if v is not None}})


class Recordings:
    """Answers recorded on the board: {normalized question: {"q", "when", "lines"}}."""

    def __init__(self, path: Path, keep: int = 300):
        self.path, self.keep = path, keep
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}
        if path.is_file():
            try:
                self.items = json.loads(path.read_text(encoding="utf-8")).get("items", {})
            except (OSError, ValueError) as e:
                print(f"note: could not read {path}: {e}")

    def get(self, q: str) -> dict | None:
        return self.items.get(norm_question(q))

    def known(self) -> list[str]:
        return [v["q"] for v in self.items.values()]

    def put(self, q: str, lines: list[tuple[int, str]], **meta) -> None:
        with self.lock:
            self.items.pop(norm_question(q), None)
            self.items[norm_question(q)] = {"q": q, "when": time.strftime("%Y-%m-%d %H:%M"), **meta, "lines": lines}
            while len(self.items) > self.keep:
                self.items.pop(next(iter(self.items)))
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": 1, "items": self.items}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)


def make_app(board: Board | None, tok, recs: Recordings, dist: Path, record: bool = True, prime: bool = True) -> FastAPI:
    app = FastAPI()
    gen_lock = asyncio.Lock()
    sock_ids = itertools.count(1)
    ctx = {"owner": None, "pending": []}     # which socket the board's conversation belongs to
    prefix_ids = tok.encode(PREFIX, add_special_tokens=False).ids

    def prime_board() -> None:
        """Pre-load the constant start of the prompt while nobody is waiting. Hold board.lock."""
        if not prime or board is None:
            return
        try:
            board.command("R", "OK")
            board.generate(prefix_ids, 0, lambda *_: None)
            ctx["owner"], ctx["pending"] = None, []
        except Exception as e:  # noqa: BLE001
            print(f"note: could not pre-load the prompt prefix ({e})")

    def clock() -> float | None:
        return board.clock_mhz or None if board is not None else None

    def board_live() -> bool:
        if board is None:
            return False
        if not board.lock.acquire(blocking=False):
            return True                      # busy answering someone: it is alive
        try:
            return board.ensure()
        finally:
            board.lock.release()

    @app.get("/api/status")
    def status():
        live = board_live()
        body = {"board": live, "mode": "replay" if board is None else "board", "recorded": len(recs.items)}
        if board is not None and not live:
            body["error"] = board.why_down
        return JSONResponse(body, status_code=200 if live or board is None else 503)

    def run_replay(q: str, sess: Session, send) -> None:
        rec = recs.get(q)
        if rec is None:
            send({"type": "unavailable", "known": recs.known()})
            return
        base = time.monotonic()
        sess.t0 = base
        for ms, ln in rec["lines"]:
            wait = base + ms / 1000 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            sess.line(ln, base + ms / 1000)
        sess.finish(replay=True, recorded=rec.get("when", ""), n_prompt=rec.get("n_prompt"),
                    prefill_passes=rec.get("prefill_passes"), clock_mhz=rec.get("clock_mhz"))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        sid = next(sock_ids)
        loop = asyncio.get_running_loop()
        try:
            live = await loop.run_in_executor(None, board_live)
            await sock.send_text(json.dumps({
                "type": "hello", "live": live, "mode": "replay" if board is None else "board",
                "port": board.port if board else None, "clock_mhz": clock(), "known": recs.known()}))
            while True:
                msg = json.loads(await sock.receive_text())
                if msg.get("type") != "ask":
                    continue
                q = str(msg.get("prompt", "")).strip()
                multi = bool(msg.get("multi"))
                max_new = max(1, min(int(msg.get("max", 64)), 160))
                if not q:
                    continue
                queue: asyncio.Queue = asyncio.Queue()

                def send(ev, queue=queue):
                    loop.call_soon_threadsafe(queue.put_nowait, ev)

                def work(q=q, multi=multi, max_new=max_new):
                    sess = Session(tok, send)
                    try:
                        if board is None:
                            send({"type": "status", "live": False})
                            ids, pieces = encode_prompt(tok, f"<|begin_of_text|>User: {q}<|eot_id|>Assistant: ", q)
                            send({"type": "prompt", "n": len(ids), "pieces": pieces})
                            run_replay(q, sess, send)
                            return
                        with board.lock:
                            if not board.ensure():
                                send({"type": "status", "live": False, "reason": board.why_down})
                                ids, pieces = encode_prompt(tok, f"<|begin_of_text|>User: {q}<|eot_id|>Assistant: ", q)
                                send({"type": "prompt", "n": len(ids), "pieces": pieces})
                                run_replay(q, sess, send)
                                return
                            send({"type": "status", "live": True, "clock_mhz": clock()})
                            cont = multi and ctx["owner"] == sid
                            if cont:
                                ids, pieces = encode_prompt(tok, f"User: {q}<|eot_id|>Assistant: ", q)
                                n_prompt, send_ids = len(ids), ctx["pending"] + ids
                                passes = -(-len(send_ids) // 2)
                            else:
                                ids, pieces = encode_prompt(tok, f"<|begin_of_text|>User: {q}<|eot_id|>Assistant: ", q)
                                n_prompt = len(ids)
                                if prime and board.ctx_n == len(prefix_ids) and ids[:len(prefix_ids)] == prefix_ids:
                                    send_ids = ids[len(prefix_ids):]          # the board already read the prefix
                                    passes = -(-len(prefix_ids) // 2) + -(-len(send_ids) // 2)
                                else:
                                    board.command("R", "OK")
                                    send_ids, passes = ids, -(-len(ids) // 2)
                            if len(send_ids) > MAX_PROMPT_TOKENS:
                                send({"type": "error", "message": f"That question is {len(send_ids)} tokens long; the board takes up to {MAX_PROMPT_TOKENS}."})
                                return
                            send({"type": "prompt", "n": n_prompt, "pieces": pieces})
                            ctx["owner"] = sid
                            board.generate(send_ids, max_new, sess.line)
                            # The board prints its last token (normally <|eot_id|>) without feeding it
                            # to the model, so the next turn of the conversation starts with it.
                            ctx["pending"] = [sess.last_id] if sess.last_id is not None else []
                            if sess.failed:
                                ctx["owner"] = None
                            ok = not sess.failed and bool(sess.done) and "type" in sess.done
                            sess.finish(replay=False, n_prompt=n_prompt, prefill_passes=passes, clock_mhz=clock(),
                                        capped=bool(sess.done and sess.done.get("n_gen", 0) >= max_new))
                            if record and ok and not cont:
                                recs.put(q, sess.raw, n_prompt=n_prompt, prefill_passes=passes, clock_mhz=clock())
                            if not multi:
                                prime_board()                 # nobody is waiting now: get ready for the next question
                    except Exception as e:  # noqa: BLE001
                        ctx["owner"] = None
                        if board is not None:
                            with board.lock:
                                board._close()
                        send({"type": "error", "message":
                              f"The board stopped answering ({e}). If it reset, reload it with `make board`; "
                              "until then this page replays answers recorded on it."})
                        send({"type": "status", "live": False, "reason": str(e)})
                    finally:
                        send(None)

                if gen_lock.locked():
                    await sock.send_text(json.dumps({"type": "queued"}))
                async with gen_lock:
                    fut = loop.run_in_executor(None, work)
                    try:
                        while (ev := await queue.get()) is not None:
                            await sock.send_text(json.dumps(ev))
                    finally:
                        await fut          # never start the next answer while this one still owns the port
        except (WebSocketDisconnect, RuntimeError):
            return

    app.state.prime = prime_board
    root = dist.resolve()
    if root.exists():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{path:path}")
        def index(path: str):
            f = (root / path).resolve()
            if path and f.is_file() and root in f.parents:      # never serve files outside dist
                return FileResponse(f)
            return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})
    return app


def encode_prompt(tok, text: str, q: str) -> tuple[list[int], list[dict]]:
    """Token ids of the whole prompt text, and the pieces that spell the question inside it
    (the same ids the board receives; a leading space belongs to the word after it)."""
    enc = tok.encode(text, add_special_tokens=False)
    a = text.rfind(q)
    b = a + len(q)
    pieces = [{"id": i, "text": tok.decode([i])}
              for i, (s, e) in zip(enc.ids, enc.offsets) if e > s and s >= a - 1 and e <= b]
    return enc.ids, pieces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--replay", action="store_true", help="no board: replay answers recorded on the board")
    ap.add_argument("--http", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 lets other devices on the network (Wi-Fi or Ethernet) open the page")
    ap.add_argument("--dist", type=Path, default=HERE / "ui" / "dist", help="built UI to serve")
    ap.add_argument("--recordings", type=Path, default=HERE / "recordings.json")
    ap.add_argument("--no-record", action="store_true", help="do not save the board's answers for replay")
    ap.add_argument("--fclk-div", type=int, choices=range(7, 21), metavar="7..20",
                    help="set the engine clock to 1000 MHz / DIV at start-up (firmware boots at 12 = 83 MHz; "
                         "10 = 100 MHz is the most a USB port has powered; 7 = 142.9 MHz needs a 5 V supply)")
    ap.add_argument("--no-prime", action="store_true",
                    help="do not pre-load the constant start of the prompt while the board is idle")
    ap.add_argument("--no-cands", action="store_true",
                    help="do not ask the firmware for the top-5 candidates of each token")
    args = ap.parse_args()
    import uvicorn
    tok = load_tokenizer()
    recs = Recordings(args.recordings)
    board = None if args.replay else Board(args.port, args.baud, want_cands=not args.no_cands)
    app = make_app(board, tok, recs, args.dist, record=not args.no_record, prime=not args.no_prime)
    if board is not None:
        with board.lock:
            if board.ensure():
                if args.fclk_div:
                    board.command(f"F {args.fclk_div}", "OK fclk0", timeout=3)
                    board.clock_mhz = 0.0
                    board.ensure()                    # read the clock back
                print(f"board on {args.port}: answering, engine clock {board.clock_mhz:g} MHz"
                      + ("" if board.cands or args.no_cands else " (no candidate trace)"))
                app.state.prime()
            else:
                print(f"note: no answer from the board on {args.port} ({board.why_down}).\n"
                      f"  Serving recorded answers ({len(recs.items)}) until it comes back; each question retries the port.")
    print(f"http://{args.host}:{args.http}  ({'replay' if board is None else args.port})")
    uvicorn.run(app, host=args.host, port=args.http, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
