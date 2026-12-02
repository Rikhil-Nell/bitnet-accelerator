#!/usr/bin/env python3
"""Real data for the web story (web/ui/src/story-data.json).

Everything the scroll story shows is taken from the model and the tokenizer:
  * the prompt and answer of the France question as token pieces and ids,
  * the exact command line web/server.py sends over the UART,
  * a patch of layer-1 query weights, T5-packed with the engine's own packer,
  * the first 64-bit beat of row 0 with the int8 inputs the reference model
    feeds it for one prompt token (embedding -> RMSNorm -> int8).

  python tools/bitnet/web_story_data.py              # everything (loads the model: about a minute)
  python tools/bitnet/web_story_data.py --pick-only  # only refresh "pick" from web/recordings.json

"pick" comes from the board's own answer to the question, as recorded by web/server.py:
the top-5 candidates the firmware printed, one guess that was right, and which tokens
of the answer came free.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

from engine import quantize_act_i8, rms_norm
from engine_format import pack_t5
from generate import HF_DIR
from gguf_model import DEFAULT_GGUF, load_model

OUT = Path(__file__).resolve().parents[2] / "web" / "ui" / "src" / "story-data.json"
QUESTION = "What is the capital of France?"
ANSWER = "The capital of France is Paris."
ROWS, COLS = 180, 320          # weight patch shown on screen (16:9)
FOCUS = " France"              # token whose layer-1 inputs feed the "one beat" scene


def pieces(tok, ids):
    return [{"id": int(i), "text": tok.decode([int(i)], skip_special_tokens=False)} for i in ids]


def pick_patch(w: np.ndarray) -> tuple[int, int]:
    """A patch that looks like the whole matrix: about half zeros, evenly spread. Rows that are
    much sparser than the rest read as white streaks on screen, as if the drawing were broken."""
    want = float((w == 0).mean())
    best, at = None, (0, 0)
    for r0 in range(0, w.shape[0] - ROWS + 1, ROWS // 2):
        for c0 in range(0, w.shape[1] - COLS + 1, COLS // 2):
            z = (w[r0:r0 + ROWS, c0:c0 + COLS] == 0)
            rows = z.mean(axis=1)
            score = abs(z.mean() - want) * 4 + rows.std() + max(0.0, rows.max() - want - 0.12)
            if best is None or score < best:
                best, at = score, (r0, c0)
    return at


def pick_from_recording(tok) -> dict | None:
    rec_path = OUT.parents[2] / "recordings.json"
    if not rec_path.is_file():
        return None
    key = "".join(c if c.isalnum() else " " for c in QUESTION.lower()).split()
    rec = json.loads(rec_path.read_text(encoding="utf-8"))["items"].get(" ".join(key))
    if not rec:
        return None
    toks, cand = [], None                         # (id, ms since start, candidates printed just before, raw line)
    for ms, ln in rec["lines"]:
        if ln.startswith("C "):
            cand = [(int(a), float(b)) for a, b in (p.split(":") for p in ln.split()[1:])]
        elif ln.startswith("T "):
            toks.append((int(ln.split()[1]), ms, cand, ln))
            cand = None
    stop = {128001, 128009}
    text_i = [i for i, t in enumerate(toks) if t[0] not in stop]
    bonus = [k for k, i in enumerate(text_i) if i > 0 and toks[i][1] - toks[i - 1][1] < 45]   # second token of a pass
    if not bonus:
        return None
    b = text_i[bonus[-1]]                          # the last right guess of the answer
    guess, nxt, cur = toks[b - 1], toks[b], toks[b - 2]
    name = lambda i: "(end of answer)" if i in stop else tok.decode([i])   # noqa: E731
    return {
        "recorded": rec.get("when", ""),
        "spec": {"cur": name(cur[0]), "guess": name(guess[0]), "next": name(nxt[0])},
        "cands": [{"text": name(i), "logit": s} for i, s in (guess[2] or [])],
        "bonus": bonus,
        "line": guess[3],
    }


def main() -> int:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HF_DIR / "tokenizer.json"))
    pick = pick_from_recording(tok)
    if "--pick-only" in sys.argv:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        data.pop("pick", None)
        if pick:
            data["pick"] = pick
        OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{OUT}: pick = {pick and {k: v for k, v in pick.items() if k != 'cands'}}")
        return 0
    prompt = f"<|begin_of_text|>User: {QUESTION}<|eot_id|>Assistant: "
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    a_ids = tok.encode(ANSWER, add_special_tokens=False).ids
    q_ids = tok.encode(QUESTION, add_special_tokens=False).ids
    focus = tok.encode(FOCUS, add_special_tokens=False).ids
    assert len(focus) == 1 and focus[0] in p_ids, focus

    m = load_model(DEFAULT_GGUF, n_layer_limit=1)
    L = m.layers[0]
    wq = L.proj["attn_q"].trits                                   # (2560, 2560)
    x = m.tok_embd[focus[0]].astype(np.float32)[None, :]
    xq, _ = quantize_act_i8(rms_norm(x, L.attn_norm, m.rms_eps))  # (1, 2560) int8
    xq = xq[0]
    row0 = wq[0].astype(np.int32)
    beat_w = row0[:40]
    beat_x = xq[:40].astype(np.int32)
    t5_row0 = pack_t5(wq[:1])[0]
    r0, c0 = pick_patch(wq)

    data = {
        "question": QUESTION,
        "prompt": pieces(tok, p_ids),
        "question_ids": [int(i) for i in q_ids],
        "command": "G 64 " + " ".join(str(i) for i in p_ids),
        "answer": pieces(tok, a_ids),
        "vocab": int(m.tok_embd.shape[0]),
        "weights": {
            "matrix": "layer 1, query projection",
            "rows": ROWS, "cols": COLS,
            "origin": [r0, c0],
            "t5": base64.b64encode(pack_t5(wq[r0:r0 + ROWS, c0:c0 + COLS]).tobytes()).decode(),
            "frac": {str(v): round(float((wq == v).mean()), 4) for v in (-1, 0, 1)},
        },
        "beat": {
            "token": FOCUS, "token_id": int(focus[0]),
            "bytes": [int(b) for b in t5_row0[:8]],
            "w": [int(v) for v in beat_w],
            "x": [int(v) for v in beat_x],
            "sum": int((beat_w * beat_x).sum()),
            "row_sum": int((row0 * xq.astype(np.int32)).sum()),
            "row_len": int(row0.size),
        },
    }
    if pick:
        data["pick"] = pick
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{OUT}: {len(p_ids)} prompt tokens, {len(a_ids)} answer tokens, "
          f"beat sum {data['beat']['sum']}, row sum {data['beat']['row_sum']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
