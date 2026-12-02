# Web UI

SolidJS + Vite, served by `web/server.py`, which owns the board's UART.

    make demo            # build + serve with the board on COM4 -> http://127.0.0.1:8000
    make demo-replay     # no board: replays answers recorded on it
    npm run dev          # in web/ui, with web/server.py running: hot reload on :5173

Three pages:

- **The trip of one word** (`#/`): a scroll story that follows one question from the
  keyboard, across the serial cable, through the FPGA engines and back. Arrow keys step
  through it; left alone for 45 s it plays by itself.
- **Ask the board** (`#/ask`): the chat, with a live view of what the hardware did for
  each answer.
- **How it works** (`#/how`): the write-up, plain words first, detail folded underneath.

Fonts are bundled, so the page needs no internet. Measured numbers live in `src/data.ts`.

The story draws real data: `python tools/bitnet/web_story_data.py` writes
`src/story-data.json` from the tokenizer, the model and `web/recordings.json` (answers
the board gave, saved by the server and replayed by `web/server.py --replay`).
