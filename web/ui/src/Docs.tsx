import { For, type JSX } from "solid-js";
import Arch from "./Arch";
import { ladder, taps } from "./data";
import { BytesChart, Milestones, Pipeline, ProfileBars, SpecFig, TernaryFig, TokenTrip } from "./figs";
import { glossary } from "./glossary";
import "./styles/docs.css";

/** A term with a dotted underline; its one-sentence meaning pops up on hover, focus or tap. */
function T(props: { k: keyof typeof glossary & string; children: JSX.Element }) {
  const g = glossary[props.k];
  return (
    <span class="term" tabindex="0">
      {props.children}
      <span class="def" role="note"><b>{g.name}</b>{g.def}</span>
    </span>
  );
}

/** The detail an engineer will ask for, folded away from everyone else. */
function Deep(props: { title?: string; children: JSX.Element }) {
  return (
    <details class="deep">
      <summary>{props.title ?? "For engineers"}</summary>
      <div>{props.children}</div>
    </details>
  );
}

const SECTIONS = [
  ["short", "The short version"],
  ["model", "What a language model does"],
  ["limit", "Why speed is about memory"],
  ["ternary", "Weights that are −1, 0 or +1"],
  ["board", "The board, and who does what"],
  ["engine", "Inside one engine"],
  ["sizes", "Why each number is what it is"],
  ["tricks", "What made it fast"],
  ["results", "What we measured"],
  ["compare", "How it compares"],
  ["words", "Every term in one place"],
] as const;

const SIZES: [string, string][] = [
  ["4 engines", "The Zynq gives its FPGA exactly four ports to the memory. One engine stands at each."],
  ["64 bits per port", "That is how wide an HP port is: 8 bytes can pass on every tick of the clock."],
  ["5 weights per byte", "A weight has three possible values. 3 × 3 × 3 × 3 × 3 = 243 combinations fit in one byte (256). Six would not."],
  ["40 adders per engine", "8 bytes arrive per tick, each holding 5 weights, so 40 weights must be handled per tick."],
  ["142.857 MHz clock", "1000 MHz ÷ 7 from the chip's clock generator. Anything above 133 MHz lets the four ports carry more than the memory can supply (4.27 GB/s ÷ 32 bytes per tick), so the memory is the only limit."],
  ["83 to 100 MHz on USB power", "A USB port cannot power the full clock. 100 MHz (3.2 GB/s) is the most that survives, and the board starts up at 83 MHz to keep a margin. At 111 MHz it resets."],
  ["16 words per request", "The longest burst this version of AXI allows."],
  ["512-word queue", "One block RAM holds exactly 512 words of 64 bits. That is ample for the 8 requests (128 words) each engine keeps in flight, so the memory is never left waiting."],
  ["8 KiB offset between engines", "Without it all four engines hit the same bank of the memory chip at once and the speed halves (2.25 instead of 4.05 GB/s)."],
  ["Best 64 re-scored", "The cheap ranking of the vocabulary is only approximate. In 250 test steps the right token was always in its top 16; 64 leaves a wide margin."],
  ["2 sets of adders", "The same weights are added up against two sets of numbers, so one pass can work on two tokens."],
  ["490 MB per token", "424 MB for the 30 layers plus 66 MB for the light copy of the vocabulary matrix."],
];

export default function Docs() {
  return (
    <div class="page docs">
      <nav class="toc" aria-label="On this page">
        <b>How it works</b>
        <For each={SECTIONS}>{([id, name]) => <a href={`#/how?${id}`} onClick={(e) => { e.preventDefault(); document.getElementById(id)?.scrollIntoView({ behavior: "smooth" }); }}>{name}</a>}</For>
        <p>Words with a dotted line under them explain themselves when you point at them.</p>
      </nav>

      <article>
        <h1>How a 2.4-billion-weight language model runs on this board</h1>
        <p class="lede">
          Written for someone who has never looked inside a language model or an FPGA. Each section starts in
          plain words; the engineering detail is folded underneath for those who want it.
        </p>

        <section id="short">
          <h2>The short version</h2>
          <ol class="steps">
            <li>A language model writes one <T k="token">token</T> at a time. For each token it has to use every one of its <T k="weight">weights</T> once.</li>
            <li>So the speed limit is how fast the weights can be read out of memory. On this board that is about 4 GB a second.</li>
            <li>This model's weights are only −1, 0 or +1. That makes it small enough for the board's 1 GB of memory, and it turns every multiplication into an add, a subtract, or nothing.</li>
            <li>We designed four engines in the board's <T k="fpga">FPGA</T> that read the weights at 95% of the memory's top speed and do that arithmetic as the data goes past.</li>
            <li>The board's two small <T k="arm">processor cores</T> do everything else, mostly while the engines are streaming.</li>
            <li>The result is 7 to 8 tokens a second on USB power. Our first design needed 519 seconds for each one.</li>
          </ol>
          <p>If you would rather watch this than read it, <a href="#/">the scroll story</a> follows one question through the whole machine.</p>
        </section>

        <section id="model">
          <h2>What a language model does</h2>
          <p>
            A language model is a fixed recipe of arithmetic. Your text is cut into <T k="token">tokens</T>. Each
            token selects a row of a big table, which gives 2,560 numbers. Those numbers pass through 30 identical
            layers. At the end, one last matrix gives a score to every token the model knows, and the highest
            score becomes the next token of the answer. That token is fed back in and the loop runs again.
          </p>
          <figure class="fig"><TokenTrip /><figcaption>One token of the answer is one trip through this pipeline.</figcaption></figure>
          <p>
            Almost all of the work is multiplying those 2,560 numbers by very large tables of weights, called
            matrices. Everything else is small by comparison.
          </p>
          <Deep>
            <p>
              Each layer has an attention block and a feed-forward block. Attention projects the vector into
              query, key and value (one 3840 × 2560 matrix), compares the query with the keys of all earlier
              tokens held in the <T k="kv">KV cache</T> (20 query heads sharing 5 key/value heads), and maps the
              mix back with a 2560 × 2560 matrix. The feed-forward block expands with a 13824 × 2560 matrix,
              gates with a squared ReLU, and shrinks with a 2560 × 6912 matrix. Between them: RMS normalisation,
              rotary position encoding and residual additions. Four matrix-vector products per layer, 120 per
              token, plus the vocabulary matrix (128,256 × 2560).
            </p>
          </Deep>
        </section>

        <section id="limit">
          <h2>Why speed is about memory</h2>
          <p>
            Multiplying a matrix by a list of numbers touches every weight in the matrix exactly once. Nothing
            can be reused from one token to the next. So to write a single token, the chip must read the whole
            model out of memory. The arithmetic is easy; fetching the weights is the hard part.
          </p>
          <blockquote>tokens a second ≈ how fast memory can be read ÷ bytes needed for one token</blockquote>
          <p>
            The board's <T k="ddr">memory</T> can deliver 4.27 GB a second at the very best. Everything we did is
            one of two things: <b>need fewer bytes per token</b>, or <b>use more of what the memory can deliver</b>.
          </p>
          <figure class="fig"><BytesChart /><figcaption>Bytes read for each token as the design improved, and how long that takes at the 4.05 GB/s we measured.</figcaption></figure>
          <Deep>
            <p>
              The memory is DDR3L on a 32-bit bus at 1066 MT/s: 4.27 GB/s peak. In roofline terms the workload
              does about 5 simple operations per byte read, far to the left of where arithmetic would be the
              limit. The engine sustains 4.05 GB/s, 95% of peak; the missing 5% is refresh and row changes inside
              the memory chip.
            </p>
          </Deep>
        </section>

        <section id="ternary">
          <h2>Weights that are −1, 0 or +1</h2>
          <p>
            Most models store each weight as a 16-bit number. Microsoft's BitNet b1.58 was <em>trained</em> so that
            every weight in its layers is one of three values. It was not squeezed down afterwards; it learned
            under that rule from the start. Three values carry 1.58 bits of information, which is where the name
            comes from.
          </p>
          <p>Two things follow, and the project depends on both.</p>
          <ul>
            <li><b>It fits.</b> As 16-bit numbers this model would need 4.8 GB. Stored our way, everything the board needs is 782 MiB, inside its 1 GB.</li>
            <li><b>Multiplying disappears.</b> Times +1 is “add it”, times −1 is “subtract it”, times 0 is “skip it”. An FPGA does that with a handful of its simplest parts.</li>
          </ul>
          <figure class="fig"><TernaryFig /></figure>
          <p>
            Three values need more than one bit but less than two. Five weights have 243 possible combinations,
            which fits in one byte, so we store <T k="t5">five weights per byte</T>. That is 1.6 bits each, and a
            fifth fewer bytes to read than the obvious two bits each.
          </p>
          <Deep>
            <p>
              byte = Σ (t<sub>i</sub> + 1) · 3<sup>i</sup> for i = 0…4. The FPGA unpacks each byte with a
              256-entry table into five 2-bit codes (00 = 0, 01 = +1, 11 = −1). The model's working numbers are{" "}
              <T k="quantize">rounded to 8-bit integers</T> with one scale per vector, and each matrix has one
              overall scale, so the engine's sums are exact integers and the ARM applies the scales afterwards.
              Row lengths are padded to a multiple of 40 (6912 becomes 6920) with zero weights.
            </p>
          </Deep>
        </section>

        <section id="board">
          <h2>The board, and who does what</h2>
          <p>
            The chip on the board is a <T k="zynq">Zynq-7010</T>. It is really two chips in one package: two{" "}
            <T k="arm">ARM processor cores</T>, and an <T k="fpga">FPGA</T> whose logic we designed. Both share
            the same 1 GB memory chip. The FPGA reaches that memory through four <T k="hp">HP ports</T>, and we
            built one engine for each.
          </p>
          <figure class="fig"><Arch label="The FPGA streams every weight; the ARM cores do everything that is not a big matrix." /></figure>
          <table class="who">
            <tbody>
              <tr><th>The FPGA engines</th><td>Every large matrix: all 2.4 billion weights, read and added up, for every token.</td></tr>
              <tr><th>ARM core 0</th><td>Normalising, rounding to 8 bits, position encoding, part of <T k="attention">attention</T>, picking the token, making guesses, talking to the cable.</td></tr>
              <tr><th>ARM core 1</th><td>The rest of attention.</td></tr>
              <tr><th>The laptop</th><td>Turns text into token numbers and back. No model arithmetic at all.</td></tr>
            </tbody>
          </table>
          <Deep>
            <p>
              The cores are Cortex-A9 at 667 MHz, running bare-metal C with hand-written NEON kernels. Core 0
              drives the engines through 13 register writes per matrix on a slow control bus (AXI-Lite). Core 1
              is woken through a small mailbox for its share of attention. The weights are loaded once from the
              SD card into memory at start-up, which takes 41 seconds.
            </p>
          </Deep>
        </section>

        <section id="engine">
          <h2>Inside one engine</h2>
          <p>
            Each engine is a straight assembly line that takes in one 64-bit word on every tick of the{" "}
            <T k="clock">clock</T> and never stops to think.
          </p>
          <figure class="fig"><Pipeline /></figure>
          <ol class="steps">
            <li><b>Ask.</b> The engine asks the memory for <T k="burst">16 words in a row</T>, using the <T k="axi">AXI</T> handshake, and keeps 8 such requests in flight.</li>
            <li><b>Queue.</b> Arriving words wait in a short <T k="fifo">queue</T>, so the memory can keep sending.</li>
            <li><b>Unpack.</b> Each of the word's 8 bytes becomes 5 weights: 40 weights.</li>
            <li><b>Add, subtract or skip.</b> Each weight meets one of the model's current numbers.</li>
            <li><b>Sum.</b> A tree of adders folds the 40 results into one, in three small steps.</li>
            <li><b>Collect.</b> After a whole row of the matrix has gone by, the total is written back to memory.</li>
          </ol>
          <p>
            Two details make the rest of the design possible. Every engine has a <b>second set of adders</b>, so the
            same weights can be summed against a second token's numbers at no extra cost in memory traffic. And
            each engine counts the rows it has finished, so the ARM cores can start working on those results
            while the rest of the matrix is still streaming.
          </p>
          <Deep title="Is AXI the bottleneck?">
            <p>
              No. AXI is a protocol, not a speed. Here the FPGA is the bus master: it issues 16-beat read bursts
              of 64-bit data on all four ports at once. Four ports × 8 bytes × 142.857 MHz is 4.57 GB/s of
              capacity, more than the memory's 4.27 GB/s, so the memory sets the pace and we measure 4.05 GB/s.
              Our first design used the slow control bus for data, one 32-bit register at a time, driven by the
              PC over the serial cable. That is where 519 seconds per token came from.
            </p>
          </Deep>
        </section>

        <section id="sizes">
          <h2>Why each number is what it is</h2>
          <p>None of the sizes in the design are arbitrary. Each one is forced by something else.</p>
          <table class="sizes">
            <tbody><For each={SIZES}>{([n, why]) => <tr><th>{n}</th><td>{why}</td></tr>}</For></tbody>
          </table>
        </section>

        <section id="tricks">
          <h2>What made it fast</h2>
          <figure class="fig"><Milestones /></figure>
          <h3>Keep the weights on the board</h3>
          <p>The weights are loaded into the board's memory once. After that the laptop only sends token numbers.</p>
          <h3>A cheaper way to score the vocabulary</h3>
          <p>
            The last matrix, which scores all 128,256 tokens, was 39% of the bytes. A three-value copy of it is
            five times smaller (66 MB instead of 328 MB) and good enough to <em>rank</em> the tokens. The engines rank with the copy, and an
            ARM core re-scores the best 64 exactly. The answer is identical.
          </p>
          <h3>Five weights in a byte</h3>
          <p>A fifth fewer bytes to read means a fifth less time. See above.</p>
          <h3>Hide the processor's work under the stream</h3>
          <p>
            The ARM cores used to wait for each matrix to finish. Now they work on rows as they arrive, so
            52.7 ms of their work per pass overlaps with the stream and costs nothing. What is left over is
            18.6 ms.
          </p>
          <h3>Two tokens from one pass</h3>
          <p>
            Once the memory is busy nearly all the time, one <T k="pass">pass</T> cannot get shorter. The only way
            forward is to get more than one token out of it. Each pass works on the current token and a{" "}
            <T k="spec">guess</T> for the next one. The model's own choice always decides: if it matches the
            guess, the pass has produced two tokens; if not, the second result is thrown away. The text is
            exactly what the model would have written one token at a time.
          </p>
          <figure class="fig"><SpecFig /><figcaption>The guesses come from the conversation so far and from a table of the model's own habits. Measured: 1.06 to 1.4 tokens per pass.</figcaption></figure>
          <h3>A trap in the memory chip</h3>
          <p>
            When the four engines began reading at addresses a multiple of 32 KiB apart, they all landed in the
            same bank of the memory chip and the speed halved. Shifting each engine's data by 8 KiB fixed it. We
            found this by measuring on the board; it is not in any document we read.
          </p>
        </section>

        <section id="results">
          <h2>What we measured</h2>
          <p>All of these were measured on the board. Answers are identical to a reference model run on a PC.</p>
          <table class="meas">
            <thead><tr><th>On USB power, engine at 100 MHz</th><th>Tokens per pass</th><th>Tokens a second</th></tr></thead>
            <tbody>
              <tr><td>“What is the capital of France?” one core, no guessing</td><td>1.00</td><td>6.0</td></tr>
              <tr><td>with guessing</td><td>1.40</td><td>7.9</td></tr>
              <tr><td>with guessing and both cores</td><td>1.40</td><td>8.1</td></tr>
              <tr class="hl"><td>the same, on the laptop's other USB port</td><td>1.40</td><td>8.25</td></tr>
              <tr><td>“Who wrote Romeo and Juliet?” (48 tokens)</td><td>1.23</td><td>6.8</td></tr>
              <tr><td>“How many legs does a spider have?”</td><td>1.06</td><td>6.3</td></tr>
              <tr><td>France at 83 MHz, the clock the board starts up with</td><td>1.40</td><td>7.0</td></tr>
              <tr class="proj"><td>France at the full 142.857 MHz (projected, needs a 5 V supply)</td><td>1.40</td><td>10.2</td></tr>
            </tbody>
          </table>
          <h3>Where one pass goes</h3>
          <div class="fig"><ProfileBars /></div>
          <p>The engine stream is the memory being read. Everything else is the ARM cores, after the hiding described above.</p>
          <h3>The limit we did not expect: power</h3>
          <p>
            Reading memory at full speed with both cores busy draws more current than a laptop USB port
            supplies, and the board resets. 100 MHz survives; 111 MHz does not. So on USB power the engine
            runs at 83 or 100 MHz. With a 5 V supply and the full clock, the same design is projected at about
            10 tokens a second.
          </p>
          <Deep title="How we know it is correct">
            <p>
              A NumPy model and an exact GPU model are the references. The Verilog is simulated against them
              with random stalls on every AXI channel. On the board, a bench compares the engines with the ARM
              on random matrices, bit for bit, including rows read early through the progress counters. Finally,
              whole answers are compared with the reference.
            </p>
            <p>FPGA use: 53% of the logic (LUTs), 32% of the flip-flops, 73% of the block RAM, 55% of the DSP blocks. Timing is met at 142.857 MHz with 0.362 ns to spare. Estimated on-chip power: 1.84 W.</p>
          </Deep>
        </section>

        <section id="compare">
          <h2>How it compares</h2>
          <p>
            This is not the fastest way to run this model. Any laptop is faster, and a data centre is far faster.
            The point is how little it runs on, and how close it gets to the limit of that hardware.
          </p>
          <table class="meas">
            <thead><tr><th>Running this same model</th><th>Tokens a second</th><th>In plain words</th></tr></thead>
            <tbody>
              <For each={ladder}>{(r) => (
                <tr classList={{ hl: !!r.us }}><td><b>{r.who}</b><br /><small>{r.how}</small></td><td>{r.tps < 0.1 ? r.tps.toFixed(3) : r.tps.toFixed(r.tps < 10 ? 2 : 1)}</td><td>{r.plain}</td></tr>
              )}</For>
            </tbody>
          </table>
          <p>The reason for the gap to bigger machines is the width of the memory tap:</p>
          <table class="meas">
            <thead><tr><th>Memory</th><th>Top read speed</th></tr></thead>
            <tbody><For each={taps}>{(r) => <tr><td><b>{r.who}</b><br /><small>{r.what}</small></td><td>{r.gbs.toLocaleString("en-US")} GB/s</td></tr>}</For></tbody>
          </table>
          <p>
            The board's memory is 18 times slower than the laptop's, and the board is 3.4 times slower at
            writing. Other research has put similar models on FPGAs: a system called TeLLMe reports up to 9.5
            tokens a second on a KV260, a newer and much larger FPGA board. The boards and test settings differ,
            so the numbers are not a direct comparison.
          </p>
        </section>

        <section id="words">
          <h2>Every term in one place</h2>
          <dl class="words">
            <For each={Object.values(glossary)}>{(g) => (<><dt>{g.name}</dt><dd>{g.def}</dd></>)}</For>
          </dl>
        </section>
      </article>
    </div>
  );
}
