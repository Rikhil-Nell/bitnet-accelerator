// Measured numbers used by the write-up. Every value here comes from a board log in
// docs/results/ (or the profile the firmware prints); update them together.

export const model = {
  name: "BitNet b1.58 2B-4T",
  params: 2.41e9, // incl. embedding
  layers: 30,
  hidden: 2560,
  ffn: 6912,
  heads: 20,
  kvHeads: 5,
  vocab: 128256,
};

export const board = {
  name: "Digilent Zybo Z7-10",
  chip: "Zynq-7010 (2 x Cortex-A9 @ 667 MHz + Artix-7 fabric)",
  ddr: "1 GB DDR3L, 32-bit @ 1066 MT/s",
  ddrPeakGBs: 4.27,
  plMHz: 142.857,
};

// Bytes the engine must read per generated token, by design generation.
export const bytesPerToken = [
  { label: "v1: 2-bit layers + int8 head", layers: 521, head: 328 },
  { label: "v1 + coarse ternary head", layers: 521, head: 82 },
  { label: "v2: 1.6-bit layers + 1.6-bit coarse head", layers: 424, head: 66 },
];

// Decode speed through the project (ms per generated token, short answer, measured).
export const milestones = [
  { step: "Original design (PC drives every matmul over UART)", ms: 519000 },
  { step: "Streaming engine, weights in DDR, int8 head", ms: 293 },
  { step: "NEON kernels + coarse ternary LM head", ms: 195 },
  { step: "1.6-bit engine, overlap, 2 cores, speculation (100 MHz, USB power)", ms: 121 },
];

// One pass of the current firmware (us), France prompt, engine at 100 MHz (USB power).
// The engine stream includes the A9 epilogue work that runs while it streams.
export const profile: Record<string, number> = {
  "engine stream": 153934,
  attention: 6799,
  quantize: 4489,
  rope: 1615,
  "norm stats": 1479,
  "head rescoring": 547,
  "x copy": 541,
  embed: 112,
};

export const answers = [
  { q: "What is the capital of France?", a: "The capital of France is Paris." },
  { q: "How many legs does a spider have?", a: "Spiders have eight legs. This characteristic is common to most species of spiders." },
  { q: "What is 12 times 7?", a: "12 times 7 equals 84." },
  { q: "Name a planet in our solar system that has rings.", a: "Saturn is the planet in our solar system that has rings." },
];

// ---- context for the speed (chat page and docs) ----
// tokens per second; every row has a log behind it, named in `src`.
export const ladder = [
  { who: "Our first design", how: "the PC pushed every matrix through an 8×8 accelerator over the serial cable",
    tps: 1 / 519, plain: "one token every 9 minutes", src: "docs/results/board-v1 (baseline-8x8-uart)" },
  { who: "The board's ARM core by itself", how: "the same matrices in plain C, timed on the board (layers only)",
    tps: 1 / 63.8, plain: "about one token a minute", src: "docs/results/board-v1/gemv_bench.txt" },
  { who: "A person reading", how: "about 240 words a minute", tps: 5.3, plain: "about 5 tokens a second", src: "" },
  { who: "This board", how: "our FPGA engine plus its two ARM cores, powered by a USB port (best run, engine at 100 MHz)", tps: 8.25,
    plain: "8 tokens a second at best", src: "docs/results/board-v3", us: true },
  { who: "This laptop's 14-core processor", how: "Microsoft's own bitnet.cpp running the same model", tps: 28.2,
    plain: "28 tokens a second", src: "build/bitnet/bitnet_cpp_france.log" },
];

// Memory read speed, GB/s: the quantity that limits every chip that runs a language model.
export const taps = [
  { who: "This board", what: "DDR3L, 32-bit at 1066 MT/s", gbs: 4.27 },
  { who: "This laptop", what: "DDR5-4800, two channels", gbs: 76.8 },
  { who: "A desktop graphics card", what: "RTX 4090: 384-bit GDDR6X at 21 Gb/s", gbs: 1008 },
];

// Firmware profile keys -> what they mean to a visitor.
export const profileLabel: Record<string, string> = {
  PL_wait: "FPGA streaming the weights",
  attention: "attention",
  quantize: "rounding inputs to 8 bits",
  rope: "position encoding",
  norm_stats: "normalising",
  head_rescore: "exact re-scoring of the top 64",
  x_copy: "handing inputs to the FPGA",
  epilogue: "finishing rows after the stream",
  embed: "token lookup",
};
