// Helpers shared by the story scenes, and the real data they draw
// (tools/bitnet/web_story_data.py writes story-data.json from the tokenizer and the model).
import raw from "../story-data.json";

export const story = raw;

export const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
/** progress of t through [a, b], clamped to 0..1 */
export const seg = (t: number, a: number, b: number) => clamp((t - a) / (b - a));
export const ease = (x: number) => x * x * (3 - 2 * x);
export const lerp = (a: number, b: number, x: number) => a + (b - a) * x;
export const fmtInt = (n: number) => Math.round(n).toLocaleString("en-US");

/** The engine's T5 format: one byte = five weights, byte = sum (t_i + 1) * 3^i. */
export function unpackT5(byte: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < 5; i++) { out.push((byte % 3) - 1); byte = Math.floor(byte / 3); }
  return out;
}

let cache: Int8Array | undefined;
/** The patch of real layer-1 query weights, row-major, decoded the way the FPGA does it. */
export function weights(): Int8Array {
  if (cache) return cache;
  const bin = atob(story.weights.t5);
  const out = new Int8Array(bin.length * 5);
  for (let b = 0; b < bin.length; b++) {
    let v = bin.charCodeAt(b);
    for (let i = 0; i < 5; i++) { out[b * 5 + i] = (v % 3) - 1; v = Math.floor(v / 3); }
  }
  return (cache = out);
}
export const WCOLS = story.weights.cols;
export const WROWS = story.weights.rows;
export const weightAt = (col: number, row: number) =>
  weights()[(((row % WROWS) + WROWS) % WROWS) * WCOLS + (((col % WCOLS) + WCOLS) % WCOLS)];

const RGB: Record<string, [number, number, number]> = { "-1": [20, 20, 20], "0": [244, 240, 230], "1": [206, 52, 28] };
/** Paint cols x rows weights (one pixel each) starting at (c0, r0); CSS scales the canvas up, pixelated. */
export function paintWeights(cv: HTMLCanvasElement, cols: number, rows: number, c0 = 0, r0 = 0) {
  if (cv.width !== cols) cv.width = cols;
  if (cv.height !== rows) cv.height = rows;
  const ctx = cv.getContext("2d")!;
  const img = ctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const [R, G, B] = RGB[weightAt(c0 + c, r0 + r)];
      const o = (r * cols + c) * 4;
      img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export const BAYER8 = [
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22,
  3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21,
];
