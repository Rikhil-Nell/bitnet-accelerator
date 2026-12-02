// The dot-matrix face (Doto) draws "." as a small cross, so "8.25" reads as "8+25".
// These print the decimal point in the display face instead.
import { Show } from "solid-js";

const split = (v: string | number) => String(v).split(".");

/** for HTML elements set in the dot-matrix face */
export function Num(props: { v: string | number }) {
  return (
    <>
      {split(props.v)[0]}
      <Show when={split(props.v).length > 1}><span class="pt">.</span>{split(props.v)[1]}</Show>
    </>
  );
}

/** for SVG <text class="n"> elements */
export function SNum(props: { v: string | number }) {
  return (
    <>
      {split(props.v)[0]}
      <Show when={split(props.v).length > 1}><tspan class="pt">.</tspan>{split(props.v)[1]}</Show>
    </>
  );
}
