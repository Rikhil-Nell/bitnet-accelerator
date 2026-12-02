import { createSignal, Match, onCleanup, onMount, Switch } from "solid-js";
import Ask from "./Ask";
import { link, live, startBoard } from "./board";
import Docs from "./Docs";
import Story from "./Story";

function useRoute() {
  const read = () => {
    const h = (location.hash || "#/").replace(/^#\/?/, "").split(/[?#]/)[0];
    return h === "demo" ? "ask" : h === "ask" || h === "how" ? h : "";
  };
  const [route, setRoute] = createSignal(read());
  const on = () => { setRoute(read()); window.scrollTo(0, 0); };
  onMount(() => window.addEventListener("hashchange", on));
  onCleanup(() => window.removeEventListener("hashchange", on));
  return route;
}

export default function App() {
  const route = useRoute();
  onMount(startBoard);
  const status = () =>
    link() !== "open" ? "connecting" : live() ? "board live" : live() === false ? "replaying recordings" : "checking the board";
  return (
    <>
      <nav class="nav">
        <a class="brand" href="#/"><span class="logo"><i /><i /><i /></span><span>BitNet on a Zybo</span></a>
        <a class="tab" href="#/" classList={{ on: route() === "" }}>The trip of one word</a>
        <a class="tab" href="#/ask" classList={{ on: route() === "ask" }}>Ask the board</a>
        <a class="tab" href="#/how" classList={{ on: route() === "how" }}>How it works</a>
        <span class="link" classList={{ live: link() === "open" && live() === true }}><b /><span>{status()}</span></span>
      </nav>
      <Switch fallback={<Story />}>
        <Match when={route() === "ask"}><Ask /></Match>
        <Match when={route() === "how"}><Docs /></Match>
      </Switch>
    </>
  );
}
