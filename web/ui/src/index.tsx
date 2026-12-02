/* @refresh reload */
import { render } from "solid-js/web";
// Fonts are bundled (no network at the expo): display, body, machine data, dot-matrix numerals.
import "@fontsource/archivo-black/400.css";
import "@fontsource-variable/archivo/wght.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource-variable/doto/wght.css";
import "./styles/base.css";
import App from "./App";

render(() => <App />, document.getElementById("root")!);
