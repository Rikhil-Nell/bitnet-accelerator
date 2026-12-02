import type { Accessor, JSX } from "solid-js";

export type SceneProps = {
  /** scroll progress through this scene, 0..1 */
  t: Accessor<number>;
  /** seconds since the page opened; only for things that should keep moving while you read */
  clock: Accessor<number>;
  /** true while the scene is on screen */
  on: Accessor<boolean>;
};

export type Beat = {
  /** scene progress at which this caption takes over; its picture is complete just before the next beat */
  at: number;
  body: () => JSX.Element;
};

export type SceneDef = {
  key: string;
  title: string;
  world: "paper" | "night";
  beats: Beat[];
  View: (p: SceneProps) => JSX.Element;
};
