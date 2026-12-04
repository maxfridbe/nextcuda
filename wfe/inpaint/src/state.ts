/** The whole client state in one object (H3's scheme). Components read it; actions mutate it and call render(). */
import type { Clip, Form, Gpu, Info, Made, Progress } from "./types.js";

export interface AppState {
  info: Info | null;
  progress: Progress | null;
  gpu: Gpu | null;
  form: Form;
  clip: Clip | null;
  /** painting removes paint instead */
  erase: boolean;
  /** a mask clip given (frame for frame with the clip) in place of the painted mask */
  maskClip: File | null;
  dragging: boolean;
  busy: boolean;
  started: number | null;
  error: string | null;
  made: Made[];
}

export const state: AppState = {
  info: null,
  progress: null,
  gpu: null,
  form: { brush: 40, raftIter: 20, dilation: 4, subvideo: 80 },
  clip: null,
  erase: false,
  maskClip: null,
  dragging: false,
  busy: false,
  started: null,
  error: null,
  made: [],
};

type Listener = () => void;
let listener: Listener | null = null;

export function onRender(fn: Listener): void {
  listener = fn;
}

export function render(): void {
  listener?.();
}

/* Every storage access is wrapped: a private window throws, and the page has to work there too. */
export function saveForm(): void {
  try {
    localStorage.setItem("nsinpaint.form", JSON.stringify(state.form));
  } catch {
    /* private window */
  }
}

export function restorePreferences(): void {
  try {
    const raw = localStorage.getItem("nsinpaint.form");
    if (raw) state.form = { ...state.form, ...(JSON.parse(raw) as Partial<Form>) };
  } catch {
    /* the defaults stand */
  }
}
