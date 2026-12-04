/** What the server sends (glue/serve/src/image.rs) and what the page keeps. */

export interface Info {
  model: string;
  arch?: string;
  inpaints_clips?: boolean;
  loading?: boolean;
}

export interface Progress {
  busy: boolean;
  phase?: string;
  prompt?: string;
  at?: number;
  of?: number;
  seconds?: number;
}

export interface Gpu {
  name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  power_w?: number | null;
}

/** The clip given: its file, a URL to play it, its size and length */
export interface Clip {
  name: string;
  file: File;
  url: string;
  width: number;
  height: number;
  seconds: number;
}

/** One inpainting made in this page */
export interface Made {
  url: string;
  name: string;
  source: string;
  frames: number;
  seconds: number;
  crop: string;
  fps_done: number;
  wh: number | null;
}

export interface Form {
  brush: number;
  raftIter: number;
  dilation: number;
  subvideo: number;
}
