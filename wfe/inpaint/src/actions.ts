/** What the page does: take a clip, send it with its mask, keep the result. */
import { api } from "./api.js";
import * as mask from "./mask.js";
import { render, state } from "./state.js";

function dataUrl(f: File): Promise<string> {
  return new Promise((done, fail) => {
    const r = new FileReader();
    r.onload = () => done(String(r.result));
    r.onerror = () => fail(r.error);
    r.readAsDataURL(f);
  });
}

/** A clip chosen or dropped: its size and length read by the browser, its first frame put under the brush */
export async function setClip(files: FileList | File[]): Promise<void> {
  const f = Array.from(files).find((x) => x.type.startsWith("video/") || /\.(mp4|mov|webm|mkv|m4v)$/i.test(x.name));
  if (!f) {
    state.error = "that is not a clip (MP4, MOV, WebM ...)";
    render();
    return;
  }
  if (state.clip) URL.revokeObjectURL(state.clip.url);
  const url = URL.createObjectURL(f);
  const v = document.createElement("video");
  v.preload = "metadata";
  v.src = url;
  await new Promise<void>((done) => v.addEventListener("loadedmetadata", () => done(), { once: true }));
  state.clip = { name: f.name, file: f, url, width: v.videoWidth, height: v.videoHeight, seconds: v.duration };
  state.error = null;
  render();
  try {
    await mask.load(url, v.videoWidth, v.videoHeight, render);
  } catch (e) {
    state.error = String((e as Error).message ?? e);
  }
  render();
}

export async function setMaskPicture(files: FileList | File[]): Promise<void> {
  const f = Array.from(files)[0];
  if (!f) return;
  // a clip is a mask clip (frame for frame); a picture is painted in
  if (f.type.startsWith("video/") || /\.(mp4|mov|webm|mkv|m4v)$/i.test(f.name)) {
    state.maskClip = f;
    render();
    return;
  }
  state.maskClip = null;
  await mask.fromPicture(f);
}

export async function run(): Promise<void> {
  const clip = state.clip;
  if (!clip || state.busy) return;
  if (!state.maskClip && !mask.painted()) {
    state.error = "paint over what to remove first (or give a mask picture)";
    render();
    return;
  }
  state.busy = true;
  state.started = Date.now();
  state.error = null;
  render();
  try {
    const video = await dataUrl(clip.file);
    const f = state.form;
    const m = state.maskClip ? { mask_video: await dataUrl(state.maskClip) } : { mask: mask.png() };
    const r = await api.inpaint({ video, ...m, response_format: "url", raft_iter: f.raftIter, mask_dilation: f.dilation, subvideo_length: f.subvideo });
    const d = r.data[0]!;
    // the file through this page's own server (the answer's URL names the server as the front door sees it)
    state.made.unshift({ url: `v1/images/files/${encodeURIComponent(d.name)}`, name: d.name, source: clip.url, frames: d.frames, seconds: r.nextsycl.seconds, crop: d.crop, fps_done: r.nextsycl.fps_done,
                         wh: r.nextsycl.wh });
  } catch (e) {
    state.error = String((e as Error).message ?? e);
  }
  state.busy = false;
  state.started = null;
  render();
}

export async function cancel(): Promise<void> {
  await api.cancel();
}
