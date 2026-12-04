/** The mask, painted over the clip's first frame. Two canvases at the clip's own size, outside the vdom: the frame,
 *  and the mask (opaque white where painted, transparent elsewhere). The page's canvas shows the frame with the mask
 *  over it in red; what is sent is the mask as a black-and-white PNG (white = remove). */

let frame: HTMLCanvasElement | null = null;
let mask: HTMLCanvasElement | null = null;
let shown: HTMLCanvasElement | null = null;
let last: { x: number; y: number } | null = null;
let changed: (() => void) | null = null;

function canvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

/** The clip's first frame read (a hidden video seeked to its start), a fresh empty mask of its size */
export function load(url: string, w: number, h: number, onChange: () => void): Promise<void> {
  changed = onChange;
  frame = canvas(w, h);
  mask = canvas(w, h);
  return new Promise((done, fail) => {
    const v = document.createElement("video");
    v.muted = true;
    v.preload = "auto";
    v.src = url;
    v.addEventListener("loadeddata", () => {
      v.currentTime = 0;
    }, { once: true });
    v.addEventListener("seeked", () => {
      frame!.getContext("2d")!.drawImage(v, 0, 0, w, h);
      draw();
      done();
    }, { once: true });
    v.addEventListener("error", () => fail(new Error("the browser cannot play this clip (try an MP4)")), { once: true });
  });
}

/** The page's canvas to draw into (it is the vdom's: set on insert) */
export function attach(c: HTMLCanvasElement): void {
  shown = c;
  if (frame) {
    c.width = frame.width;
    c.height = frame.height;
  }
  draw();
}

export function draw(): void {
  if (!shown || !frame || !mask) return;
  const g = shown.getContext("2d")!;
  g.globalCompositeOperation = "source-over";
  g.drawImage(frame, 0, 0);
  // the mask in red, half seen
  const tint = canvas(mask.width, mask.height);
  const t = tint.getContext("2d")!;
  t.drawImage(mask, 0, 0);
  t.globalCompositeOperation = "source-in";
  t.fillStyle = "rgba(239,68,68,0.55)";
  t.fillRect(0, 0, tint.width, tint.height);
  g.drawImage(tint, 0, 0);
}

/** A stroke: from the last point to (x, y) in the clip's pixels, `r` its radius; erase takes paint away */
export function stroke(x: number, y: number, r: number, erase: boolean, start: boolean): void {
  if (!mask) return;
  const g = mask.getContext("2d")!;
  g.globalCompositeOperation = erase ? "destination-out" : "source-over";
  g.strokeStyle = "#fff";
  g.fillStyle = "#fff";
  g.lineCap = "round";
  g.lineJoin = "round";
  g.lineWidth = 2 * r;
  g.beginPath();
  if (start || !last) {
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  } else {
    g.moveTo(last.x, last.y);
    g.lineTo(x, y);
    g.stroke();
  }
  last = { x, y };
  draw();
}

export function lift(): void {
  last = null;
  changed?.();
}

export function clear(): void {
  if (!mask) return;
  mask.getContext("2d")!.clearRect(0, 0, mask.width, mask.height);
  draw();
  changed?.();
}

/** Whether anything is marked */
export function painted(): boolean {
  if (!mask) return false;
  const d = mask.getContext("2d")!.getImageData(0, 0, mask.width, mask.height).data;
  for (let i = 3; i < d.length; i += 4) if (d[i]! > 127) return true;
  return false;
}

/** A mask picture given (white or bright = remove), scaled to the clip */
export async function fromPicture(file: File): Promise<void> {
  if (!mask) return;
  const bmp = await createImageBitmap(file);
  const tmp = canvas(mask.width, mask.height);
  const t = tmp.getContext("2d")!;
  t.drawImage(bmp, 0, 0, mask.width, mask.height);
  const img = t.getImageData(0, 0, mask.width, mask.height);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const on = (d[i]! + d[i + 1]! + d[i + 2]!) / 3 > 127 && d[i + 3]! > 127;
    d[i] = d[i + 1] = d[i + 2] = 255;
    d[i + 3] = on ? 255 : 0;
  }
  mask.getContext("2d")!.putImageData(img, 0, 0);
  draw();
  changed?.();
}

/** The mask as sent: a PNG data URL, white where painted on black */
export function png(): string {
  const out = canvas(mask!.width, mask!.height);
  const g = out.getContext("2d")!;
  g.fillStyle = "#000";
  g.fillRect(0, 0, out.width, out.height);
  g.drawImage(mask!, 0, 0);
  return out.toDataURL("image/png");
}
