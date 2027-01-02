//! What every background remover does with its mask: the picture's RGB with the mask as its alpha, and rembg's
//! post_process_mask when a caller asks for a hard one.

use crate::Picture;

/// The picture's RGB with the mask as its alpha
pub fn with_alpha(pic: &Picture, mask: &Picture) -> Picture {
    let rgb = pic.rgb();
    Picture { width: pic.width, height: pic.height, channels: 4,
              data: rgb.data.chunks_exact(3).zip(&mask.data).flat_map(|(p, a)| [p[0], p[1], p[2], *a]).collect() }
}

/// rembg's post_process: cv2.morphologyEx(MORPH_OPEN, the 3 x 3 ellipse - a cross), cv2.GaussianBlur 5 x 5 sigma 2
/// (BORDER_REFLECT_101, OpenCV's 8-bit fixed point), then 0 below 127, else 255
pub fn post_process_mask(m: &Picture) -> Picture {
    let (w, h) = (m.width as usize, m.height as usize);
    let at = |d: &[u8], x: i64, y: i64| -> Option<u8> { (x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h).then(|| d[y as usize * w + x as usize]) };
    let cross = [(0i64, 0i64), (1, 0), (-1, 0), (0, 1), (0, -1)];
    // erode then dilate; the border takes no part (OpenCV's morphology border value)
    let morph = |d: &[u8], min: bool| -> Vec<u8> {
        let mut o = vec![0u8; w * h];
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let vals = cross.iter().filter_map(|(dx, dy)| at(d, x + dx, y + dy));
                o[y as usize * w + x as usize] = if min { vals.min().unwrap() } else { vals.max().unwrap() };
            }
        }
        o
    };
    let opened = morph(&morph(&m.data, true), false);
    // OpenCV's 8-bit Gaussian: the 1-D kernel in 16-bit fixed point (its sum 256), rows then columns, each rounded
    let k: Vec<f64> = (-2i64..=2).map(|i| (-((i * i) as f64) / (2.0 * 4.0)).exp()).collect();
    let ks: f64 = k.iter().sum();
    let kf: Vec<i64> = k.iter().map(|v| (v / ks * 256.0).round() as i64).collect();
    let refl = |i: i64, n: i64| -> usize {
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * n - 2 - i;
        }
        i.clamp(0, n - 1) as usize
    };
    let mut tmp = vec![0i64; w * h];
    for y in 0..h {
        for x in 0..w as i64 {
            tmp[y * w + x as usize] = (0..5).map(|t| kf[t] * opened[y * w + refl(x + t as i64 - 2, w as i64)] as i64).sum();
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h as i64 {
        for x in 0..w {
            let s: i64 = (0..5).map(|t| kf[t] * tmp[refl(y + t as i64 - 2, h as i64) * w + x]).sum();
            let v = ((s + (1 << 15)) >> 16).clamp(0, 255);
            out[y as usize * w + x] = if v < 127 { 0 } else { 255 };
        }
    }
    Picture { width: m.width, height: m.height, channels: 1, data: out }
}
