// SPDX-License-Identifier: BSD-3-Clause
//! Integer predictor. Fixed-point arithmetic must agree with the CUDA trainer.
#[cfg(all(target_arch = "x86_64", feature = "avx2"))]
#[allow(unsafe_code)]
mod avx2;

pub struct Net {
    input: [[i8; 32]; 32],
    output: [i32; 64],
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    packed: Option<avx2::Packed>,
}
// LOCO-I / JPEG-LS median edge detector. This is the base prediction
// before the learned residual correction. Keep it in sync with cuda/core.h.
fn med(a: i32, b: i32, c: i32) -> i32 {
    (a + b - c).clamp(a.min(b), a.max(b))
}
pub fn circ(x: i32) -> i32 {
    ((x + 128) & 255) - 128
}
pub fn lift(m: usize, c: usize, y: i32, u: i32) -> i32 {
    if c == 0 || m >= 18 {
        0
    } else if c == 1 || m.is_multiple_of(3) {
        y
    } else if m % 3 == 1 {
        y + u
    } else {
        y + (u >> 1)
    }
}
fn pool(q: &[i32], i: usize, s: usize, prior: u8) -> i32 {
    let (w, ww, www, n, nn, nnn) = (
        q[i - 1],
        q[i - 2],
        q[i - 3],
        q[i - s],
        q[i - 2 * s],
        q[i - 3 * s],
    );
    let (d, wnn, wwn, e, ne) = (
        q[i - s - 1],
        q[i - 2 * s - 1],
        q[i - s - 2],
        q[i - s + 1],
        q[i - 2 * s + 1],
    );
    let mut a = 0;
    let mut z = 0;
    let mut vote = |v: i32, g: i32, cost: i32| {
        let b = 8 + if prior == 0 { 0 } else { cost } + 4 * g;
        let weight = 1 + 262144 / (b * b);
        a += weight * v;
        z += weight;
    };
    vote(w, (w - ww).abs() + (n - d).abs(), 8);
    vote(n, (n - nn).abs() + (w - d).abs(), 8);
    vote(e, (w - n).abs() + (n - ne).abs(), 11);
    vote(d, (w - wwn).abs() + (n - wnn).abs(), 11);
    vote(
        n + w - d,
        (w - ww - d + wwn).abs() + (n - nn - d + wnn).abs(),
        16,
    );
    let extra = i32::from(prior == 2);
    vote(
        3 * w - 2 * ww,
        (w - 3 * ww + 2 * www).abs() + (n - 3 * d + 2 * wwn).abs(),
        15 + extra,
    );
    vote(
        3 * n - 2 * nn,
        (n - 3 * nn + 2 * nnn).abs() + (w - 3 * d + 2 * wnn).abs(),
        15 + extra,
    );
    vote(
        2 * n - d,
        (w - 2 * d + wwn).abs() + (n - 2 * nn + wnn).abs(),
        13 + extra,
    );
    (a + if a >= 0 { z / 2 } else { -z / 2 }) / z
}
pub struct Pixel<'a> {
    pub q: &'a [i32],
    pub i: usize,
    pub s: usize,
    pub pitch: usize,
    pub c: usize,
    pub phase: usize,
}
impl Pixel<'_> {
    pub fn features(&self, prior: u8, poly: bool) -> (i32, [i32; 32]) {
        let Self {
            q,
            i,
            s,
            pitch,
            c,
            phase,
        } = *self;
        let (l, n, d, r, ww, nn) = (
            q[i - 1],
            q[i - s],
            q[i - s - 1],
            q[i - s + 1],
            q[i - 2],
            q[i - 2 * s],
        );
        let grad = |k: usize| med(q[k - 1], q[k - s], q[k - s - 1]);
        let p = grad(i);
        let mut v = [0; 32];
        v[..16].copy_from_slice(&[
            8,
            l - p,
            n - p,
            d - p,
            r - p,
            ww - p,
            nn - p,
            q[i - s - 2] - p,
            q[i - 2 * s - 1] - p,
            q[i - 2 * s + 1] - p,
            q[i - s + 2] - p,
            q[i - 3] - p,
            pool(q, i, s, prior) - p,
            l - grad(i - 1),
            n - grad(i - s),
            r - grad(i - s + 1),
        ]);
        for j in 13..16 {
            v[j + 3] = v[j].abs()
        }
        v[19] = (l - n).abs();
        v[20] = (r - n).abs();
        if c > 0 {
            v[21] = p >> 1;
            // Plane 0 is complete for this stripe. Its right and lower neighbours
            // are available even when those positions in the current plane are not.
            let k = i - c * pitch;
            let y = q[k];
            let dy = y - grad(k);
            v[22..29].copy_from_slice(&[
                y - q[k - 1],
                y - q[k - s],
                y - q[k + 1],
                y - q[k + s],
                dy,
                dy.abs(),
                (y - 128) >> 2,
            ]);
            if c == 2 {
                let j = i - pitch;
                v[29..].copy_from_slice(&[q[j] - q[j - 1], q[j] - q[j - s], q[j] - grad(j)]);
            } else {
                v[29..].copy_from_slice(&[y - q[k - s - 1], y - q[k - s + 1], y - q[k + s + 1]])
            }
            if poly {
                let sx = if phase & 1 != 0 { 1 } else { -1 };
                let sy = if phase & 2 != 0 { 1 } else { -1 };
                v[16] = sx * (l - ww);
                v[17] = sy * (n - nn);
                v[18] = sx * (l - d);
                v[20] = sy * (n - d);
                v[21] = sx * 8;
                v[28] = sy * 8;
            }
        } else {
            v[21] = (p - 128) >> 2;
            let dd = d - grad(i - s - 1);
            v[22..].copy_from_slice(&[
                q[i - 3 * s] - p,
                q[i - 2 * s + 2] - p,
                q[i - 2 * s - 2] - p,
                q[i - s + 3] - p,
                dd,
                dd.abs(),
                (l - ww).abs(),
                (n - nn).abs(),
                (d - n).abs(),
                (d - l).abs(),
            ]);
        }
        (p, v.map(|x| x.clamp(-63, 63)))
    }
}
impl Net {
    pub fn new(input: [[i8; 32]; 32], output: [i32; 64]) -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
            packed: avx2::Packed::new(&input, &output),
            input,
            output,
        }
    }
    fn portable(&self, f: [i32; 32]) -> (i32, i32) {
        let (mut a, mut b) = (0, 0);
        for j in 0..32 {
            let dot = self.input[j]
                .iter()
                .zip(&f)
                .map(|(&w, x)| w as i32 * x)
                .sum::<i32>()
                .clamp(0, 32767);
            a += dot * self.output[j];
            b += dot * self.output[32 + j];
        }
        (a, b)
    }
    #[inline]
    fn evaluate(&self, f: [i32; 32]) -> (i32, i32) {
        #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
        if let Some(packed) = &self.packed {
            return packed.evaluate(f);
        }
        self.portable(f)
    }
    // Match CUDA's integer rounding. The fractional part determines the
    // residual direction and splits the five smallest scale bins in two.
    pub fn predict(&self, (base, f): (i32, [i32; 32])) -> (usize, i32, i32) {
        let (a, b) = self.evaluate(f);
        let step = (a + 65536) >> 17;
        let frac = a - step * 131072;
        let scale = ((b + 2359296) >> 19).clamp(0, 18);
        let ctx = if scale < 5 {
            scale * 2 + i32::from(frac.abs() > 32768)
        } else {
            scale + 5
        };
        (ctx as usize, base + step, if frac < 0 { -1 } else { 1 })
    }
}
