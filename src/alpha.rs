// SPDX-License-Identifier: BSD-3-Clause
//! Lossless alpha prediction. RGB has already been decoded, including hidden colors.
use crate::{digits::Binary, Image};

fn context(rgb: &Image, a: &[u8], i: usize, guided: bool) -> (u8, usize) {
    let w = rgb.width;
    let left = !i.is_multiple_of(w);
    let up = i >= w;
    let l = if left { a[i - 1] } else { 0 };
    let u = if up { a[i - w] } else { 0 };
    let d = if up && left { a[i - w - 1] } else { 0 };
    let r = if up && !(i + 1).is_multiple_of(w) {
        a[i - w + 1]
    } else {
        u
    };
    let pred =
        (i16::from(l) + i16::from(u) - i16::from(d)).clamp(l.min(u) as i16, l.max(u) as i16) as u8;
    let grad = l.abs_diff(u).max(d.abs_diff(l)).max(u.abs_diff(r));
    // Separate near-endpoint predictor values where clipping skews the residual.
    let texture = if grad <= 2 {
        usize::from(grad)
    } else {
        1 + (u16::from(grad) + 1).ilog2() as usize
    };
    let level = match pred {
        0..=7 => pred as usize,
        8..=63 => 8,
        64..=191 => 9,
        192..=247 => 10,
        248..=255 => 11 + usize::from(pred - 248),
    };
    let mut ctx = texture * 19 + level;
    if guided {
        let px = |j: usize| &rgb.pixels[3 * j..3 * j + 3];
        let here = px(i);
        let diff = |j: usize| {
            here.iter()
                .zip(px(j))
                .map(|(&x, &y)| x.abs_diff(y))
                .max()
                .unwrap()
        };
        let dl = if left { diff(i - 1) } else { 255 };
        let du = if up { diff(i - w) } else { 255 };
        let class = if here == [0, 0, 0] {
            0
        } else if dl.min(du) < 7 {
            1
        } else if dl.min(du) < 32 {
            2
        } else {
            3
        };
        ctx = 4 * ctx + class;
        if dl.min(du) <= 2 && dl.max(du) > 16 && l.abs_diff(u) > 8 {
            return (if dl < du { l } else { u }, ctx);
        }
    }
    (pred, ctx)
}

fn code(c: &mut Binary, ctx: usize, delta: u8) -> u8 {
    let v = (delta << 1) ^ ((delta as i8 >> 7) as u8);
    let base = ctx * 256;
    if c.bit(base, u8::from(v != 0)) == 0 {
        return 0;
    }
    let mut tree = 1;
    for bit in (0..8).rev() {
        tree = 2 * tree + usize::from(c.bit(base + tree, (v >> bit) & 1));
    }
    let x = tree as u8;
    if x == 0 {
        c.failed = true;
    }
    (x >> 1) ^ 0u8.wrapping_sub(x & 1)
}
pub fn encode(rgb: &Image, a: &[u8], guided: bool) -> Vec<u8> {
    let mut c = Binary::alpha(None);
    for (i, &x) in a.iter().enumerate() {
        let (p, k) = context(rgb, a, i, guided);
        code(&mut c, k, x.wrapping_sub(p));
    }
    c.finish()
}
pub fn decode(rgb: &Image, data: &[u8], guided: bool) -> Result<Vec<u8>, String> {
    if data.len() < 4 {
        return Err("short alpha stream".into());
    }
    let mut c = Binary::alpha(Some(data));
    let mut a = vec![0; rgb.width * rgb.height];
    for i in 0..a.len() {
        let (p, k) = context(rgb, &a, i, guided);
        a[i] = p.wrapping_add(code(&mut c, k, 0));
        if c.failed {
            return Err("short alpha stream".into());
        }
    }
    if !c.valid_end() {
        return Err("invalid alpha ending".into());
    }
    Ok(a)
}
