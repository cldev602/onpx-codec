// SPDX-License-Identifier: BSD-3-Clause
pub fn spatial(b: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (dx, dy, s) = (b[0] as usize, b[1] as usize, b[2] as usize);
    let kind = b[3];
    if dx == 0
        || dx > w
        || dy == 0
        || dy > h
        || s + dx > w
        || kind > 2
        || b[4..10].iter().any(|&x| x > 8)
        || b[16] > 1
    {
        return vec![];
    }
    let mut storage;
    let data = if b[16] == 1 {
        use flate2::{Decompress, FlushDecompress, Status};
        storage = vec![0; 3 * w * h + 1];
        let mut z = Decompress::new(true);
        if !matches!(
            z.decompress(&b[17..], &mut storage, FlushDecompress::Finish),
            Ok(Status::StreamEnd)
        ) || z.total_in() as usize != b.len() - 17
            || z.total_out() as usize >= storage.len()
        {
            return vec![];
        }
        &storage[..z.total_out() as usize]
    } else {
        &b[17..]
    };
    let mut pos = 0;
    let mut v = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let i = (y * w + x) * 3 + c;
                let (k, p) = match kind {
                    0 if x >= dx => (b[4 + c], v[i - dx * 3].wrapping_add(b[10 + c])),
                    0 if y >= dy => (b[7 + c], v[i - 3 * w * dy + 3 * s].wrapping_add(b[13 + c])),
                    1 if x > 0 && y > 0 => (
                        b[4 + c],
                        v[i - 3]
                            .wrapping_add(v[i - 3 * w])
                            .wrapping_sub(v[i - 3 * w - 3])
                            .wrapping_add(b[10 + c]),
                    ),
                    2 if c == 2 => (
                        b[6],
                        v[i - 2]
                            .wrapping_mul(b[10])
                            .wrapping_add(v[i - 1].wrapping_mul(b[11]))
                            .wrapping_add(b[12]),
                    ),
                    _ => (0, 0),
                };
                let mask = ((1u16 << k) - 1) as u8;
                let mut value = p & mask;
                if k < 8 {
                    let j = pos / 8;
                    let Some(&lo) = data.get(j) else {
                        return vec![];
                    };
                    let digit = (lo as u16 | ((data.get(j + 1).copied().unwrap_or(0) as u16) << 8))
                        >> (pos % 8);
                    value |= (digit << k) as u8;
                    pos += 8 - k as usize;
                }
                v[i] = value;
            }
        }
    }
    if pos.div_ceil(8) != data.len() || (pos % 8 != 0 && data[pos / 8] >> (pos % 8) != 0) {
        return vec![];
    }
    v
}
use crate::Image;
use std::io::Write;
type Triple = [u8; 3];
fn relation(diffs: impl Iterator<Item = Triple>) -> (Triple, Triple) {
    let mut it = diffs;
    let Some(first) = it.next() else {
        return ([0; 3], [0; 3]);
    };
    let mut mask = [0u8; 3];
    for v in it {
        for c in 0..3 {
            mask[c] |= first[c] ^ v[c]
        }
        if mask.iter().all(|v| v & 1 != 0) {
            break;
        }
    }
    (mask.map(|m| m.trailing_zeros() as u8), first)
}
fn pack(img: &Image, params: [u8; 4], k: Triple, t: Triple, b: Triple, d: Triple) -> Vec<u8> {
    let mut out = vec![30];
    out.extend(params);
    out.extend(k);
    out.extend(t);
    out.extend(b);
    out.extend(d);
    let mut free = vec![];
    let mut bits = 0;
    let mut buffer = 0u16;
    for (i, &x) in img.pixels.iter().enumerate() {
        let (y, u, c) = (i / 3 / img.width, i / 3 % img.width, i % 3);
        let depth = match params[3] {
            0 if u >= params[0] as usize => k[c],
            0 if y >= params[1] as usize => t[c],
            1 if y > 0 && u > 0 => k[c],
            2 if c == 2 => k[2],
            _ => 0,
        };
        buffer |= ((x as u16) >> depth) << bits;
        bits += 8 - depth;
        if bits >= 8 {
            free.push(buffer as u8);
            buffer >>= 8;
            bits -= 8
        }
    }
    if bits > 0 {
        free.push(buffer as u8)
    }
    let mut deflater = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    deflater.write_all(&free).unwrap();
    let zipped = deflater.finish().unwrap();
    if zipped.len() < free.len() {
        out.push(1);
        out.extend(zipped)
    } else {
        out.push(0);
        out.extend(free)
    }
    out
}
// Reject any low-bit relation that fails on even one sample. The decoder
// can omit those bits only when the relation holds throughout its domain.
pub fn candidates(img: &Image) -> Vec<Vec<u8>> {
    let (w, h) = (img.width, img.height);
    let a = &img.pixels;
    let mut out = vec![];
    let diff =
        |i: usize, j: usize| std::array::from_fn(|c| a[i * 3 + c].wrapping_sub(a[j * 3 + c]));
    let mut best = (0, w, [0; 3], [0; 3]);
    for dx in 1..=64.min(w - 1) {
        let (k, b) =
            relation((0..h).flat_map(|y| (dx..w).map(move |x| diff(y * w + x, y * w + x - dx))));
        let score = k.iter().sum::<u8>() as usize * (w - dx);
        if score > best.0 {
            best = (score, dx, k, b)
        }
        if score == 24 * (w - dx) {
            break;
        }
    }
    let (_, dx, k, b) = best;
    if dx <= 255 {
        let mut v = (0, 1, 0, [0; 3], [0; 3]);
        for dy in 1..=64.min(h - 1) {
            for s in 0..=31.min(w - dx) {
                let (t, d) = relation(
                    (dy..h)
                        .flat_map(|y| (0..dx).map(move |x| diff(y * w + x, (y - dy) * w + x + s))),
                );
                let score = t.iter().sum::<u8>() as usize * (h - dy);
                if score > v.0 {
                    v = (score, dy, s, t, d)
                }
                if score == 24 * (h - dy) {
                    break;
                }
            }
            if v.0 == 24 * (h - dy) {
                break;
            }
        }
        if best.0 + v.0 > 0 {
            out.push(pack(
                img,
                [dx as u8, v.1 as u8, v.2 as u8, 0],
                k,
                v.3,
                b,
                v.4,
            ))
        }
    }
    let (k, b) = relation((1..h).flat_map(|y| {
        (1..w).map(move |x| {
            let i = y * w + x;
            let l: Triple = diff(i, i - 1);
            let u: Triple = diff(i - w, i - w - 1);
            std::array::from_fn(|c| l[c].wrapping_sub(u[c]))
        })
    }));
    if k != [0; 3] {
        out.push(pack(img, [1, 1, 0, 1], k, [0; 3], b, [0; 3]))
    }
    // Lift blue-channel congruences one bit at a time, validating every pixel.
    let mut pairs = vec![(0u8, 0u8)];
    let mut depth = 0;
    for j in 0..8 {
        let bit = 1u8 << j;
        let mask = bit.wrapping_mul(2).wrapping_sub(1);
        let mut next = vec![];
        'search: for &(u, v) in &pairs {
            for x in [0, bit] {
                for y in [0, bit] {
                    let (r, g) = (u + x, v + y);
                    let residual = |p: &[u8]| {
                        p[2].wrapping_sub(r.wrapping_mul(p[0]))
                            .wrapping_sub(g.wrapping_mul(p[1]))
                    };
                    let first = residual(a);
                    if a.chunks_exact(3).all(|p| (residual(p) ^ first) & mask == 0) {
                        next.push((r, g));
                        if next.len() == 16 {
                            break 'search;
                        }
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        pairs = next;
        depth = j + 1;
    }
    if depth != 0 {
        let (r, g) = pairs[0];
        let bias = a[2]
            .wrapping_sub(r.wrapping_mul(a[0]))
            .wrapping_sub(g.wrapping_mul(a[1]));
        out.push(pack(
            img,
            [1, 1, 0, 2],
            [0, 0, depth],
            [0; 3],
            [r, g, bias],
            [0; 3],
        ))
    }
    out
}
