// SPDX-License-Identifier: BSD-3-Clause
//! Causal palette for graphics. A colour enters the dictionary on first
//! use. In partial mode rare colours are literals and consume no index.
use crate::{digits::Binary, Image};
use std::collections::BTreeMap;

pub(super) const LIMIT: usize = 4096;
type Rgb = [u8; 3];
type Counts = BTreeMap<Rgb, usize>;

// Encode first occurrences as G, R-G, B-G differences from the last literal.
fn literal(c: &mut Binary, previous: &mut Rgb, rgb: Rgb) -> Rgb {
    let [r, g, b] = rgb;
    let components = [g, r.wrapping_sub(g), b.wrapping_sub(g)];
    for (i, x) in previous.iter_mut().enumerate() {
        let d = components[i].wrapping_sub(*x);
        let v = (d << 1) ^ ((d as i8 >> 7) as u8);
        let mut node = 1;
        for shift in (0..8).rev() {
            let bit = c.bit(1024 + 256 * i + node, (v >> shift) & 1);
            node = node * 2 + bit as usize;
        }
        let z = node as u8;
        *x = x.wrapping_add((z >> 1) ^ 0u8.wrapping_sub(z & 1));
    }
    let [g, r, b] = *previous;
    [r.wrapping_add(g), g, b.wrapping_add(g)]
}

// Zero means a literal. Both sides build this history from decoded pixels.
struct History {
    row: Vec<u16>,
    after: Vec<[u16; 2]>,
    recent: [u16; 8],
}

impl History {
    fn symbol(&self, c: &mut Binary, neighbours: [u16; 5], n: usize, hint: u16) -> u16 {
        let [l, u, d, r, ll] = neighbours;
        let ctx = usize::from(l == u)
            + 2 * usize::from(l == d)
            + 4 * usize::from(u == d)
            + 8 * usize::from(u == r)
            + 16 * usize::from(l == ll);
        let [a, b] = self.after[l as usize];
        let [e, f] = self.after[u as usize];
        let choices = [l, u, r, d, a, e, b, f, 1];
        for (j, &id) in choices.iter().enumerate() {
            if id != 0
                && id as usize <= n
                && !choices[..j].contains(&id)
                && c.bit(32 * j + ctx, u8::from(hint == id)) != 0
            {
                return id;
            }
        }
        if c.bit(300 + ctx, u8::from(hint == 0)) != 0 {
            return 0;
        }
        for (j, &id) in self.recent.iter().enumerate() {
            if id != 0 && !choices.contains(&id) && c.bit(352 + j, u8::from(hint == id)) != 0 {
                return id;
            }
        }
        // The depth follows the current dictionary size. The tree uses
        // fixed bit positions so its statistics survive palette growth.
        let mut prefix = 0;
        for bit in (0..LIMIT.ilog2()).rev() {
            let mid = prefix | (1 << bit);
            let node = (LIMIT + prefix) >> (bit + 1);
            if mid < n && c.bit(LIMIT + node, u8::from(hint as usize > mid)) != 0 {
                prefix = mid;
            }
        }
        (prefix + 1) as u16
    }
    fn update(&mut self, l: u16, u: u16, id: u16) {
        if id == 0 || l == id && u == id {
            return;
        }
        for prev in [l, u] {
            let pair = &mut self.after[prev as usize];
            if id != prev && id != pair[0] {
                *pair = [id, pair[0]];
            }
        }
        if id != self.recent[0] {
            let pos = self.recent.iter().position(|&x| x == id).unwrap_or(7);
            self.recent[..=pos].rotate_right(1);
            self.recent[0] = id;
        }
    }
}

fn process(
    c: &mut Binary,
    w: usize,
    h: usize,
    source: Option<(&[u8], &Counts)>,
    partial: bool,
) -> Option<Vec<u8>> {
    let mut out = if source.is_none() {
        Vec::with_capacity(3 * w * h)
    } else {
        vec![]
    };
    let mut ids = BTreeMap::new();
    let mut palette = vec![[0; 3]];
    let mut hist = History {
        row: vec![0; w + 2],
        after: vec![[0; 2]; LIMIT + 1],
        recent: [0; 8],
    };
    let mut previous = [0; 3];
    for y in 0..h {
        let (mut ll, mut l, mut d) = (0, 0, 0);
        for x in 1..=w {
            let u = hist.row[x];
            let r = hist.row[x + 1];
            let mut pixel = [0; 3];
            let mut hint = 0;
            if let Some((bytes, _)) = source {
                let p = 3 * (y * w + x - 1);
                pixel.copy_from_slice(&bytes[p..p + 3]);
                hint = if l != 0 && palette[l as usize] == pixel {
                    l
                } else if u != 0 && palette[u as usize] == pixel {
                    u
                } else {
                    *ids.get(&pixel).unwrap_or(&0)
                };
            }
            let mut id = hist.symbol(c, [l, u, d, r, ll], palette.len() - 1, hint);
            if id == 0 {
                let keep = !partial
                    || c.bit(
                        360,
                        u8::from(source.is_some_and(|(_, freq)| freq[&pixel] > 1)),
                    ) != 0;
                pixel = literal(c, &mut previous, pixel);
                if keep {
                    if palette.len() > LIMIT {
                        return None;
                    }
                    id = palette.len() as u16;
                    palette.push(pixel);
                    if source.is_some() {
                        ids.insert(pixel, id);
                    }
                }
            } else {
                pixel = *palette.get(id as usize)?;
            }
            if c.failed {
                return None;
            }
            if source.is_none() {
                out.extend_from_slice(&pixel);
            }
            hist.update(l, u, id);
            hist.row[x] = id;
            (ll, l, d) = (l, id, u);
        }
    }
    Some(out)
}

pub(super) fn encode(img: &Image, freq: &Counts, partial: bool) -> Vec<u8> {
    let mut c = Binary::new(None);
    process(
        &mut c,
        img.width,
        img.height,
        Some((&img.pixels, freq)),
        partial,
    )
    .expect("bounded palette");
    let mut out = vec![27, u8::from(partial)];
    out.extend(c.finish());
    out
}

pub(super) fn decode(data: &[u8], w: usize, h: usize) -> Vec<u8> {
    if data.len() < 5 || data[0] > 1 {
        return vec![];
    }
    let mut c = Binary::new(Some(&data[1..]));
    match process(&mut c, w, h, None, data[0] != 0) {
        Some(out) if c.valid_end() => out,
        _ => vec![],
    }
}
