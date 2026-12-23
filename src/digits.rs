// SPDX-License-Identifier: BSD-3-Clause
//! Exact affine constraints over F2 in blocks of byte-valued model parameters.
//! A flag and all coefficients are paid for. Mode 0 codes all bits as a control.
pub(crate) struct Binary<'a> {
    pub(crate) failed: bool,
    low: u32,
    high: u32,
    value: u32,
    source: Option<&'a [u8]>,
    output: Vec<u8>,
    counts: Vec<[u32; 2]>,
}
impl<'a> Binary<'a> {
    pub(crate) fn new(input: Option<&'a [u8]>) -> Self {
        let value = input.map_or(0, |x| u32::from_be_bytes(x[..4].try_into().unwrap()));
        Self {
            failed: false,
            low: 0,
            high: u32::MAX,
            value,
            source: input.map(|x| &x[4..]),
            output: vec![],
            counts: vec![[1, 1]; 8192],
        }
    }
    pub(crate) fn alpha(input: Option<&'a [u8]>) -> Self {
        let mut c = Self::new(input);
        c.counts.resize(10 * 19 * 4 * 256, [1, 1]);
        c
    }
    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.output.extend(self.low.to_be_bytes());
        self.output
    }
    pub(crate) fn valid_end(&self) -> bool {
        !self.failed && self.source.is_some_and(|s| s.is_empty()) && self.value == self.low
    }
    pub(crate) fn bit(&mut self, key: usize, hint: u8) -> u8 {
        if self.failed {
            return 0;
        }
        let p = &mut self.counts[key];
        let cut =
            self.low + ((self.high - self.low) as u64 * p[0] as u64 / (p[0] + p[1]) as u64) as u32;
        let b = if self.source.is_some() {
            (self.value > cut) as u8
        } else {
            hint
        };
        if b == 0 {
            self.high = cut
        } else {
            self.low = cut + 1
        }
        p[b as usize] += 2;
        if p[0] + p[1] > 4096 {
            p[0] = p[0].div_ceil(2);
            p[1] = p[1].div_ceil(2);
        }
        while (self.high ^ self.low) < 1 << 24 {
            if let Some(src) = self.source {
                if src.is_empty() {
                    self.failed = true;
                    return 0;
                }
                self.value = (self.value << 8) | src[0] as u32;
                self.source = Some(&src[1..]);
            } else {
                self.output.push((self.low >> 24) as u8)
            }
            self.low <<= 8;
            self.high = (self.high << 8) | 255;
        }
        b
    }
}
// Each pivot stores both a reduced column and its expression in earlier columns.
fn equations(x: &[u8], mode: u8) -> [Option<u16>; 8] {
    let mut rules = [None; 8];
    let mut basis = [(0u64, 0u16); 64];
    basis[0] = (u64::MAX >> (64 - x.len()), 256);
    for j in (0..8).rev() {
        let mut col = 0u64;
        for (i, b) in x.iter().enumerate() {
            col |= (((b >> j) & 1) as u64) << i;
        }
        if mode == 1 || mode == 4 {
            if col == 0 {
                rules[j] = Some(0)
            }
            continue;
        }
        let mut mask = 0;
        while col != 0 {
            let idx = col.trailing_zeros() as usize;
            let (v, m) = basis[idx];
            if v == 0 {
                basis[idx] = (col, mask | (1 << j));
                break;
            }
            mask ^= m;
            col ^= v;
        }
        if col == 0 {
            rules[j] = Some(mask)
        }
    }
    rules
}
fn fold(x: u8) -> u8 {
    (x << 1) ^ ((x as i8 >> 7) as u8)
}
fn unfold(x: u8) -> u8 {
    (x >> 1) ^ 0u8.wrapping_sub(x & 1)
}
fn run(x: &mut [u8], mode: u8, c: &mut Binary) -> usize {
    assert!(mode <= 5);
    let mut dropped = 0;
    let mut prev = 0u8;
    let width = match mode {
        3 => 64,
        4 | 5 => 32,
        _ => 16,
    };
    for (index, block) in x.chunks_mut(width).enumerate() {
        if c.failed {
            break;
        }
        let kind = usize::from(index * width >= 3456);
        let enc = c.source.is_none();
        if enc {
            for b in block.iter_mut() {
                *b = fold(*b)
            }
        }
        let mut rules = if mode > 0 && enc {
            equations(block, mode)
        } else {
            [None; 8]
        };
        if mode > 0 {
            let mut rank = 0;
            for j in (0..8).rev() {
                let v = rules[j].unwrap_or(0);
                let flag = c.bit(4096 + kind * 128 + j * 9 + rank, rules[j].is_some() as u8);
                if flag != 0 {
                    let mut m = 0;
                    if matches!(mode, 2 | 3 | 5) && c.bit(4400 + kind * 8 + j, (v != 0) as u8) != 0
                    {
                        for r in j + 1..=8 {
                            m |= (c.bit(4500 + j * 9 + r, ((v >> r) & 1) as u8) as u16) << r;
                        }
                    }
                    rules[j] = Some(m);
                    dropped += block.len();
                } else {
                    rank += 1
                }
            }
        }
        // On sparse blocks use the free-plane count to predict the size of a digit.
        let rank = rules.iter().filter(|p| p.is_none()).count();
        for b in block.iter_mut() {
            let mut a = 0u8;
            let level = if prev == 0 {
                0
            } else if prev < 8 {
                1
            } else if prev < 32 {
                2
            } else {
                3
            };
            for j in (0..8).rev() {
                let bit = if let Some(mask) = rules[j] {
                    (((a as u16 | 256) & mask).count_ones() & 1) as u8
                } else {
                    let prefix = (256usize + a as usize) >> (j + 1);
                    let context = if mode >= 4 && prefix == 1 {
                        5000 + (kind * 4 + level) * 80 + rank * 8 + j
                    } else {
                        (kind * 4 + level) * 256 + prefix
                    };
                    c.bit(context, (*b >> j) & 1)
                };
                a |= bit << j;
            }
            if enc {
                assert_eq!(*b, a);
            }
            prev = a;
            *b = unfold(a);
        }
    }
    dropped
}
pub fn pack(src: &[u8], mode: u8) -> (Vec<u8>, usize) {
    let mut c = Binary::new(None);
    let dropped = run(&mut src.to_vec(), mode, &mut c);
    c.output.extend_from_slice(&c.low.to_be_bytes());
    (c.output, dropped)
}
pub fn unpack(src: &[u8], size: usize, mode: u8) -> Result<Vec<u8>, &'static str> {
    if src.len() < 4 || mode > 5 || size > 450000 {
        return Err("invalid packed model header");
    }
    let mut c = Binary::new(Some(src));
    let mut result = vec![0; size];
    run(&mut result, mode, &mut c);
    if !c.valid_end() {
        return Err("invalid packed model stream");
    }
    Ok(result)
}
// Low-colour fallback. Code equality with previously decoded neighbours,
// then a truncated binary tree for a colour not reached by the match tests.
fn indices(c: &mut Binary, a: &mut [u8], w: usize, n: usize) {
    for i in 0..a.len() {
        let x = i % w;
        let l = if x > 0 { a[i - 1] } else { 0 };
        let u = if i >= w { a[i - w] } else { 0 };
        let d = if x > 0 && i >= w { a[i - w - 1] } else { 0 };
        let r = if x + 1 < w && i >= w { a[i - w + 1] } else { 0 };
        let ctx = (l == u) as usize
            + 2 * (l == d) as usize
            + 4 * (u == d) as usize
            + 8 * (u == r) as usize;
        let candidates = [l, u, d, r, 0];
        let mut hit = None;
        for j in 0..5 {
            let col = candidates[j];
            if !candidates[..j].contains(&col) && c.bit(16 * j + ctx, (a[i] == col) as u8) != 0 {
                hit = Some(col);
                break;
            }
        }
        if let Some(col) = hit {
            a[i] = col;
            continue;
        }
        let (mut lo, mut hi, mut node) = (0, n, 1usize);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            let go = c.bit(128 + node, (a[i] as usize >= mid) as u8);
            if go != 0 {
                lo = mid
            } else {
                hi = mid
            }
            node = node * 2 + go as usize;
        }
        a[i] = lo as u8;
    }
}
pub fn palette(a: &mut [u8], w: usize, n: usize) -> Vec<u8> {
    let mut c = Binary::new(None);
    indices(&mut c, a, w, n);
    c.output.extend_from_slice(&c.low.to_be_bytes());
    c.output
}
pub fn colours(data: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = data[0] as usize + 1;
    let mut c = Binary::new(Some(&data[1 + 3 * n..]));
    let mut a = vec![0; w * h];
    indices(&mut c, &mut a, w, n);
    if c.failed || !c.source.unwrap().is_empty() || c.value != c.low {
        return vec![];
    }
    let mut out = Vec::with_capacity(3 * w * h);
    for v in a {
        let p = 1 + v as usize * 3;
        out.extend_from_slice(&data[p..p + 3]);
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_affine() {
        let x: Vec<u8> = (0..16).map(|i| i * 16 + ((i * 3) & 7)).collect();
        let rules = equations(&x, 2);
        assert_eq!(rules[3], Some(0));
        assert_eq!(rules[0], Some(16));
        let y: Vec<u8> = (0..16).map(|i| i * 16 + 1).collect();
        assert_eq!(equations(&y, 2)[0], Some(256));
    }
    #[test]
    fn round_trip() {
        for n in [1, 15, 16, 17, 64, 71, 47000] {
            for m in 0..=5 {
                let x: Vec<u8> = (0..n)
                    .map(|i| if i % 17 == 0 { 0 } else { (i * 31) as u8 })
                    .collect();
                let (raw, _) = pack(&x, m);
                assert_eq!(x, unpack(&raw, n, m).unwrap());
            }
        }
    }
}
