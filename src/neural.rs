// SPDX-License-Identifier: BSD-3-Clause
use crate::{
    field::{delta, rows, Rule},
    predict::{circ, lift, Net, Pixel},
};
use std::io::Read;

type Parsed<T> = Result<T, &'static str>;
type Header<'a> = (usize, u8, Vec<u8>, &'a [u8]);

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Parsed<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or("truncated neural stream")?;
        self.0 = tail;
        Ok(head)
    }
    fn byte(&mut self) -> Parsed<u8> {
        let (&byte, tail) = self.0.split_first().ok_or("truncated neural stream")?;
        self.0 = tail;
        Ok(byte)
    }
    fn word(&mut self) -> Parsed<usize> {
        let (head, tail) = self
            .0
            .split_first_chunk::<4>()
            .ok_or("missing neural length")?;
        self.0 = tail;
        Ok(u32::from_le_bytes(*head) as usize)
    }
    fn var(&mut self) -> Parsed<u32> {
        let mut v = 0;
        for shift in [0, 7, 14] {
            let b = self.byte()?;
            v |= u32::from(b & 127) << shift;
            if b < 128 {
                return Ok(v);
            }
        }
        Err("invalid model integer")
    }
}
// MSZIP uses 32 KiB Deflate blocks. Seed the decoder with an uncompressed
// non-final block containing the previous window, entirely in Rust.
fn mszip(src: &[u8], size: usize) -> Parsed<Vec<u8>> {
    let mut r = Reader(src);
    if r.take(6)? != [10, 81, 229, 192, 24, 0] {
        return Err("invalid MSZIP signature");
    }
    r.take(2)?;
    if r.word()? != size {
        return Err("invalid MSZIP size");
    }
    r.take(12)?;
    let mut out = Vec::with_capacity(size);
    while out.len() < size {
        let n = r.word()?;
        let chunk = r.take(n)?;
        let need = (size - out.len()).min(32768);
        if n == need {
            out.extend_from_slice(chunk);
            continue;
        }
        if !chunk.starts_with(b"CK") {
            return Err("invalid MSZIP block");
        }
        let prev = out.len().min(32768);
        let mut input = Vec::new();
        if prev != 0 {
            input.push(0);
            input.extend((prev as u16).to_le_bytes());
            input.extend((!(prev as u16)).to_le_bytes());
            input.extend_from_slice(&out[out.len() - prev..]);
        }
        input.extend_from_slice(&chunk[2..]);
        let mut z = flate2::read::DeflateDecoder::new(&input[..]);
        let mut raw = Vec::new();
        (&mut z)
            .take((prev + need + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|_| "invalid MSZIP data")?;
        if raw.len() != prev + need || z.total_in() as usize != input.len() {
            return Err("invalid MSZIP block size");
        }
        out.extend_from_slice(&raw[prev..]);
    }
    if !r.0.is_empty() {
        return Err("trailing MSZIP data");
    }
    Ok(out)
}
pub fn metadata(body: &[u8]) -> Parsed<Header<'_>> {
    let mut r = Reader(body);
    let kind = r.byte()?;
    let second = r.byte()?;
    let n = r.word()?;
    let m = r.word()?;
    if !(3456..=450000).contains(&n) {
        return Err("invalid model size");
    }
    let packed = (21..=26).contains(&kind);
    let (mode, prior) = if packed { (second, 1) } else { (kind, second) };
    if mode >= 64 || mode & 31 >= 20 || prior > 2 {
        return Err("invalid neural transform");
    }
    let raw = if packed {
        crate::digits::unpack(r.take(m)?, n, kind - 21)?
    } else if m == 0 {
        r.take(n)?.to_vec()
    } else if m <= n {
        mszip(r.take(m)?, n)?
    } else {
        return Err("invalid compressed model size");
    };
    Ok((mode as usize, prior, raw, r.0))
}
struct Model {
    mode: usize,
    prior: u8,
    nets: Vec<Net>,
    cdf: Vec<[u32; 257]>,
    rules: [Vec<Rule>; 3],
}
impl Model {
    fn parse(mode: usize, prior: u8, raw: &[u8]) -> Parsed<Self> {
        let mut r = Reader(raw);
        let mut nets = vec![];
        for _ in 0..3 {
            let mut input = [[0i8; 32]; 32];
            for row in &mut input {
                for (w, &byte) in row.iter_mut().zip(r.take(32)?) {
                    *w = byte as i8;
                }
            }
            let mut output = [0; 64];
            for w in &mut output {
                *w = i16::from_le_bytes([r.byte()?, r.byte()?]) as i32;
                if w.abs() > 1024 {
                    return Err("invalid predictor weight");
                }
            }
            nets.push(Net::new(input, output));
        }
        let mut cdf = vec![[0u32; 257]; 72];
        for row in &mut cdf {
            let k = r.var()? as usize;
            if k > 256 {
                return Err("invalid CDF length");
            }
            if k == 0 {
                continue;
            }
            for j in 1..k {
                row[j] = row[j - 1] + r.var()?;
                if row[j] > 16384 {
                    return Err("invalid CDF mass");
                }
            }
            row[k..].fill(16384)
        }
        let mut rules: [Vec<Rule>; 3] = Default::default();
        for channel in &mut rules {
            let count = r.byte()?;
            if count > 42 {
                return Err("too many prediction rules");
            }
            for _ in 0..count {
                let id = r.byte()?;
                if id >= 42 {
                    return Err("invalid prediction rule");
                }
                let mut table = vec![[0i8; 256 + 31]; rows(id)];
                for row in &mut table {
                    let k = r.byte()?;
                    if k > 16 {
                        return Err("invalid rule width");
                    }
                    if k == 0 {
                        continue;
                    }
                    let n = 1 << ((k - 1) % 8 + 1);
                    if k <= 8 {
                        for value in &mut row[..n] {
                            *value = r.byte()? as i8
                        }
                    } else {
                        let mask = r.take(n.div_ceil(8))?;
                        let mut value = 0;
                        for (j, v) in row[..n].iter_mut().enumerate() {
                            if mask[j / 8] & (1 << (j % 8)) != 0 {
                                value = r.byte()? as i8;
                                if !(-48..=48).contains(&value) {
                                    return Err("invalid rule weight");
                                }
                            }
                            *v = value;
                        }
                    }
                    for j in n..row.len() {
                        row[j] = row[j % n]
                    }
                }
                channel.push(Rule { id, table });
            }
        }
        if !r.0.is_empty() {
            return Err("trailing model data");
        }
        Ok(Self {
            mode,
            prior,
            nets,
            cdf,
            rules,
        })
    }
    // Each stripe starts with zero padding and its own rANS state. Use the
    // stripe offset to recover row parity without reading another stripe.
    fn stripe(&self, src: &[u8], rgb: &mut [u8], w: usize, y0: usize) -> Parsed<()> {
        let mut r = Reader(src);
        let mut state = r.word()? as u32;
        const START: u32 = 1 << 23;
        if !(START..START * 256).contains(&state) {
            return Err("invalid initial stripe state");
        }
        let h = rgb.len() / 3 / w;
        let s = w + 6;
        let pitch = (h + 6) * s;
        let m = self.mode & 31;
        let mut q = vec![0i32; 3 * pitch];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let j = (y + 3) * s + x + 3;
                    let i = c * pitch + j;
                    let px = Pixel {
                        q: &q,
                        i,
                        s,
                        pitch,
                        c,
                        phase: (x & 1) + 2 * ((y + y0) & 1),
                    };
                    let pred = self.nets[c].predict(px.features(self.prior, self.mode >= 32));
                    let row = &self.cdf[c * 24 + pred.0];
                    if row[256] != 16384 {
                        return Err("missing model distribution");
                    }
                    let low = state & 16383;
                    let (symbol, start, end) = px.interval(row, &self.rules[c], pred, low);
                    state = (end - start) * (state >> 14) + low - start;
                    while state < START {
                        state = (state << 8) | u32::from(r.byte()?)
                    }
                    let value = pred.1 + delta(symbol) * pred.2;
                    let bias = lift(m, c, q[j], q[j + pitch]);
                    q[i] = if m == 19 && c > 0 {
                        circ(value)
                    } else {
                        ((value + bias) & 255) - bias
                    };
                }
            }
        }
        if !r.0.is_empty() || state != START {
            return Err("invalid final stripe state");
        }
        let a = if m < 18 { (m / 6 + 1) % 3 } else { 0 };
        let b = if m < 18 {
            (a + if !(m / 3).is_multiple_of(2) { 1 } else { 2 }) % 3
        } else {
            1
        };
        for (i, pixel) in rgb.chunks_exact_mut(3).enumerate() {
            let j = (i / w + 3) * s + i % w + 3;
            let (l, u, v) = (q[j], q[j + pitch], q[j + 2 * pitch]);
            if m == 19 {
                let g = l - ((u + v + 2) >> 2);
                pixel.copy_from_slice(&[(g + u) as u8, g as u8, (g + v) as u8])
            } else {
                pixel[a] = l as u8;
                pixel[b] = (u + lift(m, 1, l, 0)) as u8;
                pixel[3 - a - b] = (v + lift(m, 2, l, u)) as u8;
            }
        }
        Ok(())
    }
}
pub fn decode(body: &[u8], w: usize, h: usize) -> Parsed<Vec<u8>> {
    let (mode, prior, raw, tail) = metadata(body)?;
    let model = Model::parse(mode, prior, &raw)?;
    // Validate every stripe boundary before allocating pixels or starting workers.
    let height = h.div_ceil(8).max(128);
    let mut streams = Reader(tail);
    let mut blocks = Vec::with_capacity(8);
    for _ in 0..h.div_ceil(height) {
        let n = streams.word()?;
        if n < 4 {
            return Err("missing stripe state");
        }
        blocks.push(streams.take(n)?);
    }
    if !streams.0.is_empty() {
        return Err("trailing stripe data");
    }
    let mut rgb = vec![0; w * h * 3];
    if blocks.len() == 1 {
        model.stripe(blocks[0], &mut rgb, w, 0)?;
    } else {
        // The offline viewer runs inside one Web Worker without shared memory.
        #[cfg(target_arch = "wasm32")]
        for (j, (dst, block)) in rgb.chunks_mut(height * w * 3).zip(blocks).enumerate() {
            model.stripe(block, dst, w, j * height)?;
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| -> Parsed<()> {
            let mut workers = Vec::with_capacity(blocks.len());
            for (j, (dst, block)) in rgb.chunks_mut(height * w * 3).zip(blocks).enumerate() {
                let model = &model;
                let task = std::thread::Builder::new()
                    .spawn_scoped(scope, move || model.stripe(block, dst, w, j * height))
                    .map_err(|_| "cannot start decoder worker")?;
                workers.push(task);
            }
            for worker in workers {
                worker.join().map_err(|_| "decoder worker failed")??;
            }
            Ok(())
        })?;
    }
    Ok(rgb)
}
