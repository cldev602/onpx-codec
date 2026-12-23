// SPDX-License-Identifier: BSD-3-Clause
use crate::predict::{circ, Pixel};
pub struct Rule {
    pub id: u8,
    // Repeat the first 31 entries so a wrapped window is one contiguous load.
    pub table: Vec<[i8; 256 + 31]>,
}
pub fn rows(id: u8) -> usize {
    match id {
        1 | 5 | 17 => 32,
        2 => 256,
        16 => 16,
        21 => 64,
        22 | 23 | 26 => 24,
        24 | 25 | 27 | 28 | 35 | 36 => 12,
        38 | 39 => 4,
        6..=11 | 18 | 29..=34 | 37 | 40 | 41 => 6,
        _ => 1,
    }
}
impl Pixel<'_> {
    fn project(&self, id: u8, ctx: usize) -> (usize, i32) {
        let Self {
            q,
            i,
            s,
            pitch,
            c,
            phase,
        } = *self;
        let (l, n, ll, nn, d) = (
            q[i - 1] & 255,
            q[i - s] & 255,
            q[i - 2] & 255,
            q[i - 2 * s] & 255,
            q[i - s - 1] & 255,
        );
        let y0 = i - c * pitch;
        let (y, yl, yn) = if c > 0 {
            (q[y0] & 255, q[y0 - 1] & 255, q[y0 - s] & 255)
        } else {
            (0, 0, 0)
        };
        let (u, ul, un) = if c == 2 {
            (
                q[i - pitch] & 255,
                q[i - pitch - 1] & 255,
                q[i - pitch - s] & 255,
            )
        } else {
            (0, 0, 0)
        };
        let b = ctx / 4;
        let (xrow, yrow) = (b * 2 + (phase & 1), b * 2 + (phase >> 1));
        match id {
            0 => (0, 0),
            1 => (y as usize >> 3, 0),
            2 => (u as usize, 0),
            3 => (0, y),
            4 => (0, y + u),
            5 => (y as usize >> 3, y),
            6 => (b, -l),
            7 => (b, -n),
            8 => (b, 2 * ll - 3 * l),
            9 => (b, 2 * nn - 3 * n),
            10 => (b, ll - 2 * l),
            11 => (b, nn - 2 * n),
            12 => (0, 2 * u),
            13 => (0, -2 * u),
            14 => (0, -u),
            15 => (0, u),
            16 => (u as usize >> 4, y),
            17 => (((u + y) & 255) as usize >> 3, 0),
            18 => (b, 0),
            19 => (0, y - 2 * u),
            20 => (0, (y + ((y + u) & 255)) >> 1),
            21 => (((y >> 5) * 8 + (u >> 5)) as usize, 0),
            22 | 23 => (
                b * 4 + (circ(l - n).unsigned_abs() as usize / 3).min(3),
                if id == 22 { -l } else { -n },
            ),
            24 => (xrow, ll - 2 * l),
            25 => (yrow, nn - 2 * n),
            26 => (b * 4 + phase, d - l - n),
            27 => (xrow, -l),
            28 => (yrow, -n),
            29 => (b, -l + y - yl),
            30 => (b, -n + y - yn),
            31 => (b, -l + u - ul),
            32 => (b, -n + u - un),
            33 => (b, -l - u + ul),
            34 => (b, -n - u + un),
            35 => (xrow, ll - 3 * l + n),
            36 => (yrow, nn - 3 * n + l),
            37 => (b, d - l - n),
            38 => (phase, 0),
            39 => (phase, -u),
            40 => (b, -l + (circ(u - ul) >> 1)),
            41 => (b, -n + (circ(u - un) >> 1)),
            _ => unreachable!(),
        }
    }
    pub fn interval(
        &self,
        row: &[u32; 257],
        rules: &[Rule],
        forecast: (usize, i32, i32),
        low: u32,
    ) -> (usize, u32, u32) {
        let (ctx, pred, dir) = forecast;
        // Correction rules redistribute the mass of symbols 0..31. Their
        // combined mass stays fixed, so higher symbols keep their intervals.
        let mass = row[32];
        if rules.is_empty() || mass <= 32 || low >= mass {
            let j = row.partition_point(|&v| v <= low) - 1;
            return (j, row[j], row[j + 1]);
        }
        // delta(j) is 0,-1,+1,...,-16. Accumulate contiguous windows
        // before permuting once into symbol order. At most 42 signed bytes
        // contribute to each lane, so even legacy tables fit in i16.
        let mut scores = [0i16; 32];
        let center = if dir > 0 { 16 } else { 15 };
        for rule in rules {
            let (index, bias) = self.project(rule.id, ctx);
            let start = (pred + bias - center) as u8 as usize;
            let window = &rule.table[index][start..start + 32];
            for (s, &x) in scores.iter_mut().zip(window) {
                *s += i16::from(x);
            }
        }
        let mut weights = [0u64; 32];
        let mut sum = 0;
        for j in 0..32 {
            let index = (center + dir * delta(j)) as usize;
            let k = (scores[index] + 64).clamp(0, 128) as usize;
            sum += GAINS[k] * u64::from(row[j + 1] - row[j]);
            weights[j] = sum;
        }
        // hi(j) > low iff (j+1)*sum + prefix[j]*(mass-32) >= (low+1)*sum.
        // sum <= 2^24 * 2^14, so these products fit in u64. Only divide
        // for the two endpoints we actually need for the rANS update.
        let target = u64::from(low + 1) * sum;
        let factor = u64::from(mass - 32);
        let mut prev = 0;
        for (j, &w) in weights.iter().enumerate() {
            let next = w * factor;
            if next + (j as u64 + 1) * sum >= target {
                return (
                    j,
                    j as u32 + (prev / sum) as u32,
                    j as u32 + 1 + (next / sum) as u32,
                );
            }
            prev = next;
        }
        unreachable!()
    }
}
pub fn delta(j: usize) -> i32 {
    (j as i32 >> 1) ^ -(j as i32 & 1)
}

const GAINS: [u64; 129] = {
    let mut table = [0; 129];
    let mut k = 0;
    while k <= 128 {
        let v = [65536u64, 71468, 77936, 84990, 92682, 101070, 110218, 120194][k & 7];
        table[k] = (v << (k >> 3)) >> 8;
        k += 1;
    }
    table
};

#[test]
fn wrapped_probabilities_have_exact_endpoints() {
    let px = Pixel {
        q: &[0; 49],
        i: 24,
        s: 7,
        pitch: 49,
        c: 0,
        phase: 0,
    };
    let cdf = std::array::from_fn(|j| j.min(32) as u32 * 512);
    let mut lut = [0i8; 287];
    lut[255] = 8;
    lut[0] = -8;
    lut[1] = 16;
    lut.copy_within(..31, 256);
    let rules = [Rule {
        id: 0,
        table: vec![lut],
    }];
    // At prediction 0 the first three weights are 1/2, 2, 4 (or 1/2, 4, 2).
    // The remaining 29 have weight 1. The total in half units is 71.
    for (dir, second) in [(1, 5), (-1, 9)] {
        let mut lo = 0;
        for j in 0..32 {
            let units = match j {
                0 => 1,
                1 => second,
                _ => 13 + 2 * (j - 2),
            };
            let hi = (j + 1 + 16352 * units / 71) as u32;
            for low in [lo, hi - 1] {
                assert_eq!(px.interval(&cdf, &rules, (0, 0, dir), low), (j, lo, hi));
            }
            lo = hi;
        }
        assert_eq!(lo, 16384);
    }
}
