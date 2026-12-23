// SPDX-License-Identifier: BSD-3-Clause
//! Eight neurons per vector, four adjacent features per dot-product step.
use std::arch::x86_64::*;

#[repr(align(32))]
pub(super) struct Packed {
    weights: [[[i8; 32]; 4]; 8],
    bias: [[i32; 8]; 4],
    output: [[[i16; 16]; 2]; 2],
}

impl Packed {
    pub(super) fn new(input: &[[i8; 32]; 32], output: &[i32; 64]) -> Option<Self> {
        if !is_x86_feature_detected!("avx2") {
            return None;
        }
        let mut packed = Self {
            weights: [[[0; 32]; 4]; 8],
            bias: [[0; 8]; 4],
            output: [[[0; 16]; 2]; 2],
        };
        for (j, row) in input.iter().enumerate() {
            for (i, &w) in row.iter().enumerate() {
                packed.weights[i / 4][j / 8][4 * (j % 8) + i % 4] = w;
                packed.bias[j / 8][j % 8] -= 63 * i32::from(w);
            }
        }
        // VPACKSSDW packs within each 128-bit lane. Store the validated
        // output weights in the same order as the resulting activations.
        for (j, &w) in output.iter().enumerate() {
            let pos = (j & 3) | ((j & 4) << 1) | ((j & 8) >> 1);
            packed.output[(j / 16) % 2][j / 32][pos] = w as i16;
        }
        Some(packed)
    }

    #[inline]
    pub(super) fn evaluate(&self, f: [i32; 32]) -> (i32, i32) {
        // SAFETY: the private constructor checks CPU and OS support before
        // producing a Packed. Neither a file nor the caller can set this flag.
        unsafe { self.dot(f) }
    }

    #[target_feature(enable = "avx2")]
    fn dot(&self, f: [i32; 32]) -> (i32, i32) {
        // Pixel::features clamps inputs to [-63,63]. Multiply unsigned
        // (x+63) by signed w and cancel the shift with the precomputed bias.
        // Even for w=-128, 2*126*128 < 32768, so maddubs never saturates.
        let bytes = f.map(|x| (x + 63) as u8);
        let ones = _mm256_set1_epi16(1);
        // SAFETY: each load reads exactly one 32-byte array, unaligned is OK.
        let mut sums = self
            .bias
            .each_ref()
            .map(|b| unsafe { _mm256_loadu_si256(b.as_ptr().cast()) });
        for (features, block) in bytes.as_chunks::<4>().0.iter().zip(&self.weights) {
            let x = _mm256_set1_epi32(i32::from_le_bytes(*features));
            for (sum, weights) in sums.iter_mut().zip(block) {
                // SAFETY: weights has 32 initialized bytes.
                let w = unsafe { _mm256_loadu_si256(weights.as_ptr().cast()) };
                let pairs = _mm256_maddubs_epi16(x, w);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
            }
        }
        let mut a = _mm256_setzero_si256();
        let mut b = a;
        // Clamp 16 hidden units to [0,32767] and accumulate both outputs.
        // 32 * 32767 * 1024 fits in i32, including the extreme legal weights.
        for (pair, weights) in sums.as_chunks::<2>().0.iter().zip(&self.output) {
            // SAFETY: each load spans one [i16; 16]. The assembly uses only
            // declared AVX2 registers, with no memory, stack or flag changes.
            unsafe {
                let [wa, wb] = weights
                    .each_ref()
                    .map(|w| _mm256_loadu_si256(w.as_ptr().cast()));
                std::arch::asm!(
                    "vpackssdw {h}, {lo}, {hi}",
                    "vpmaxsw {h}, {h}, {zero}",
                    "vpmaddwd {t}, {h}, {wa}",
                    "vpmaddwd {h}, {h}, {wb}",
                    "vpaddd {a}, {a}, {t}",
                    "vpaddd {b}, {b}, {h}",
                    lo = in(ymm_reg) pair[0], hi = in(ymm_reg) pair[1],
                    zero = in(ymm_reg) _mm256_setzero_si256(),
                    wa = in(ymm_reg) wa, wb = in(ymm_reg) wb,
                    a = inout(ymm_reg) a, b = inout(ymm_reg) b,
                    h = out(ymm_reg) _, t = out(ymm_reg) _,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
        }
        let sum = |v| {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let x = _mm_add_epi32(lo, hi);
            let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0x4e>(x));
            _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32::<0xb1>(x)))
        };
        (sum(a), sum(b))
    }
}

#[test]
fn avx2_matches_portable_before_rounding() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x4252_7741_u32;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for k in 0..66 {
        let (input, output) = match k {
            0 => ([[i8::MIN; 32]; 32], [-1024; 64]),
            1 => ([[i8::MAX; 32]; 32], [1024; 64]),
            _ => (
                std::array::from_fn(|_| std::array::from_fn(|_| rand() as i8)),
                std::array::from_fn(|_| (rand() % 2049) as i32 - 1024),
            ),
        };
        let net = super::Net::new(input, output);
        let packed = net.packed.as_ref().unwrap();
        for i in 0..64 {
            let f = match i {
                0 => [-63; 32],
                1 => [63; 32],
                2 => [0; 32],
                _ => std::array::from_fn(|_| (rand() % 127) as i32 - 63),
            };
            assert_eq!(packed.evaluate(f), net.portable(f));
        }
    }
}
