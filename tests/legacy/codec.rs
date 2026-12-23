// SPDX-License-Identifier: BSD-3-Clause
use crate::{decode, encode, Image, Profile};
fn image(w: usize, h: usize) -> Image {
    let mut seed = 1003u32;
    let pixels = (0..w * h * 3)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    Image {
        width: w,
        height: h,
        pixels,
    }
}
#[test]
fn cpu_rgb_and_damage() {
    assert_eq!(Profile::default(), Profile::Standard);
    for (w, h) in [(1, 1), (7, 3), (1, 1024), (257, 129)] {
        let a = image(w, h);
        let b = encode(&a, Profile::Cpu).unwrap();
        assert_eq!(decode(&b).unwrap(), a);
        for n in [0, 3, 11, 18, b.len() - 1] {
            assert!(decode(&b[..n]).is_err())
        }
        for i in [0, 4, 5, 6, 10, 14, b.len() - 1] {
            let mut x = b.clone();
            x[i] ^= 1;
            assert!(decode(&x).is_err());
        }
        let mut x = b.clone();
        x.push(0);
        assert!(decode(&x).is_err());
    }
}
#[test]
fn sparse_colours_and_periodic_shift() {
    let mut a = image(128, 128);
    let tile = image(13, 11);
    for i in 0..128 * 128 {
        let y = i / 128;
        let x = (i % 128) as i32 - 3 * (y / 11) as i32;
        let j = 13 * (y % 11) + x.rem_euclid(13) as usize;
        for c in 0..3 {
            a.pixels[3 * i + c] = (tile.pixels[3 * j + c] as i32
                + x.div_euclid(13) * [9, 0, -3][c]
                + (y / 11) as i32 * [1, 4, 16][c]) as u8;
        }
    }
    let b = encode(&a, Profile::Cpu).unwrap();
    assert_eq!(b[14], 30);
    assert!(b.len() < 500);
    assert_eq!(decode(&b).unwrap(), a);
    for p in a.pixels.chunks_exact_mut(3) {
        p.fill(p[0] % 9)
    }
    // This grayscale pattern also satisfies exact spatial constraints.
    let b = encode(&a, Profile::Cpu).unwrap();
    assert_eq!(decode(&b).unwrap(), a);
    // Use independently scattered colours for the palette-specific assertion.
    let mut a = image(128, 128);
    let colours = image(9, 1);
    for p in a.pixels.chunks_exact_mut(3) {
        let j = 3 * (p[0] as usize % 9);
        p.copy_from_slice(&colours.pixels[j..j + 3]);
    }
    let b = encode(&a, Profile::Cpu).unwrap();
    assert_eq!(b[14], 31);
    assert_eq!(decode(&b).unwrap(), a);
}
#[test]
fn colour_congruence() {
    let mut a = image(71, 65);
    for p in a.pixels.chunks_exact_mut(3) {
        p[2] = (p[2] & 224) | ((p[0] as usize + 3 * p[1] as usize + 7) as u8 & 31)
    }
    let b = encode(&a, Profile::Cpu).unwrap();
    assert_eq!(b[14], 30);
    assert_eq!(decode(&b).unwrap(), a);
}
#[test]
fn invalid_input() {
    assert!(decode(b"ONPX").is_err());
    let mut a = image(4, 5);
    a.width = usize::MAX;
    assert!(encode(&a, Profile::Cpu).is_err());
}
#[test]
fn legacy_profile_ids_are_decode_only() {
    let a = image(16, 16);
    let mut b = encode(&a, Profile::Cpu).unwrap();
    assert_eq!(b[5], 3);
    let end = b.len() - 4;
    for id in [0, 2] {
        b[5] = id;
        let crc = crc32fast::hash(&b[..end]);
        b[end..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(decode(&b).unwrap(), a);
    }
}
