// SPDX-License-Identifier: BSD-3-Clause
use crate::{Profile, Raster};
#[test]
fn sample_order() {
    for (alpha, wide) in [(true, false), (false, true), (true, true), (false, false)] {
        for (w, h) in [(1, 1), (2, 7), (129, 71)] {
            let stride = (3 + usize::from(alpha)) << usize::from(wide);
            let bytes: Vec<u8> = (0..stride * w * h)
                .map(|i| (i * 79 + i / 31) as u8)
                .collect();
            let v = Raster::split(w, h, alpha, wide, bytes.clone())
                .unwrap()
                .encode(Profile::Cpu)
                .unwrap();
            let r = Raster::read(&v).unwrap();
            assert_eq!(
                (r.dimensions(), r.has_alpha(), r.is_16bit()),
                ((w, h), alpha, wide)
            );
            assert_eq!(bytes, r.samples());
        }
    }
}

#[test]
fn mutations() {
    let mut seed = 1147u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    let mut accepted = 0;
    for i in 0..5 {
        let n = 17 * 13 * [3, 3, 4, 6, 8][i];
        let a: Vec<u8> = (0..n)
            .map(|j| match i {
                0 => j as u8,
                1 => (rand() % 2) as u8,
                _ => rand() as u8,
            })
            .collect();
        let src = Raster::split(17, 13, i == 2 || i == 4, i >= 3, a).unwrap();
        let v = src.encode(Profile::Cpu).unwrap();
        for cut in 0..v.len() {
            assert!(Raster::read(&v[..cut]).is_err())
        }
        for k in 0..4000 {
            let mut b = v.clone();
            let end = b.len() - 4;
            let pos = rand() % end;
            b[pos] ^= 1 << (rand() % 8);
            if k % 2 == 1 {
                let crc = crc32fast::hash(&b[..end]);
                b[end..].copy_from_slice(&crc.to_le_bytes());
            }
            if let Ok(r) = Raster::read(&b) {
                assert_eq!(k % 2, 1);
                assert_eq!(r, src);
                accepted += 1
            }
        }
    }
    println!("20000 mutations, {accepted} equivalent after CRC repair");
}
