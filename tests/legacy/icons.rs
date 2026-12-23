// SPDX-License-Identifier: BSD-3-Clause
use crate::{decode, encode, Image, Profile, Raster};

// A flat background with many distinct edge colours. RGB remains significant
// even when covered by fully transparent alpha.
fn graphic(n: usize) -> Image {
    let mut pixels = Vec::with_capacity(256 * 128 * 3);
    for i in 0..256 * 128 {
        let j = if i % 6 == 1 && i / 6 < n {
            i / 6 + 1
        } else {
            0
        };
        pixels.extend([(j >> 8) as u8, j as u8, ((j * 37) ^ (j >> 4)) as u8]);
    }
    Image {
        width: 256,
        height: 128,
        pixels,
    }
}

#[test]
fn graphics_and_partial_palette() {
    for n in [255, 256, 4095, 4096, 5100] {
        let img = graphic(n);
        let stream = encode(&img, Profile::Cpu).unwrap();
        assert_eq!(decode(&stream).unwrap(), img);
        if n >= 4096 {
            assert_eq!(&stream[14..16], &[27, 1]);
        }
        assert_eq!(stream, encode(&img, Profile::Cpu).unwrap());
    }
}

#[test]
fn transparent_samples_and_low_bytes() {
    for wide in [false, true] {
        let img = graphic(333);
        let mut data = vec![];
        for (i, p) in img.pixels.chunks_exact(3).enumerate() {
            for &v in p {
                data.push(v);
                if wide {
                    data.push(i as u8);
                }
            }
            data.push(if i % 3 == 1 { 0 } else { 255 });
            if wide {
                data.push(0);
            }
        }
        let input = Raster::split(256, 128, true, wide, data).unwrap();
        let packed = input.encode(Profile::Cpu).unwrap();
        assert_eq!(packed[29], 27);
        assert_eq!(Raster::read(&packed).unwrap(), input);
    }
}

fn checksum(mut data: Vec<u8>) -> Vec<u8> {
    data.extend(crc32fast::hash(&data).to_le_bytes());
    data
}

#[test]
fn malformed_icon_payloads_with_valid_outer_checksum() {
    let packed = encode(&graphic(333), Profile::Cpu).unwrap();
    assert_eq!(packed[14], 27);
    let body = &packed[..packed.len() - 4];
    let mut reserved = body.to_vec();
    reserved[15] = 2;
    assert!(decode(&checksum(reserved)).is_err());
    let mut trailing = body.to_vec();
    trailing.push(0);
    assert!(decode(&checksum(trailing)).is_err());
    for n in [15, 16, 17, 19, 20, body.len() / 2, body.len() - 1] {
        assert!(decode(&checksum(body[..n].to_vec())).is_err());
    }
}

#[test]
fn dictionary_references_across_power_of_two_boundaries() {
    let mut pixels = vec![];
    for i in 0..8192 {
        let j = if i < 4096 { i } else { (i * 1031 + 73) % 4096 };
        let p = [(j >> 8) as u8, j as u8, ((j * 71) ^ (j >> 5)) as u8];
        for _ in 0..4 {
            pixels.extend(p);
        }
    }
    let img = Image {
        width: 256,
        height: 128,
        pixels,
    };
    let packed = encode(&img, Profile::Cpu).unwrap();
    assert_eq!(&packed[14..16], &[27, 0]);
    assert_eq!(decode(&packed).unwrap(), img);
}
