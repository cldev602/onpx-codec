// SPDX-License-Identifier: BSD-3-Clause
use crate::{Profile, Raster};
use std::io::Cursor;

fn example(text: &[u8]) -> (Raster, Vec<u8>) {
    let mut png = vec![];
    let mut encoder = png::Encoder::new(&mut png, 2, 1);
    encoder.set_color(png::ColorType::Rgba);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_image_data(&[11, 22, 33, 0, 1, 2, 3, 255])
        .unwrap();
    if !text.is_empty() {
        writer.write_chunk(png::chunk::tEXt, text).unwrap();
    }
    writer.finish().unwrap();
    let img = Raster::read_png(Cursor::new(png)).unwrap();
    let stream = img.encode(Profile::Cpu).unwrap();
    (img, stream)
}

#[test]
fn optional_wrapper_keeps_existing_pixel_file() {
    let (plain, old) = example(&[]);
    // The two-pixel alpha plane uses the existing predictive v3 stream.
    assert_eq!(old[4], 3);
    let pixels = Raster::split(2, 1, true, false, vec![11, 22, 33, 0, 1, 2, 3, 255]).unwrap();
    assert_eq!(old, pixels.encode(Profile::Cpu).unwrap());
    assert_eq!(Raster::read(&old).unwrap(), plain);
    for (value, flag) in [
        (b"key\0test".to_vec(), 0),
        ([&b"key\0"[..], &[b'a'; 8192]].concat(), 1),
    ] {
        let (img, file) = example(&value);
        assert!(img.same_samples(&plain));
        assert_ne!(img, plain);
        assert_eq!(&file[..7], &[79, 78, 80, 88, 4, 3, flag]);
        assert_eq!(&file[19..19 + old.len()], old);
        let restored = Raster::read(&file).unwrap();
        assert_eq!(restored, img);
        let mut png = vec![];
        restored.write_png(&mut png).unwrap();
        assert_eq!(Raster::read_png(Cursor::new(png)).unwrap(), img);
    }
}

fn repair(file: &mut [u8]) {
    let end = file.len() - 4;
    let crc = crc32fast::hash(&file[..end]);
    file[end..].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn invalid_metadata_never_becomes_png_structure() {
    let (_, file) = example(b"key\0test");
    for n in 0..file.len() {
        assert!(Raster::read(&file[..n]).is_err());
    }
    let start = 19 + u32::from_le_bytes(file[7..11].try_into().unwrap()) as usize;
    for offset in [5, 6, 7, 11, 15, 23, start, start + 8] {
        let mut b = file.clone();
        b[offset] ^= 0x40;
        repair(&mut b);
        assert!(Raster::read(&b).is_err());
    }
    // Even a valid checksum cannot authorize injection of an IDAT record.
    let mut b = file.clone();
    b[start + 4..start + 8].copy_from_slice(b"IDAT");
    let end = b.len() - 8;
    let crc = crc32fast::hash(&b[start + 4..end]);
    b[end..end + 4].copy_from_slice(&crc.to_be_bytes());
    repair(&mut b);
    assert!(Raster::read(&b).is_err());

    let (_, mut compressed) = example(&[&b"key\0"[..], &[b'a'; 8192]].concat());
    compressed.insert(compressed.len() - 4, 0);
    repair(&mut compressed);
    assert!(Raster::read(&compressed).is_err());
}
