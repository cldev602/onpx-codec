// SPDX-License-Identifier: BSD-3-Clause
//! Lossless RGB and RGBA images with a pure Rust decoder.
//! Use [`Raster`] for 8- or 16-bit samples, alpha and preserved PNG metadata.
//! [`Image`] and [`decode`] handle the RGB8 base stream.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
mod alpha;
mod raster;
pub use raster::Raster;
mod digits;
mod encode;
mod field;
mod icon;
mod import;
pub use import::{is_image, size_report};
mod metadata;
mod neural;
mod predict;
mod spatial;
pub use encode::{encode, BatchEncoder, Profile, Route};

#[derive(Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}
pub(crate) fn valid(w: usize, h: usize) -> bool {
    (1..=8192).contains(&w) && (1..=8192).contains(&h) && w * h <= 16_777_216
}
fn frame(img: &Image, profile: Profile, body: &[u8]) -> Vec<u8> {
    let mut dst = b"ONPX".to_vec();
    dst.extend([1, profile as u8]);
    dst.extend((img.width as u16).to_le_bytes());
    dst.extend((img.height as u16).to_le_bytes());
    dst.extend(crc32fast::hash(&img.pixels).to_le_bytes());
    dst.extend(body);
    dst.extend(crc32fast::hash(&dst).to_le_bytes());
    dst
}
pub fn decode(b: &[u8]) -> Result<Image, String> {
    if b.len() < 12 || b.len() > 110_000_000 {
        return Err("invalid file size".into());
    }
    let (offset, end) = match &b[..3] {
        b"AG4" | b"AG6" | b"AG7" => (3, b.len()),
        b"ONP" if b.len() >= 19 && &b[..5] == b"ONPX\x01" && b[5] <= 3 => {
            let end = b.len() - 4;
            if crc32fast::hash(&b[..end]).to_le_bytes() != b[end..] {
                return Err("file checksum mismatch".into());
            }
            (6, end)
        }
        _ => return Err("unsupported image header".into()),
    };
    let d = &b[offset..end];
    let width = u16::from_le_bytes([d[0], d[1]]) as usize;
    let height = u16::from_le_bytes([d[2], d[3]]) as usize;
    if !valid(width, height) || d.len() > 6 * width * height + 450008 {
        return Err("invalid dimensions or length".into());
    }
    let body = &d[8..];
    let valid_length = match body[0] {
        20 => body.len() == 1 + width * height * 3,
        27 => offset == 6 && body.len() >= 6,
        30 => body.len() >= 18,
        31 => {
            body.len() >= 2 + 3 * (usize::from(*body.get(1).ok_or("missing palette size")?) + 1) + 4
        }
        0..=19 | 21..=26 | 32..=51 if body.len() >= 10 => {
            let raw = u32::from_le_bytes(body[2..6].try_into().unwrap()) as usize;
            let compressed = u32::from_le_bytes(body[6..10].try_into().unwrap()) as usize;
            (3456..=450000).contains(&raw)
                && (if compressed == 0 { raw } else { compressed }) <= body.len() - 10
        }
        _ => false,
    };
    if !valid_length {
        return Err("invalid payload length".into());
    }
    // A Standard file may contain a CPU candidate. The method byte, not
    // the requested encoder profile, determines how to reconstruct RGB.
    let pixels = std::panic::catch_unwind(|| match body[0] {
        20 => Ok(body[1..].to_vec()),
        27 => Ok(icon::decode(&body[1..], width, height)),
        30 => Ok(spatial::spatial(&body[1..], width, height)),
        31 => Ok(digits::colours(&body[1..], width, height)),
        0..=19 | 21..=26 | 32..=51 => neural::decode(body, width, height),
        _ => Err("unknown RGB method"),
    })
    .map_err(|_| "invalid compressed data")??;
    if pixels.len() != width * height * 3 || crc32fast::hash(&pixels).to_le_bytes() != d[4..8] {
        return Err("RGB checksum mismatch".into());
    }
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
#[path = "../tests/legacy/mod.rs"]
mod legacy;
