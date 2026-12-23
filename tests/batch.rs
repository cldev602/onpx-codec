// SPDX-License-Identifier: BSD-3-Clause
use onpx::{BatchEncoder, Raster, Route};

#[test]
#[ignore = "requires the Windows CUDA helper next to the test executable"]
fn standard_trains_even_on_flat_images_and_preserves_all_sample_planes() {
    let mut session = BatchEncoder::default();
    let mut expected = Route::Start;
    for alpha in [false, true] {
        for wide in [false, true] {
            let mut pixels = Vec::new();
            for y in 0..128 {
                for x in 0..256 {
                    let c = if x / 64 == y / 32 { 0 } else { 255 };
                    for &sample in &[c, 96, 165, 0][..if alpha { 4 } else { 3 }] {
                        pixels.push(sample);
                        if wide {
                            pixels.push((x ^ y) as u8);
                        }
                    }
                }
            }
            let img = Raster::split(256, 128, alpha, wide, pixels).unwrap();
            let (bytes, route) = img.encode_batch(&mut session).unwrap();
            assert_eq!(route, expected);
            expected = Route::Reuse;
            assert_eq!(Raster::read(&bytes).unwrap(), img);
        }
    }
    session.close().unwrap();
}
