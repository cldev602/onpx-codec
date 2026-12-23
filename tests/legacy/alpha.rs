// SPDX-License-Identifier: BSD-3-Clause
use crate::{Profile, Raster};
#[test]
fn predictive_edges_and_corruption() {
    for (w, h) in [(1, 1), (1, 1024), (1024, 1), (128, 128)] {
        let mut data = vec![];
        for i in 0..w * h {
            let v = (i % w + i / w) as u8;
            data.extend([v, 23, 115, v]);
        }
        let a = Raster::split(w, h, true, false, data).unwrap();
        let stream = a.encode(Profile::Cpu).unwrap();
        assert_eq!(Raster::read(&stream).unwrap(), a);
        if w == 128 {
            assert_eq!(stream[4], 3);
            let start = 15 + u32::from_le_bytes(stream[7..11].try_into().unwrap()) as usize;
            for cut in start..stream.len() - 4 {
                let mut b = stream[..cut].to_vec();
                b.extend(crc32fast::hash(&b).to_le_bytes());
                assert!(Raster::read(&b).is_err())
            }
            for j in start..stream.len() - 4 {
                let mut b = stream[..stream.len() - 4].to_vec();
                b[j] ^= 1;
                b.extend(crc32fast::hash(&b).to_le_bytes());
                assert!(Raster::read(&b).is_err())
            }
        }
    }
}
