// SPDX-License-Identifier: BSD-3-Clause
//! Run only with a small trusted ONPX v1 neural seed.
use std::sync::atomic::{AtomicUsize, Ordering};
static CAUGHT: AtomicUsize = AtomicUsize::new(0);
fn main() {
    let mut b = std::fs::read(std::env::args_os().nth(1).expect("seed")).unwrap();
    let src = onpx::decode(&b).unwrap();
    assert!(
        b.starts_with(b"ONPX\x01")
            && matches!(b[14], 0..=19 | 21..=26 | 32..=51)
            && src.width * src.height <= 65536
    );
    let end = b.len() - 4;
    let mut equivalent = 0;
    let mut different = 0;
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {
        CAUGHT.fetch_add(1, Ordering::Relaxed);
    }));
    for i in 0..1024 {
        let pos = 14 + (i * 7919) % (end - 14);
        b[pos] ^= 1 << (i % 8);
        let crc = crc32fast::hash(&b[..end]);
        b[end..].copy_from_slice(&crc.to_le_bytes());
        if let Ok(img) = onpx::decode(&b) {
            if img == src {
                equivalent += 1
            } else {
                different += 1
            }
        }
        b[pos] ^= 1 << (i % 8);
    }
    std::panic::set_hook(hook);
    println!("1024 neural mutations, {equivalent} equivalent, {different} changed, {} internal panic events",CAUGHT.load(Ordering::Relaxed));
    assert_eq!(different, 0);
    assert_eq!(CAUGHT.load(Ordering::Relaxed), 0);
}
