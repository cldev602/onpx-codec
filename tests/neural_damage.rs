// SPDX-License-Identifier: BSD-3-Clause
//! Build a tiny deterministic v1 neural stream without CUDA or external assets.
use std::sync::atomic::{AtomicUsize, Ordering};
static PANICS: AtomicUsize = AtomicUsize::new(0);

fn frame(body: &[u8]) -> Vec<u8> {
    // One column and two independently coded stripes of black samples.
    let mut b = b"ONPX\x01\x01\x01\x00\x81\x00".to_vec();
    b.extend(crc32fast::hash(&[0; 129 * 3]).to_le_bytes());
    b.extend(body);
    b.extend(crc32fast::hash(&b).to_le_bytes());
    b
}

#[test]
fn malformed_neural_data_returns_errors_without_unwinding() {
    let mut model = vec![0; 3456];
    model.extend([1; 72]); // Each CDF assigns all probability to zero.
    model.extend([0; 3]);
    let mut body = vec![18, 1];
    body.extend((model.len() as u32).to_le_bytes());
    body.extend([0; 4]);
    body.extend(model);
    let stripes = body.len();
    for _ in 0..2 {
        body.extend(4u32.to_le_bytes());
        body.extend((1u32 << 23).to_le_bytes());
    }
    assert_eq!(onpx::decode(&frame(&body)).unwrap().pixels, [0; 129 * 3]);
    // One test per process so no unrelated test can touch this panic hook.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {
        PANICS.fetch_add(1, Ordering::Relaxed);
    }));
    let mut accepted = vec![];
    let mut check = |name: &str, data: &[u8]| {
        if onpx::decode(&frame(data)).is_ok() {
            accepted.push(name.to_owned());
        }
    };
    for n in 0..body.len() {
        check("truncated", &body[..n]);
    }
    for (name, pos, v) in [
        ("weight", 10 + 1025, 127),
        ("CDF", 10 + 3456, 255),
        ("rule count", stripes - 3, 43),
        ("rule id", stripes - 2, 1),
        ("length", stripes, 255),
        ("state", stripes + 7, 255),
        ("second stripe", stripes + 14, 0),
    ] {
        let mut bad = body.clone();
        bad[pos] = v;
        check(name, &bad);
    }
    let mut bad = body.clone();
    bad[3466..3469].fill(255);
    check("varint", &bad);
    for method in [18, 21, 22, 23, 24, 25, 26] {
        for len in [1u32, 2, 3, 4, 9, 32, 1024] {
            let mut bad = body.clone();
            bad[0] = method;
            bad[6..10].copy_from_slice(&len.to_le_bytes());
            check("broken compressed model", &bad);
        }
    }
    std::panic::set_hook(hook);
    assert!(accepted.is_empty(), "{accepted:?}");
    assert_eq!(PANICS.load(Ordering::Relaxed), 0);
}
