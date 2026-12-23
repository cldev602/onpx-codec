// SPDX-License-Identifier: BSD-3-Clause
//! Single-owner buffer for the offline viewer. Re-read the output pointer after decoding.
#![cfg(target_arch = "wasm32")]
use onpx::Raster;
use std::cell::RefCell;
thread_local! {static DATA:RefCell<Vec<u8>>=const { RefCell::new(Vec::new()) };}
#[no_mangle]
pub extern "C" fn input(n: usize) -> *mut u8 {
    if n < 19 || n > Raster::MAX_FILE_BYTES {
        return std::ptr::null_mut();
    }
    DATA.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.resize(n, 0);
        buf.as_mut_ptr()
    })
}
#[no_mangle]
pub extern "C" fn restore() -> usize {
    DATA.with(|cell| {
        let mut data = cell.borrow_mut();
        let Ok(image) = Raster::read(&data) else {
            return 0;
        };
        data.clear();
        if image.write_png(&mut *data).is_err() {
            return 0;
        }
        data.len()
    })
}
#[no_mangle]
pub extern "C" fn output() -> *const u8 {
    DATA.with(|cell| cell.borrow().as_ptr())
}
