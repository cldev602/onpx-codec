// SPDX-License-Identifier: BSD-3-Clause
use crate::{digits, frame, icon, neural, spatial, valid, Image};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    process::{Child, Command, Stdio},
};

#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
#[repr(u8)]
pub enum Profile {
    // IDs 0, 2 and 3 remain reserved for previously encoded files.
    #[default]
    Standard = 1,
    #[cfg(test)] // Legacy fixture generation only.
    Cpu = 3,
}

fn palettes(img: &Image, best: &mut Vec<u8>) {
    let mut map = BTreeMap::<[u8; 3], usize>::new();
    let mut runs = 0;
    for (y, row) in img.pixels.chunks_exact(3 * img.width).enumerate() {
        let mut rest = row;
        while let Some((p, tail)) = rest.split_first_chunk::<3>() {
            let count = 1 + tail.chunks_exact(3).take_while(|q| *q == p).count();
            runs += 1;
            *map.entry(*p).or_default() += count;
            // Bound histogram cost on photographs. Allow a larger histogram
            // for flat graphics with many single-use edge colours.
            let seen = (y + 1) * img.width - rest.len() / 3 + count;
            if map.len() > 4 * icon::LIMIT || (map.len() > icon::LIMIT && 2 * runs > seen) {
                return;
            }
            rest = &rest[3 * count..];
        }
    }
    if map.len() <= 256 {
        improve(best, palette(img, &map));
    }
    if map.len() > 1 && runs * 2 <= img.width * img.height {
        if map.len() <= icon::LIMIT {
            improve(best, icon::encode(img, &map, false));
        }
        let singletons = map.values().filter(|&&n| n == 1).count();
        if map.len() > 256 && singletons > 0 && map.len() - singletons <= icon::LIMIT {
            improve(best, icon::encode(img, &map, true));
        }
    }
}
fn palette(img: &Image, counts: &BTreeMap<[u8; 3], usize>) -> Vec<u8> {
    let mut map = BTreeMap::new();
    let mut colours: Vec<_> = counts.iter().map(|(&col, &n)| (col, n)).collect();
    colours.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let mut out = vec![31, (colours.len() - 1) as u8];
    for (idx, (col, _)) in colours.iter().enumerate() {
        out.extend(col);
        map.insert(*col, idx);
    }
    let mut indices: Vec<u8> = img.pixels.chunks_exact(3).map(|p| map[p] as u8).collect();
    out.extend(digits::palette(&mut indices, img.width, colours.len()));
    out
}
fn improve(best: &mut Vec<u8>, candidate: Vec<u8>) {
    if best.is_empty() || candidate.len() < best.len() {
        *best = candidate
    }
}
fn start(mode: &str) -> Result<Child, String> {
    let path = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("onpx-fit.exe");
    Command::new(path)
        .arg(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "Cannot start onpx-fit.exe next to onpx ({e}). Standard encoding requires the CUDA helper."
            )
        })
}
fn helper(img: &Image) -> Result<Vec<u8>, String> {
    let mut child = start("base")?;
    let sent = (|| -> std::io::Result<()> {
        let mut input = child.stdin.take().unwrap();
        input.write_all(&(img.width as u32).to_le_bytes())?;
        input.write_all(&(img.height as u32).to_le_bytes())?;
        input.write_all(&img.pixels)?;
        Ok(())
    })();
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() || sent.is_err() {
        return Err(format!("CUDA helper failed ({})", output.status));
    }
    let (prefix, b) = output
        .stdout
        .split_at_checked(4)
        .ok_or("missing CUDA output")?;
    let n = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
    if b.len() != n || n < 10 {
        return Err("invalid CUDA stream length".into());
    }
    Ok(b.to_vec())
}
// Methods 21-26 recode the same model bytes. Keep the rANS tail intact
// and charge the replacement header before accepting a smaller model.
fn neural_candidate(original: Vec<u8>) -> Result<Vec<u8>, String> {
    let (transform, prior, raw, tail) = neural::metadata(&original)?;
    if prior != 1 {
        return Err("unexpected predictor".into());
    }
    let mut best = None;
    let mut size = original.len();
    for mode in 0..=5 {
        let (model, _) = digits::pack(&raw, mode);
        if 10 + model.len() + tail.len() >= size {
            continue;
        }
        let mut stream = vec![21 + mode, transform as u8];
        stream.extend((raw.len() as u32).to_le_bytes());
        stream.extend((model.len() as u32).to_le_bytes());
        stream.extend(model);
        stream.extend(tail);
        size = stream.len();
        best = Some(stream);
    }
    Ok(best.unwrap_or(original))
}
fn cpu_candidates(img: &Image) -> Vec<u8> {
    let mut best = Vec::new();
    palettes(img, &mut best);
    for v in spatial::candidates(img) {
        improve(&mut best, v)
    }
    best
}
pub fn encode(img: &Image, profile: Profile) -> Result<Vec<u8>, String> {
    if !valid(img.width, img.height) || img.pixels.len() != img.width * img.height * 3 {
        return Err("expected RGB8".into());
    }
    let (body, cpu) = match profile {
        #[cfg(test)]
        Profile::Cpu => (Vec::new(), cpu_candidates(img)),
        Profile::Standard => parallel_candidates(img, || helper(img))?,
    };
    Ok(finish(img, profile, body, cpu))
}
fn parallel_candidates(
    img: &Image,
    fit: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    std::thread::scope(|scope| {
        // Share read-only RGB samples. Keep draining the helper pipe even
        // when CPU search takes longer than CUDA on a large graphic.
        let worker = std::thread::Builder::new().spawn_scoped(scope, || cpu_candidates(img));
        let neural = neural_candidate(fit()?)?;
        let cpu = match worker {
            Ok(handle) => handle.join().map_err(|_| "CPU search failed")?,
            Err(_) => cpu_candidates(img),
        };
        Ok::<_, String>((neural, cpu))
    })
}
// Every RGB candidate shares the v1 frame. Compare the full payloads,
// including the method byte, model or dictionary. A tie keeps the incumbent.
fn finish(img: &Image, profile: Profile, mut body: Vec<u8>, cpu: Vec<u8>) -> Vec<u8> {
    if body.is_empty() || body.len() > img.pixels.len() + 1 {
        body = vec![20];
        body.extend(&img.pixels)
    }
    if !cpu.is_empty() {
        improve(&mut body, cpu)
    }
    frame(img, profile, &body)
}

/// A lazy CUDA session for independent Standard files. No cross-file model.
#[derive(Default)]
pub struct BatchEncoder {
    child: Option<Child>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Start,
    Reuse,
}
impl BatchEncoder {
    fn fit(&mut self, img: &Image) -> Result<Vec<u8>, String> {
        if self.child.is_none() {
            self.child = Some(start("batch")?);
        }
        let child = self.child.as_mut().unwrap();
        let response = (|| -> std::io::Result<Vec<u8>> {
            let input = child.stdin.as_mut().unwrap();
            input.write_all(&(img.width as u32).to_le_bytes())?;
            input.write_all(&(img.height as u32).to_le_bytes())?;
            input.write_all(&img.pixels)?;
            input.flush()?;
            let output = child.stdout.as_mut().unwrap();
            let mut header = [0; 4];
            output.read_exact(&mut header)?;
            let n = u32::from_le_bytes(header) as usize;
            if !(10..=2 * img.pixels.len() + 450000).contains(&n) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid batch response size",
                ));
            }
            let mut bytes = vec![0; n];
            output.read_exact(&mut bytes)?;
            Ok(bytes)
        })();
        response.map_err(|error| {
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            format!("CUDA batch request failed ({error}). Use the matching onpx-fit.exe.")
        })
    }
    pub(crate) fn rgb(&mut self, img: &Image) -> Result<(Vec<u8>, Route), String> {
        let route = if self.child.is_some() {
            Route::Reuse
        } else {
            Route::Start
        };
        let (body, cpu) = parallel_candidates(img, || self.fit(img))?;
        Ok((finish(img, Profile::Standard, body, cpu), route))
    }
    /// Send end-of-input and wait for device resources to be released.
    pub fn close(&mut self) -> Result<(), String> {
        if let Some(mut child) = self.child.take() {
            drop(child.stdin.take());
            let status = child.wait().map_err(|e| e.to_string())?;
            if !status.success() {
                return Err(format!("CUDA session ended with {status}"));
            }
        }
        Ok(())
    }
}
impl Drop for BatchEncoder {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
