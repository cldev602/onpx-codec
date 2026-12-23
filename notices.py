# SPDX-License-Identifier: BSD-3-Clause
"""Validate the locked crate archives, additional headers and release notices."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tomllib
import importers

def collect():
    validate_project()
    meta=json.loads(subprocess.check_output(['cargo','metadata','--locked','--offline','--format-version','1']))
    lock=tomllib.loads(Path('Cargo.lock').read_text(encoding='utf8'))
    hashes={(p['name'],p['version']):p['checksum'] for p in lock['package'] if 'checksum' in p}
    files={}
    text=['# ONPX third-party notices','',
          'ONPX is an experimental research preview. Third-party rights remain with their respective holders.',
          'Development comparisons used separately installed imagecodecs and libjxl.',
          'Copyright (c) the JPEG XL Project Authors. See https://github.com/libjxl/libjxl/blob/v0.13.0/LICENSE',
          'and https://github.com/libjxl/libjxl/blob/v0.13.0/PATENTS. The package bundles neither library.',
          'We use the MIT option for each linked Cargo dependency below. zlib-rs is locked but inactive in this build.',
          'Binary ZIPs also include the original license files, alternative terms and Rust toolchain notices in licenses/.',
          'No CUDA SDK, trained model, Microsoft runtime installer or third-party image collection is bundled.','']
    text.extend(["## Windows image importer", "", importers.ACK, "",
                 "The optional onpx-import.exe links the following native libraries.",
                 "Keep the full upstream terms and notices in licenses/input/ with the executable.", ""])
    for name, (owner, version, rev, _, terms) in importers.PINS.items():
        text.append(f"- [{name} {version}](https://github.com/{owner}/{name}/tree/{rev}) "
                    f"({', '.join(terms)})")
    text.extend(["", "## Rust dependencies", ""])
    for p in sorted(meta['packages'],key=lambda p:(p['name'],p['version'])):
        n,v=p['name'],p['version']
        if n=='onpx' and p['source'] is None:
            continue
        tag=n+'-'+v
        root=Path(p['manifest_path']).parent
        crate=root.parents[2]/'cache'/root.parent.name/(tag+'.crate')
        if hashlib.sha256(crate.read_bytes()).hexdigest()!=hashes.pop((n,v)):
            raise ValueError('crate checksum mismatch '+tag)
        choice='Zlib' if n=='zlib-rs' else 'MIT'
        if choice not in p['license'].split(' OR '):
            raise ValueError('review license for '+tag)
        text.extend([f'## [{tag}](https://crates.io/crates/{n}/{v})','',p['license'],''])
        with tarfile.open(crate) as tar:
            chosen=[]
            for item in tar:
                if not item.isfile():
                    continue
                name=item.name.split('/',1)[1]
                if not name.startswith('LICENSE') and not name.endswith('.rs'):
                    continue
                data=tar.extractfile(item).read()
                if data!=(root/name).read_bytes():
                    raise ValueError('local source differs '+item.name)
                if name.startswith('LICENSE'):
                    files['licenses/'+item.name]=data
                    if name.startswith('LICENSE-MIT') or (n=='simd-adler32' and name=='LICENSE.md') or (choice=='Zlib' and name=='LICENSE'):
                        chosen.append("\n".join(line.rstrip() for line in data.decode().strip().splitlines()))
                if n=='flate2' and name=='src/bufreader.rs':
                    header=data.decode().split('\n\n')[0]
                    text.extend(['Additional file notice from src/bufreader.rs','','~~~',header,'~~~',''])
            if len(chosen)!=1:
                raise ValueError('review license text for '+tag)
            text.extend(['~~~',chosen[0],'~~~',''])
    if hashes or not any('Copyright 2013 The Rust Project Developers' in line for line in text):
        raise ValueError('incomplete notices')
    return files, ('\n'.join(text).replace('\r\n','\n').rstrip()+'\n').encode()

def validate_project():
    if tomllib.loads(Path("Cargo.toml").read_text())["package"]["license"] != "BSD-3-Clause":
        raise ValueError("Review project license")
    license_text = Path("LICENSE").read_bytes().replace(b"\\r\\n", b"\\n")
    if hashlib.sha256(license_text).hexdigest() != "ab7ebd043667c373ce8d38bdc2bdd1c28e958d421b1fe9ee1fb11254e9f0ba5e":
        raise ValueError("Review BSD-3-Clause text and attribution")
    paths = list(Path(".").glob("*"))
    for directory in ("src", "cuda", "native", "examples", "tests", "viewer"):
        paths.extend(Path(directory).rglob("*"))
    for path in paths:
        if path.suffix.lower() in {".rs", ".cu", ".cpp", ".cuh", ".h", ".bat", ".cmd", ".py", ".cs", ".html", ".cjs"}:
            with path.open("rb") as f:
                if b"SPDX-License-Identifier: BSD-3-Clause" not in f.readline():
                    raise ValueError(f"Missing license header in {path}")


def check_inventory(names, crates):
    rust = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()) / "share/doc/rust"
    terms = {"licenses/rust/" + p.name for p in (rust / "licenses").glob("*.txt")}
    if not terms:
        raise ValueError("Missing Rust toolchain terms")
    expected = set(crates) | terms | {"licenses/rust/COPYRIGHT.html.txt", "LICENSE", "THIRD_PARTY_NOTICES.md", "README.txt"}
    expected.update({"ONPX-Viewer.exe", "ONPX-Viewer.html"})
    expected.update(importers.license_names())
    expected.add("bin/onpx-import.exe")
    expected.update({"GPU-TERMS.txt", "licenses/NVIDIA/EULA.txt", "licenses/NVIDIA/LICENSE",
                         "bin/cublas64_13.dll", "bin/cublasLt64_13.dll", "bin/onpx.exe",
                         "bin/onpx-fit.exe", "bin/onpx-demo.exe", "sample/demo.png",
                         "sample/reference.onpx", "START.bat"})
    diff = set(names) ^ expected
    if diff:
        raise ValueError(f"Unexpected or missing demo files: {sorted(diff)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing files")
    args = parser.parse_args()
    files, doc = collect()
    dest = Path("THIRD_PARTY_NOTICES.md")
    if args.check:
        if dest.read_bytes().replace(b"\\r\\n", b"\\n") != doc:
            raise ValueError("Stale third-party notices. Run python -B notices.py and review.")
    else:
        dest.write_bytes(doc)
    print(len(files), "license files validated")
