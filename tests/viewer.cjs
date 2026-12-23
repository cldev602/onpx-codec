// SPDX-License-Identifier: BSD-3-Clause
// node tests/viewer.cjs EXTRACTED_FOLDER [additional.onpx ...]
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {pathToFileURL} = require("node:url");

async function main() {
    const root = path.resolve(process.argv[2]);
    const pagePath = path.join(root, "ONPX-Viewer.html");
    const gpu = fs.existsSync(path.join(root, "bin"));
    const cli = path.join(root, gpu ? "bin" : ".", "onpx.exe");
    const browser = await chromium.launch({channel: "chrome", headless: true});
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "onpx-viewer-"));
    try {
        const page = await browser.newPage({offline: true, viewport: {width: 390, height: 804}});
        const errors = [];
        page.on("pageerror", err => errors.push(err.message));
        page.setDefaultTimeout(20000);
        await page.goto(pathToFileURL(pagePath).href);
        assert.equal(await page.locator("html").getAttribute("lang"), "en");
        await page.click("#sample");
        const sample = path.join(tmp, "sample.onpx");
        const data = fs.readFileSync(pagePath, "utf8").match(/openBytes\(bytes\('([^']+)'\)/)[1];
        fs.writeFileSync(sample, Buffer.from(data, "base64"));
        const files = [sample, ...process.argv.slice(3).map(f => path.resolve(f))];
        for (const [i, file] of files.entries()) {
            if (i) {
                await page.setViewportSize({width: 920, height: 700});
                await page.setInputFiles("#file", file);
            }
            await page.waitForFunction(name => document.getElementById("meta").textContent.startsWith(name),
                path.basename(file));
            await page.click("#plus");
            await page.click("#fit");
            const download = page.waitForEvent("download");
            await page.click("#save");
            const png = path.join(tmp, i + "-web.png");
            const exported = await download;
            assert.equal(exported.suggestedFilename(), path.basename(file, ".onpx") + ".png");
            await exported.saveAs(png);
            execFileSync(cli, ["verify", file, png], {stdio: "pipe"});
            const native = path.join(tmp, i + ".png");
            execFileSync(path.join(root, "ONPX-Viewer.exe"), ["--check", file, native]);
            assert.ok(fs.readFileSync(png).equals(fs.readFileSync(native)));
            console.log("WPF and offline PNG match", await page.textContent("#meta"));
        }
        const broken = fs.readFileSync(sample);
        broken[broken.length - 1] ^= 1;
        await page.setInputFiles("#file", {name: "bad.onpx", mimeType: "application/octet-stream", buffer: broken});
        await page.waitForSelector("#error:not(:empty)");
        assert.equal(await page.isVisible("#save"), false);
        assert.deepEqual(errors, []);
        console.log("Corrupt input rejected");
    } finally {
        await browser.close();
        fs.rmSync(tmp, {recursive:true, force:true});
    }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
