"""Exercise the pinned launcher interface without starting a browser or a model."""

import subprocess


def test_capture_launch_options(tmp_path):
    package = tmp_path / "node_modules/puppeteer"
    package.mkdir(parents=True)
    (package / "index.js").write_text(
        "exports.launch = options => options; exports.connect = options => options;"
    )
    subprocess.run(
        [
            "node", "--input-type=module", "-e",
            """
            import assert from 'node:assert/strict';
            import {browserOptions, launchCaptureBrowser} from './runtime/capture/browser.mjs';
            const rt = process.argv[1];
            delete process.env.COWORLD_CHROME_TIMEOUT_MS;
            assert.deepEqual(browserOptions(), {});
            assert.equal(launchCaptureBrowser((...args) => args.length, rt), 0);

            const opts = {protocolTimeout: 900000, args: ['--example'], userDataDir: 'profile'};
            process.env.COWORLD_CHROME_TIMEOUT_MS = '120000';
            assert.deepEqual(browserOptions(), {timeout:120000});
            const browser = launchCaptureBrowser(({puppeteer}) => puppeteer, rt);
            assert.deepEqual(browser.launch(opts), {...opts, timeout: 120000});
            assert.equal(browser.connect(opts), opts);
            assert.equal(opts.timeout, undefined);
            for (const bad of ['0', '-1', 'abc', '180001']) {
              process.env.COWORLD_CHROME_TIMEOUT_MS = bad;
              assert.throws(() => launchCaptureBrowser(() => {}, rt), /COWORLD_CHROME_TIMEOUT_MS/);
            }
            """,
            str(tmp_path),
        ],
        check=True,
    )
