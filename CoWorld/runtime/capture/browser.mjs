import {createRequire} from 'node:module';
import path from 'node:path';

// The pinned host accepts an injected Puppeteer instance. Keep its profile,
// GPU selection, protocol timeout and cleanup, using the same wait for launch and local navigation.
export function browserOptions() {
  const raw = process.env.COWORLD_CHROME_TIMEOUT_MS;
  if (raw === undefined) return {};
  const timeout = Number(raw);
  if (!Number.isSafeInteger(timeout) || timeout < 1 || timeout > 180000) {
    throw new Error('COWORLD_CHROME_TIMEOUT_MS must be an integer in [1, 180000]');
  }
  return {timeout};
}

export function launchCaptureBrowser(launchBrowser, runtime) {
  const {timeout} = browserOptions();
  if (timeout === undefined) return launchBrowser();
  const require = createRequire(path.resolve(runtime, 'package.json'));
  const puppeteer = require('puppeteer');
  return launchBrowser({puppeteer: {
    connect: options => puppeteer.connect(options),
    launch: options => puppeteer.launch({...options, timeout}),
  }});
}
