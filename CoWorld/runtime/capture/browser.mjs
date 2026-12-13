import {createRequire} from 'node:module';
import path from 'node:path';

// The pinned host accepts an injected Puppeteer instance. Keep its profile,
// GPU selection, protocol timeout and cleanup, changing only the launch wait.
export function launchCaptureBrowser(launchBrowser, runtime) {
  const raw = process.env.COWORLD_CHROME_TIMEOUT_MS;
  if (raw === undefined) return launchBrowser();
  const timeout = Number(raw);
  if (!Number.isSafeInteger(timeout) || timeout < 1 || timeout > 180000) {
    throw new Error('COWORLD_CHROME_TIMEOUT_MS must be an integer in [1, 180000]');
  }
  const require = createRequire(path.resolve(runtime, 'package.json'));
  const puppeteer = require('puppeteer');
  return launchBrowser({puppeteer: {
    connect: options => puppeteer.connect(options),
    launch: options => puppeteer.launch({...options, timeout}),
  }});
}
