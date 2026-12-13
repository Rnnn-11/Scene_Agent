import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {launchCaptureBrowser} from '../../CoWorld/runtime/capture/browser.mjs';

const runtime = process.env.C3D_RUNTIME_JS;
const {launchBrowser} = await import(pathToFileURL(path.join(runtime, 'lib/host_env.mjs')));
const start = Date.now();
console.log('Checking Chrome and WebGL2, launch timeout (ms)', process.env.COWORLD_CHROME_TIMEOUT_MS);
const runner = await launchCaptureBrowser(launchBrowser, runtime);
try {
  const page = await runner.browser.newPage();
  const renderer = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) throw new Error('WebGL2 context creation failed');
    gl.clearColor(1, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const pixel = new Uint8Array(4);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    if (pixel.join() !== '255,0,0,255') throw new Error('WebGL2 readback failed');
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  });
  console.log('BROWSER CHECK OK', await runner.browser.version(), renderer, Date.now() - start, 'ms');
} finally {
  await runner.release();
}
