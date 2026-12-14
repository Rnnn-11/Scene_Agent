"""Browser regression for the native Three.js signage library, with no API calls."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from preview_pair import HERE, ROOT, bundle


class PreviewTest(unittest.TestCase):
    def test_offline_native_signage(self):
        harness = ROOT / 'vendor/3dcodeverse-native/harness'
        runtime = Path(os.environ.get('C3D_RUNTIME_JS', harness / 'runtime_js'))
        modules = runtime.resolve() / 'node_modules'
        lib = Path(os.environ.get('CANAL_TEST_LIB', harness / 'codeverse3d/languages/scene_threejs/starter/src/lib'))
        if not (lib / 'signage.js').exists() or not (modules / 'puppeteer').exists() or not shutil.which('node'):
            self.skipTest('Requires native starter, Node and installed runtime_js')
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            shutil.copytree(lib, ws / 'src/lib')
            (ws / 'src/shaders').mkdir()
            (ws / 'src/shaders/ripple.frag').write_text('void main() {}')
            (ws / 'src/scene.js').write_text("""
import {makeText} from './lib/signage.js';
export async function createScene({THREE, loaders}) {
  const scene = new THREE.Scene();
  const normal = await makeText('Canal');
  const bold = await makeText('Cafe', {bold:true});
  const file = 'ripple.frag';
  const shader = new URL('./shaders/' + file, import.meta.url);
  const text = await new THREE.FileLoader(loaders.manager).loadAsync(shader.href);
  if (text !== 'void main() {}') throw Error('Wrong shader source');
  scene.add(normal, bold);
  return {scene, cameras: []};
}
""")
            data = dict(**bundle(ws, modules / 'three'), title='test', score=0,
                        bounds={'extents':[20, 10, 20]}, survey={'length':20,'x':0,'z':0})
            page = ws / 'native.html'
            page.write_text((HERE / 'viewer.html').read_text().replace(
                '__CANAL_DATA__', json.dumps(data).replace('<', r'\u003c')))
            subprocess.run(['node', '-e', """
const puppeteer = require(process.argv[1]);
(async () => {
  const browser = await puppeteer.launch({args:['--disable-dev-shm-usage','--enable-unsafe-swiftshader',
    '--use-angle=swiftshader', ...(process.getuid()===0?['--no-sandbox']:[])]});
  try {
    const p = await browser.newPage();
    const errors = [];
    p.on('console', m=>{if(m.type()==='error') errors.push(m.text().slice(0,200))});
    await p.setOfflineMode(true);
    await p.goto(process.argv[2]);
    await p.waitForFunction(()=>document.querySelector('#note').hidden ||
        document.querySelector('#note').textContent.includes('失败'));
    const failure = await p.$eval('#note', n=>n.hidden ? '' : n.textContent.slice(0,200));
    if (failure || errors.length) throw Error([failure,...errors].join(' '));
  } finally { await browser.close(); }
})().catch(e=>{ console.error(e.message); process.exitCode=1; });
""", str(modules / 'puppeteer'), page.as_uri()], check=True, timeout=90)


if __name__ == '__main__':
    unittest.main()
