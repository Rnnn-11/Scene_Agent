"""Export both judged canal submissions as offline HTML. No API, build or install."""
import argparse
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import posixpath
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "CoWorld"
sys.path.insert(0, str(ROOT / "src"))
from coworld.workspace import describe, filehash, read

# Canonical module names let the in-page import map resolve cyclic imports as well.
IMPORT = re.compile(r"""(\b(?:from|import)\s*(?:\(\s*)?)(['"])(three(?:/[^'"]+)?|\.{1,2}/[^'"\n]+\.m?js)\2""")


def bundle(ws, three):
    sources, assets = {}, {}
    for root, prefix in [(ws / 'src', 'src'), (ws / 'public/assets', 'assets')]:
        for item in root.rglob('*'):
            if item.is_file() and item.suffix not in ('.js', '.mjs'):
                mime = mimetypes.guess_type(item)[0] or "application/octet-stream"
                assets[prefix + '/' + item.relative_to(root).as_posix()] = (
                    'data:' + mime + ';base64,' + base64.b64encode(item.read_bytes()).decode())

    def visit(name):
        if name in sources:
            return name
        if name == 'three':
            name = 'three/build/three.module.js'
        name = name.replace('three/addons/', 'three/examples/jsm/')
        if name in sources:
            return name
        if name.startswith('three/'):
            file = three / name[6:]
            if not file.resolve().is_relative_to(three.resolve()):
                raise ValueError(name)
        elif name.startswith('src/'):
            file = ws / name
        else:
            raise ValueError(f"Unsupported module {name}")
        sources[name] = None

        def resolve(target):
            return posixpath.normpath(posixpath.join(posixpath.dirname(name), target)) if target.startswith('.') else target

        def dependency(match):
            key = visit(resolve(match[3]))
            return match[1] + json.dumps('canal/' + key)

        source = file.read_text(encoding='utf-8')
        if name.startswith("src/"):
            for key, uri in assets.items():
                if key.startswith('assets/'):
                    source = source.replace('"/' + key + '"', json.dumps(uri)).replace("'/" + key + "'", json.dumps(uri))
        sources[name] = IMPORT.sub(dependency, source)
        return name

    for name in ['three', 'three/addons/controls/OrbitControls.js', 'three/addons/loaders/GLTFLoader.js', 'src/scene.js']:
        visit(name)
    license_text = (three / 'LICENSE').read_text()
    if 'src/lib/signage.js' in sources:
        fonts = three / 'examples/fonts'
        for face in ('regular', 'bold'):
            file = fonts / f'helvetiker_{face}.typeface.json'
            assets['node_modules/three/examples/fonts/' + file.name] = (
                'data:application/json;base64,' + base64.b64encode(file.read_bytes()).decode())
        license_text += '\n' + (fonts / 'LICENSE').read_text()
    return dict(modules=sources, assets=assets, license=license_text)


def export_pair(run, three, out):
    report = read(run / 'diagnostic.json')
    if filehash(run / 'inputs.json') != report['inputs_sha256']:
        raise ValueError("Diagnostic inputs changed")
    template = (HERE / 'viewer.html').read_text()
    for side, label in [('coworld', 'CoWorld'), ('native', '3DCodeVerse')]:
        folder = run / side
        ws = folder / 'workspace'
        score = report[side]
        if filehash(ws / 'judge/r00/score.json') != score['sha256']:
            raise ValueError(f"{label} score changed")
        ev = folder / 'timing/evidence.json'
        if (filehash(ev) != score['evidence_sha256'] or
                filehash(folder / 'timing/probe.json') != read(ev)['sources']['probe.json'] or
                describe(ws) != read(folder / 'timing/probe.json')['source']):
            raise ValueError(f"{label} source differs from judged capture")
        plan = read(ws / 'plan.json')
        data = dict(**bundle(ws, three), title=label, score=score['score'], bounds=plan['bounds'],
                    survey=read(folder / 'timing/probe.json')['survey'])
        encoded = json.dumps(data, ensure_ascii=False).replace('<', r'\u003c')
        target = out / (side + '.html')
        target.write_text(template.replace('__CANAL_DATA__', encoded), encoding='utf-8')
        print(label, score['score'], target)
    (out / 'index.html').write_bytes((HERE / 'compare.html').read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', type=int, metavar='PORT')
    args = parser.parse_args()
    os.umask(0o077)
    run = ROOT / 'runs/canal-native180-clean-01-judge-resume'
    runtime = Path(os.environ.get('C3D_RUNTIME_JS', ROOT / 'vendor/3dcodeverse/harness/runtime_js'))
    three = runtime / 'node_modules/three'
    if not (three / 'build/three.module.js').is_file():
        three = ROOT / 'vendor/3dcodeverse/harness/runtime_js/node_modules/three'
    out = Path(tempfile.mkdtemp(prefix='canal-html-', dir=run.parent))
    export_pair(run, three, out)
    print("Compare", out / 'index.html', flush=True)
    if args.serve:
        with ThreadingHTTPServer(('127.0.0.1', args.serve), partial(SimpleHTTPRequestHandler, directory=str(out))) as server:
            print(f"Ready http://127.0.0.1:{server.server_port}/index.html", flush=True)
            server.serve_forever()


if __name__ == '__main__':
    main()
