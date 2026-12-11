"""Native scene operations, separate from model invocation."""
from .capture import Capture
from .harness import Harness
from .workspace import copy_source, read, write


class ThreeSceneAdapter:
    backend = 'threejs'

    def __init__(self, cfg):
        self.cfg = cfg
        self.harness = Harness(cfg['verse'])

    def validate(self, workspace, dest):
        results = {}
        for tool in ('build', 'check', 'scene-probe', 'check-placement', 'scene-views'):
            results[tool] = self.harness.run(
                tool, workspace, args=['--cameras', 'authored'] if tool == 'scene-views' else [],
                log=dest / (tool + '.json'), require=False)
            if tool == 'build' and results[tool]['status'] != 'pass':
                break
        write(dest / 'gates.json', results)
        return results

    def capture(self, workspace, dest, revision, *, survey=False):
        profile = None
        if survey:
            profile = {**self.cfg['solar_profile'], 'mode': 'survey',
                       'frames': len(read(workspace / 'plan.json')['cameras'])}
        return Capture(self.cfg).export(workspace, dest, revision, profile=profile)

    def reopen(self, source, dest):
        # Rebuild an isolated delivery copy using the same native runtime.
        copy_source(source, dest / 'workspace')
        result = self.harness.run('build', dest / 'workspace',
                                  log=dest / 'reopen.json', require=False)
        return result


class BlenderSceneAdapter:
    """Measured native blockout transport; full scene modeling remains unverified."""
    backend = 'blender'

    def blockout(self, plan, dest):
        import subprocess
        from pathlib import Path
        from .scene_records import artifact
        from .workspace import Failure, read

        dest.mkdir(parents=True, exist_ok=True)
        write(dest / 'scene-plan.json', plan.model_dump())
        scene = dest / 'scene.blend'
        worker = Path('runtime/blender/blockout.py').resolve()
        for mode in ('create', 'reopen'):
            report = dest / (mode + '.json')
            with (dest / (mode + '.log')).open('w') as log:
                p = subprocess.run(['blender', '-b', '-t', '1', '--python', str(worker), '--', mode,
                    str((dest / 'scene-plan.json').resolve()), str(scene.resolve()), str(report.resolve())],
                    stdout=log, stderr=subprocess.STDOUT, timeout=120)
            if p.returncode or not report.exists() or read(report)['status'] != 'pass':
                raise Failure('blender_probe_failed', str(report))
        result = {'status': 'native_blockout_verified', 'backend': self.backend,
                  'artifacts': [artifact(dest, scene).model_dump(), artifact(dest, dest / 'reopen.json').model_dump()],
                  'capabilities': read(dest / 'reopen.json')['capabilities'],
                  'unverified': read(dest / 'reopen.json')['unverified']}
        write(dest / 'manifest.json', result)
        return result
