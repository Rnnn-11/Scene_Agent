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
    """Bounds probe and editable mesh transfer with an independent native reopen."""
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

    def export(self, source, dest, cfg):
        """Import measured meshes into a clean Blender process, then reopen and render."""
        import os
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        from PIL import Image, ImageStat
        from .scene_records import artifact, verify_artifact
        from .workspace import Failure, describe, filehash, lock

        source, dest = source.resolve(), dest.resolve()
        if dest.is_relative_to(source):
            raise Failure('invalid_path', 'use a new output directory outside the scene')
        blender = shutil.which(cfg.get('blender_binary', 'blender'))
        if not blender:
            raise Failure('missing_backend', 'Blender executable not found')
        transfer = Path('runtime/blender/transfer.mjs').resolve()
        worker = Path('runtime/blender/native.py').resolve()
        rt = Path(cfg['verse']).resolve()/'harness/runtime_js'
        identity = dict(source=describe(source), transfer=filehash(transfer), worker=filehash(worker),
                        blender=subprocess.check_output([blender,'--version'],text=True).splitlines()[0])
        with lock(dest.parent / ('.'+dest.name+'.blender.lock')):
            if dest.exists():
                if not (dest/'manifest.json').is_file():
                    raise Failure('run_exists', str(dest))
                result=read(dest/'manifest.json')
                if result['identity'] != identity:
                    raise Failure('stale_revision', 'Blender export inputs changed')
                for ref in result['artifacts']:
                    verify_artifact(dest,ref)
                return result
            temp = Path(tempfile.mkdtemp(prefix=dest.name+'-attempt-',dir=dest.parent))
            def execute(command, label):
                with (temp/(label+'.log')).open('w') as log:
                    res=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
                if res.returncode:
                    raise Failure('blender_failed',str(temp/(label+'.log')))
            execute(['node',transfer,source,temp/'data.json',rt],'transfer')
            for mode in ('create','reopen'):
                execute([blender,'-b','-t','4','--factory-startup','--disable-autoexec',
                         '--python-exit-code','1','--python',worker,'--',mode,temp],mode)
            measurements=read(temp/'reopen.json')
            if measurements!=read(temp/'create.json') or identity['source']!=describe(source):
                raise Failure('stale_revision',str(temp))
            with Image.open(temp/'preview.png') as im:
                stat=ImageStat.Stat(im.convert('L'))
                if stat.stddev[0]<1 or not 1<stat.mean[0]<254:
                    raise Failure('invalid_preview',str(temp/'preview.png'))
            result=dict(status='reopened',backend=self.backend,identity=identity,
                        metrics={k:v for k,v in measurements.items() if k not in ('transforms','ids')},
                        capabilities=['editable meshes','zone collections','base materials','authored cameras',
                                      'sampled object and camera transforms at 24 fps'],
                        unverified=read(temp/'data.json')['gaps'],
                        artifacts=[artifact(temp,p).model_dump() for p in sorted(temp.iterdir())])
            write(temp/'manifest.json', result)
            os.rename(temp,dest)
            return result
