"""Serial media checks stay offline and differentiate readiness from inference."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image


@pytest.fixture
def suite(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]/'experiments/v5-xiaomi'))
    import check_remaining
    monkeypatch.setattr(check_remaining, 'LOCK', tmp_path/'gpu.lock')
    monkeypatch.setenv('H3_PYTHON', sys.executable)
    return check_remaining


def test_failed_anchor_blocks_e3_but_keeps_independent_checks(suite, monkeypatch, tmp_path):
    seen = []

    def run(stage, *_):
        seen.append(stage)
        if stage == 'qwen':
            raise RuntimeError('unavailable')
        return {'status': 'env_only' if stage.endswith('_env') else 'passed'}

    monkeypatch.setattr(suite, 'run_step', run)
    assert suite.schedule(tmp_path, tmp_path) == 1
    report = json.loads((tmp_path/'summary.json').read_text())
    assert report['solar_e3']['status'] == 'blocked_dependency'
    assert 'solar_e3' not in seen and 'flux' in seen and 'sam2' in seen
    assert report['ltx_env']['status'] == 'env_only'


def test_guard_stops_suite_and_preserves_verified_records(suite, monkeypatch, tmp_path):
    def run(stage, *_):
        if stage == 'solar_e2':
            raise suite.GuardStop('memory')
        return {'status': 'passed'}

    suite.save(tmp_path/'verified.json', {'flux': {'status': 'passed'}})
    monkeypatch.setattr(suite, 'run_step', run)
    assert suite.schedule(tmp_path, tmp_path) == 1
    report = json.loads((tmp_path/'summary.json').read_text())
    assert report['solar_e2']['status'] == 'guard_stop'
    assert report['qwen']['status'] == 'pending'
    assert 'flux' in json.loads((tmp_path/'verified.json').read_text())


def test_image_resume_only_reuses_valid_output(suite, monkeypatch, tmp_path):
    calls = []
    def probe(*_):
        calls.append(1)
        Image.linear_gradient('L').save(tmp_path/'anchor.png')
    monkeypatch.setattr(suite, 'guarded', probe)
    monkeypatch.setenv('QWEN_WEIGHTS', str(tmp_path))
    frame = tmp_path/'frame.png'
    frame.write_bytes(b'v1')
    result = suite.run_step('qwen', tmp_path, tmp_path, {})
    assert suite.run_step('qwen', tmp_path, tmp_path, result)['reused']
    frame.write_bytes(b'v2')
    result = suite.run_step('qwen', tmp_path, tmp_path, result)
    (tmp_path/'anchor.png').write_bytes(b'bad')
    suite.run_step('qwen', tmp_path, tmp_path, result)
    assert len(calls) == 3


def test_real_clip_validation(suite, tmp_path):
    video = tmp_path/'structure_trajectory.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=64x64:rate=24',
                    '-frames:v','158','-threads','1',str(video)],check=True)
    suite.save(tmp_path/'structure-video-meta.json', dict(sha256=suite.digest(video),fps=24,nb_frames=158))
    assert suite.run_step('structure', tmp_path,tmp_path,{})['status'] == 'passed'
    assert (tmp_path/'frame.png').exists()
    assert not suite.checked_video(tmp_path, video, None)
    dest = tmp_path/'render.mp4'
    dest.write_bytes(video.read_bytes())
    prompt = tmp_path/'prompt.txt'
    prompt.write_text(suite.PROMPT)
    stages = dict(encode={}, sample={}, decode=dict(sha256=suite.digest(dest)))
    suite.save(tmp_path/'solar-stages.json', dict(stages=stages, binding=dict(
        blocks=6, ff_chunk=1024, causal=False, structure=suite.digest(video), first=None, prompt=suite.digest(prompt))))
    suite.save(tmp_path/'video-receipt.json', dict(mode='local_single_gpu',backend_name='solar_single_gpu',
                                                 solar_stages=stages))
    assert suite.checked_video(tmp_path, video, None)
    assert not suite.checked_video(tmp_path, video, tmp_path/'frame.png')
    dest.write_bytes(b'bad')
    assert not suite.checked_video(tmp_path, video, None)


def test_guard_blocks_busy_gpu(suite, tmp_path, monkeypatch):
    monkeypatch.setattr(suite.sp, 'check_output', lambda *a, **kw:'77000')
    monkeypatch.setattr('coworld.guidance.solar_split.memory', lambda: 'test')
    with pytest.raises(suite.GuardStop):
        suite.guarded([], tmp_path/'log')


def test_worldrender_verified_install_and_resume(suite, monkeypatch, tmp_path):
    import hashlib
    import types
    import download_worldrender as wr

    calls = []
    data = b'abc' * 512

    def download(repo, name, *, revision, local_dir, token):
        calls.append(token)
        path = local_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(hf_hub_download=download))
    for var in ('HF_HUB_OFFLINE', 'HF_HUB_DISABLE_XET'):
        monkeypatch.setenv(var, '1')
    monkeypatch.setattr(wr, 'FILES', [
        (*entry[:4], len(data), hashlib.sha256(data).hexdigest()) for entry in wr.FILES
    ])
    root = tmp_path / 'WorldRender'
    wr.main(root)
    wr.main(root)
    assert calls == [False, True]
    monkeypatch.setattr(suite, 'CKPT', tmp_path)
    monkeypatch.setattr(suite.sp, 'run', lambda *a, **kw: None)
    for var in ('WORLDRENDER_CONTROL', 'WORLDRENDER_SAMPLER'):
        monkeypatch.delenv(var, raising=False)
    suite.worker('worldrender_env', tmp_path)
    (root / wr.FILES[0][0] / wr.FILES[0][3]).write_bytes(b'x' * len(data))
    with pytest.raises(SystemExit, match='SHA256'):
        wr.main(root)
