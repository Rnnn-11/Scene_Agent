"""Offline Solar integration tests. No checkpoint downloads or real CUDA calls."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from coworld.guidance import SingleGPUVideoConfig, SingleGPUVideoAdapter, solar_split as split


def fixture(tmp_path):
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts/render.py').write_text('pass')
    h3 = tmp_path / 'H3'
    h3.mkdir()
    (h3 / 'modular_model_index.json').write_text(json.dumps({
        'vae': ['diffusers', 'vae', {'pretrained_model_name_or_path': 'team/hub'}]
    }))
    (h3 / 'vae').mkdir()
    (tmp_path / 'weights').mkdir()
    out = tmp_path / 'run'
    out.mkdir()
    args = SimpleNamespace(root=tmp_path, h3=h3, out=out, blocks=6, ff_chunk=1024, causal=False,
                           member=out/'member.safetensors', prompt=out/'prompt.txt', first=None,
                           structure=tmp_path/'clip.mp4', control=None, fewstep=None)
    for path in split.loras(args):
        path.write_bytes(b'weights')
    args.prompt.write_text('A rotating sculpture in a gallery.')
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=red:s=32x32:r=24',
                    '-frames:v', '158', '-threads', '1', str(args.structure)], check=True)
    return args


def test_solar_adapter_command_and_local_index(tmp_path, monkeypatch):
    a = fixture(tmp_path)
    monkeypatch.setenv('H3_WEIGHTS', str(a.h3))
    monkeypatch.setenv('SOLAR_DIR', str(a.root))
    cfg = SingleGPUVideoConfig(**SingleGPUVideoConfig.solar_paths())
    anchor = tmp_path / 'anchor.png'
    argv, env, sent = SingleGPUVideoAdapter(cfg).build_command(
        structure_video=a.structure, prompt_file=a.prompt, first_frame=anchor, out_dir=a.out)
    assert argv[2].endswith('solar_split.py')
    assert argv[argv.index('--blocks')+1] == '6'
    assert argv[argv.index('--ff-chunk')+1] == '1024'
    assert argv[argv.index('--first')+1] == str(anchor) and 'first_frame' in sent
    assert env['OMNI_CPU_OFFLOAD'] == env['HF_HUB_OFFLINE'] == '1'
    original = (a.h3 / 'modular_model_index.json').read_bytes()
    split.local_index(a.h3, a.out)
    assert (a.out / 'vae').resolve() == a.h3 / 'vae'
    assert str(a.h3) in (a.out/'modular_model_index.json').read_text()
    assert (a.h3 / 'modular_model_index.json').read_bytes() == original


def test_solar_verified_resume_and_condition_changes(tmp_path, monkeypatch):
    a = fixture(tmp_path)
    calls = []

    def simulate(args, stage):
        calls.append(stage)
        dest = {'encode': a.member, 'sample': a.out/'latent.safetensors',
                'decode': a.out/'render.mp4'}[stage]
        if stage == 'decode' and len(calls) == 3 and a.first is None:
            raise RuntimeError('decode interrupted')
        dest.write_bytes(b'checkpoint')
        split.atomic_json(a.out / (stage+'-peak.json'), 123)

    monkeypatch.setattr(split, 'supervise', simulate)
    with pytest.raises(RuntimeError, match='interrupted'):
        split.run_structure(a)
    split.run_structure(a)
    assert calls == ['encode', 'sample', 'decode', 'decode']
    (a.out / 'latent.safetensors').write_bytes(b'corrupt')
    calls.clear()
    split.run_structure(a)
    assert calls == ['sample', 'decode']
    a.first = tmp_path/'first.png'
    for changed in (a.first, a.prompt, a.first):
        calls.clear()
        changed.write_text('new ' + (changed.read_text() if changed.exists() else ''))
        split.run_structure(a)
        assert calls == ['encode', 'sample', 'decode']


def test_solar_short_clip_fails_before_worker(tmp_path, monkeypatch):
    a = fixture(tmp_path)
    monkeypatch.setattr(split.sp, 'check_output', lambda cmd: json.dumps({
        'streams': [{'nb_read_frames': '4', 'avg_frame_rate': '8/1'}]}))
    monkeypatch.setattr(split, 'supervise', lambda *_: pytest.fail('unexpected GPU worker'))
    with pytest.raises(ValueError, match='158-frame'):
        split.run_structure(a)


def test_solar_adapter_checks_evidence_and_returns_decoded_video(tmp_path, monkeypatch):
    a = fixture(tmp_path)
    cfg = SingleGPUVideoConfig(python_bin=sys.executable, repo_dir=str(a.root), h3_dir=str(a.h3),
                               gpu_lock_path=str(tmp_path/'gpu.lock'))
    adapter = SingleGPUVideoAdapter(cfg)
    original = split.sp.Popen
    def launch(cmd, **kwargs):
        if 'solar_split.py' not in str(cmd):
            return original(cmd, **kwargs)
        assert 'subject_definitions:' in a.prompt.read_text()
        assert '--first' not in cmd
        split.run_structure(a)
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0, returncode=0)
    def simulate(args, stage):
        dest = {'encode': a.member, 'sample': a.out/'latent.safetensors',
                'decode': a.out/'render.mp4'}[stage]
        dest.write_bytes(a.structure.read_bytes())
        split.atomic_json(a.out/(stage+'-peak.json'), 345)
    monkeypatch.setattr(split, 'supervise', simulate)
    monkeypatch.setattr(split.sp, 'Popen', launch)
    result = adapter.generate(structure_video=a.structure, prompt='Atrium', out_dir=a.out)
    assert len(result.keyframe_paths) == 4 and all(Path(f).exists() for f in result.keyframe_paths)
    assert result.vram_peak_mib == 345 and result.ff_chunk == 1024
    assert not result.used_first_frame
    assert set(result.solar_stages) == {'encode', 'sample', 'decode'}


def test_solar_ram_guard_refuses_busy_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(split, 'memory', lambda: (110, 20, 5))
    monkeypatch.setattr(split.sp, 'check_output', lambda *a, **k: '78000')
    with pytest.raises(SystemExit, match='Start refused'):
        split.supervise(SimpleNamespace(out=tmp_path), 'sample')


@pytest.mark.parametrize('use_first', [False, True])
def test_solar_fresh_encode_contract(tmp_path, monkeypatch, use_first):
    a = fixture(tmp_path)
    if use_first:
        a.first = tmp_path/'anchor.png'
        a.first.write_bytes(b'fixture')
    observations = []

    def sample_of(name, prompt, video, first):
        assert prompt == a.prompt.read_text() and video == str(a.structure)
        assert first == (str(a.first) if use_first else None)
        observations.append(video)
        if first:
            observations.append(first)
        return {'observations': observations}

    def encode_sample(encoder, item, dest):
        assert encoder[1] == 'cuda:0'
        assert (Path(encoder[0])/'modular_model_index.json').exists()
        assert len(item['observations']) == 1 + use_first
        Path(dest).write_bytes(b'encoded')

    from contextlib import nullcontext
    monkeypatch.setitem(sys.modules, 'render', SimpleNamespace(
        sample_of=sample_of, load_encoder=lambda *args: args, encode_sample=encode_sample))
    member = SimpleNamespace(keys=lambda: ['latent'], metadata=lambda: {'omni': '{"frames":158}'})
    monkeypatch.setitem(sys.modules, 'safetensors', SimpleNamespace(
        safe_open=lambda *args, **kwargs: nullcontext(member)))
    split.encode(a, 'cuda:0')
    assert a.member.read_bytes() == b'encoded'
