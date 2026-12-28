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

    def sample_of(name, prompt, video, first):
        observations = []
        assert prompt == a.prompt.read_text() and video == str(a.structure)
        assert first == (str(a.first) if use_first else None)
        observations.append(video)
        if first:
            observations.append(first)
        return {'observations': observations}

    encoders = SimpleNamespace(get_qwen3vl_prompt_embeds=lambda model: 'embeddings')
    monkeypatch.setitem(sys.modules, 'diffusers.modular_pipelines.minimax_h3',
                        SimpleNamespace(encoders=encoders))

    def encode_sample(encoder, item, dest):
        model = SimpleNamespace(to_empty=lambda device: None)
        assert encoders.get_qwen3vl_prompt_embeds(model) == 'embeddings'
        assert encoder[1] == 'cuda:0'
        assert (Path(encoder[0])/'modular_model_index.json').exists()
        assert len(item['observations']) == 1 + use_first
        Path(dest).write_bytes(b'encoded')

    from contextlib import nullcontext
    monkeypatch.setitem(sys.modules, 'render', SimpleNamespace(
        sample_of=sample_of, load_encoder=lambda *args: args, encode_sample=encode_sample))
    member = SimpleNamespace(
        keys=lambda: ['prompt_embeds', 'target_latents', 'observation_0_latents', 'observation_1_latents'],
        get_slice=lambda name: SimpleNamespace(get_shape=lambda: [1, 24]),
        metadata=lambda: {'omni': '{"frames":158}'},
    )
    monkeypatch.setitem(sys.modules, 'safetensors', SimpleNamespace(
        safe_open=lambda *args, **kwargs: nullcontext(member)))
    split.encode(a, 'cuda:0')
    assert a.member.read_bytes() == b'encoded'
    a.member.unlink()
    member.keys = lambda: ['target_latents', 'observation_0_latents']
    with pytest.raises(ValueError, match='prompt_embeds'):
        split.encode(a, 'cuda:0')
    assert not a.member.exists()


def test_solar_hot_weights_and_memory_limits(tmp_path):
    def read(total, rss, active, inactive, cache, shmem=0, dirty=0, writeback=0):
        stats = dict(rss=rss, active_file=active, inactive_file=inactive, cache=cache,
                     shmem=shmem, dirty=dirty, writeback=writeback)
        (tmp_path/'memory.usage_in_bytes').write_text(str(int(total*split.GIB)))
        (tmp_path/'memory.stat').write_text(''.join(
            f'total_{k} {int(v*split.GIB)}\n' for k, v in stats.items()
        ))
        return split.memory(tmp_path)

    mem = read(127.882, 16.096, 89.27, 2.844, 92.114)
    assert mem.working > 125 and mem.pressure < 40
    assert mem.limit() is None
    assert split.Memory(167.29, 102.63, 55.29, 75.04).limit() is None
    assert read(175, 16, 130, 5, 135).limit() is None
    assert read(150, 20, 85, 5, 90, shmem=70).pressure == 130
    assert read(150, 20, 85, 5, 90, dirty=45, writeback=22).pressure == 127
    assert read(189.99, 80, 20, 5, 25).limit() is None
    assert read(190, 16, 130, 5, 135).limit() == 'total >= 190 GiB'


@pytest.mark.parametrize('at_start', [True, False])
def test_solar_total_limit_at_start_and_during_encode(tmp_path, monkeypatch, at_start):
    from unittest.mock import Mock

    hot = split.Memory(189, 180, 70, 140)
    full = split.Memory(190, 100, 30, 50)
    readings = iter([full, full] if at_start else [hot, hot, hot, full])
    monkeypatch.setattr(split, 'memory', lambda: next(readings))
    monkeypatch.setattr(split.sp, 'check_output', lambda *a, **kw: '81090')
    monkeypatch.setattr(split.time, 'sleep', lambda _: None)
    child = Mock()
    child.poll.return_value = None
    launch = Mock(return_value=child)
    monkeypatch.setattr(split.sp, 'Popen', launch)
    args = SimpleNamespace(out=tmp_path, h3=tmp_path, structure=tmp_path/'clip.mp4')
    with pytest.raises(SystemExit, match='total >= 190 GiB'):
        split.supervise(args, 'encode')
    if at_start:
        launch.assert_not_called()
    else:
        launch.assert_called_once()
        child.kill.assert_called_once()
        child.wait.assert_called_once()


def test_one_shot_releases_only_after_success_and_restores_hook():
    events = []
    model = SimpleNamespace(to_empty=lambda device: events.append(device))
    result = object()

    def forward(text_encoder, *, token_ids):
        assert text_encoder is model
        events.append(token_ids)
        return result

    encoders = SimpleNamespace(get_qwen3vl_prompt_embeds=forward)
    with split.one_shot_text_encoder(encoders):
        assert encoders.get_qwen3vl_prompt_embeds(model, token_ids=[1]) is result
        assert events == [[1], 'meta']
        with pytest.raises(RuntimeError, match='second'):
            encoders.get_qwen3vl_prompt_embeds(model, token_ids=[2])
    assert encoders.get_qwen3vl_prompt_embeds is forward
    with pytest.raises(RuntimeError, match='did not run'):
        with split.one_shot_text_encoder(encoders):
            pass
    with pytest.raises(TypeError):
        with split.one_shot_text_encoder(encoders):
            encoders.get_qwen3vl_prompt_embeds(model)
    assert events == [[1], 'meta']
    assert encoders.get_qwen3vl_prompt_embeds is forward


def test_solar_advises_idle_qwen_and_flux_caches_before_encode_and_sample(tmp_path, monkeypatch):
    qwen_dir = tmp_path / 'qwen'
    flux_dir = tmp_path / 'flux'
    (qwen_dir / 'transformer').mkdir(parents=True)
    (flux_dir / 'vae').mkdir(parents=True)
    (qwen_dir / 'transformer' / 'shard.safetensors').write_bytes(b'x')
    (flux_dir / 'vae' / 'shard.safetensors').write_bytes(b'y')
    monkeypatch.setenv('QWEN_WEIGHTS', str(qwen_dir))
    monkeypatch.setenv('FLUX_WEIGHTS', str(flux_dir))

    advised = []
    monkeypatch.setattr(
        split,
        'advise_cache',
        lambda folder, *, recursive=False: advised.append((Path(folder), recursive)),
    )
    monkeypatch.setattr(split.sp, 'check_output', lambda *a, **kw: '81090')
    from unittest.mock import Mock

    for stage, expected_h3_sub in (('encode', 'transformer_ref'), ('sample', 'text_encoder')):
        advised.clear()
        readings = iter([split.Memory(120, 90, 10, 20), split.Memory(60, 40, 10, 20)])
        monkeypatch.setattr(split, 'memory', lambda: next(readings))
        child = Mock()
        child.poll.return_value = 0
        child.returncode = 0
        monkeypatch.setattr(split.sp, 'Popen', lambda *a, **kw: child)
        args = SimpleNamespace(out=tmp_path, h3=tmp_path / 'h3', structure=tmp_path / 'clip.mp4')
        split.supervise(args, stage)
        assert advised == [
            (tmp_path / 'h3' / expected_h3_sub, False),
            (qwen_dir.resolve(), True),
            (flux_dir.resolve(), True),
        ]

    # SingleGPUVideoAdapter forwards cfg.qwen_weights when QWEN_WEIGHTS is unset in env.
    monkeypatch.delenv('QWEN_WEIGHTS', raising=False)
    cfg = SingleGPUVideoConfig(
        python_bin=sys.executable,
        repo_dir=str(tmp_path / 'repo'),
        h3_dir=str(tmp_path / 'h3'),
        qwen_weights=str(qwen_dir),
        gpu_lock_path=str(tmp_path / 'gpu.lock'),
    )
    _, env, _ = SingleGPUVideoAdapter(cfg).build_command(
        structure_video=tmp_path / 'clip.mp4',
        prompt_file=tmp_path / 'prompt.txt',
        out_dir=tmp_path / 'out',
    )
    assert env['QWEN_WEIGHTS'] == str(qwen_dir.resolve())

