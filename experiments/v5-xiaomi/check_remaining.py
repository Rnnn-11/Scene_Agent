"""Serial offline acceptance on the Xiaomi single GPU. Never launches an author or judge."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
import traceback

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'CoWorld/src'))
LOCK = REPO / 'CoWorld/runs/.v531-gpu0.lock'
VLM = Path(os.getenv('VLM', '/mnt/vlm-ks3/chenkaijin'))
CKPT = VLM / 'ckpt'
PROMPT = 'A single moving block in a neutral studio. Preserve its silhouette and motion.'
STAGES = ('structure', 'solar_e2', 'qwen', 'solar_e3', 'flux', 'da3', 'sam2',
          'worldrender_env', 'ltx_env')


class GuardStop(RuntimeError):
    pass


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def model_dir(name, base):
    """Accept a direct HF checkpoint or one unambiguous local subdirectory."""
    if os.getenv(name):
        return Path(os.environ[name]).resolve()
    candidates = [p for p in (base, *sorted(base.glob('*')), *sorted(base.glob('*/*')))
                  if (p/'config.json').is_file() and any(p.glob('*.safetensors'))]
    if len(candidates) != 1:
        raise FileNotFoundError(f'Set {name} to a local checkpoint. Candidates: {candidates}')
    return candidates[0]


def geometry(name, image, out):
    import numpy as np
    import torch
    from PIL import Image

    if name == 'da3':
        weights = model_dir('DA3_WEIGHTS', CKPT/'DA3')
        sys.path.append(str(REPO/'3dcodeverse/third_party/Depth-Anything-3/src'))
        from depth_anything_3.api import DepthAnything3
        print(weights)
        model = DepthAnything3.from_pretrained(str(weights), local_files_only=True).to('cuda').eval()
        pred = model.inference([str(image)], process_res=336)
        depth = np.asarray(pred.depth, dtype=np.float32)
        if depth.ndim != 3 or not np.isfinite(depth).all() or np.ptp(depth) <= 0:
            raise ValueError('Invalid depth prediction')
        np.save(out/'depth.npy', depth)
    else:
        img = Image.open(image).convert('RGB')
        point = [img.width//2, img.height//2]
        if os.getenv('SAM2_CHECKPOINT'):
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            predictor = SAM2ImagePredictor(build_sam2(
                os.environ['SAM2_CONFIG'], os.environ['SAM2_CHECKPOINT'], device='cuda'))
            predictor.set_image(np.asarray(img))
            masks, scores, _ = predictor.predict(point_coords=np.array([point]),
                                                point_labels=np.array([1]))
            mask = masks[scores.argmax()]
        else:
            weights = model_dir('SAM2_WEIGHTS', CKPT/'sam2.1-hiera-large')
            from transformers import Sam2Model, Sam2Processor
            print(weights)
            processor = Sam2Processor.from_pretrained(str(weights), local_files_only=True)
            model = Sam2Model.from_pretrained(str(weights), local_files_only=True).to('cuda').eval()
            batch = processor(images=img, input_points=[[[point]]],
                              input_labels=[[[1]]], return_tensors='pt').to('cuda')
            with torch.inference_mode():
                pred = model(**batch)
            masks = processor.post_process_masks(pred.pred_masks.cpu(), batch.original_sizes.cpu())[0]
            mask = masks[0, int(pred.iou_scores[0, 0].argmax())].numpy()
        if mask.shape != (img.height, img.width) or not mask.any() or mask.all():
            raise ValueError('Invalid segmentation mask')
        Image.fromarray(mask.astype('uint8')*255).save(out/'mask.png')


def worker(name, out):
    image = out/'frame.png'
    if name in ('da3', 'sam2'):
        geometry(name, image, out)
    elif name == 'qwen':
        from coworld.guidance import QwenDaemonClient
        with QwenDaemonClient(weights=os.environ['QWEN_WEIGHTS'],
                              python_bin=os.environ.get('QWEN_PYTHON') or os.environ['H3_PYTHON'],
                              ready_timeout_s=1800, log_path=out/'qwen-worker.log') as q:
            q.edit(image=image, prompt='Give this block a warm ochre finish. Preserve the camera and shape.',
                   out=out/'anchor.png', steps=4)
            print(q.telemetry)
    elif name == 'flux':
        from coworld.guidance import FluxDevConfig, FluxDevT2IAdapter
        cfg = FluxDevConfig(python_bin=os.environ.get('FLUX_PYTHON') or os.environ['H3_PYTHON'],
                            weights_dir=os.environ['FLUX_WEIGHTS'], steps=4, width=512, height=512,
                            timeout_s=3000, gpu_lock_path=str(out/'.flux.lock'))
        print(FluxDevT2IAdapter(cfg).generate(prompt=PROMPT, out_dir=out))
    elif name == 'worldrender_env':
        root = Path(os.getenv('WORLDRENDER_DIR', '/tmp/WorldRender'))
        sp.run([sys.executable, 'inference.py', '--help'], cwd=root, check=True)
        for var, default in (
            ('WORLDRENDER_CONTROL', '/tmp/worldrender_loras/worldrender/worldrender-h3-ref2va-proxy-control-lora.safetensors'),
            ('WORLDRENDER_SAMPLER', '/tmp/worldrender_loras/dmad/minimax_h3/dmad_minimax_h3_4step_lora_critic.safetensors')):
            persistent = CKPT / 'WorldRender' / Path(default).relative_to('/tmp/worldrender_loras')
            path = Path(os.getenv(var, persistent if persistent.is_file() else default))
            if not path.is_file() or path.stat().st_size < 1024:
                raise FileNotFoundError(f'{var}: {path}')
    elif name == 'ltx_env':
        import torch
        import ltx_core
        import ltx_pipelines
        root = Path(os.getenv('LTX_WEIGHTS', CKPT/'LTX2.5'))
        if not torch.cuda.is_available() or not any(root.rglob('*.safetensors')):
            raise RuntimeError(f'Check CUDA and {root}')
        print(ltx_core, ltx_pipelines, root)


def guarded(cmd, log, timeout=3600):
    from coworld.guidance import shared_gpu_device_lock
    from coworld.guidance.solar_split import memory
    with shared_gpu_device_lock(LOCK), log.open('a') as f:
        print('Attempt', time.strftime('%Y-%m-%d %H:%M:%S'), file=f, flush=True)
        free = int(sp.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15))
        if free < 80000 or memory().limit():
            raise GuardStop(f'Insufficient headroom: {free} MiB free, {memory()}')
        p = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT, start_new_session=True)
        start = time.monotonic()
        report = 0
        try:
            while p.poll() is None:
                m = memory()
                elapsed = time.monotonic()-start
                if elapsed >= report:
                    print(round(elapsed), m, file=f, flush=True)
                    report = elapsed+15
                if m.limit() or elapsed >= timeout:
                    raise GuardStop(f'Guard at {elapsed:.1f}s: {m}')
                time.sleep(.25)
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        if p.returncode:
            raise RuntimeError(f'Worker exit {p.returncode}, see {log}')


def checked_video(folder, video, anchor):
    """Only accept a previous real run with matching inputs and video bytes."""
    from coworld.guidance.single_gpu_media import decode_video_keyframes
    try:
        receipt = json.loads((folder/'video-receipt.json').read_text())
        report = json.loads((folder/'solar-stages.json').read_text())
        b = report['binding']
        if not (receipt['mode'] == 'local_single_gpu' and receipt['backend_name'] == 'solar_single_gpu'
                and set(report['stages']) == {'encode', 'sample', 'decode'}
                and b['blocks'] == 6 and b['ff_chunk'] == 1024 and b['causal'] is False
                and PROMPT in (folder/'prompt.txt').read_text()
                and b['structure'] == digest(video) and b['first'] == (digest(anchor) if anchor else None)
                and b['prompt'] == digest(folder/'prompt.txt')
                and receipt['solar_stages'] == report['stages']
                and report['stages']['decode']['sha256'] == digest(folder/'render.mp4')):
            return False
        return len(decode_video_keyframes(folder/'render.mp4', folder/'acceptance-frames', max_frames=4)) == 4
    except (KeyError, TypeError, OSError, ValueError, sp.SubprocessError):
        return False


def run_step(name, run, out, old):
    from coworld.guidance import SingleGPUVideoAdapter, SingleGPUVideoConfig
    from coworld.guidance.solar_split import advise_cache
    from PIL import Image, ImageStat

    video = run/'structure_trajectory.mp4'
    frame = out/'frame.png'
    anchor = out/'anchor.png'
    if name == 'structure':
        if not video.exists():
            sp.run([sys.executable, str(HERE.with_name('check_solar.py')), '--out', str(run),
                    '--blender-only'], check=True)
        meta = json.loads((run/'structure-video-meta.json').read_text())
        if digest(video) != meta['sha256'] or (meta['nb_frames'], meta['fps']) != (158, 24):
            raise ValueError('Blender clip does not match its 158-frame metadata')
        sp.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-frames:v', '1', str(frame)], check=True)
        return {'status': 'passed', 'sha256': meta['sha256']}
    if name.startswith('solar_'):
        first = anchor if name == 'solar_e3' else None
        folder = (out/'e3' if first else run)/'video'
        # Allow a previously started check_solar to finish under the same device lock.
        from coworld.guidance import shared_gpu_device_lock
        with shared_gpu_device_lock(LOCK):
            reused = checked_video(folder, video, first)
        if not reused:
            cfg = SingleGPUVideoConfig(gpu_lock_path=str(LOCK), qwen_weights=os.environ.get('QWEN_WEIGHTS'),
                                       **SingleGPUVideoConfig.solar_paths())
            log = folder/'video-backend.log'
            pos = log.stat().st_size if log.exists() else 0
            try:
                SingleGPUVideoAdapter(cfg).generate(structure_video=video, first_frame=first,
                                                    prompt=PROMPT, out_dir=folder)
            except Exception as exc:
                if log.exists():
                    with log.open('rb') as f:
                        f.seek(max(pos, log.stat().st_size - 4096))
                        tail = f.read().decode(errors='replace')
                    if 'Guard stopped' in tail or 'Start refused' in tail:
                        raise GuardStop(tail[-450:]) from exc
                raise
            if not checked_video(folder, video, first):
                raise ValueError('Solar output verification failed')
        return {'status': 'passed', 'reused': reused, 'output': str(folder/'render.mp4')}
    python = os.environ['H3_PYTHON']
    if name in ('qwen', 'flux'):
        python = sys.executable
    elif name == 'ltx_env':
        python = os.getenv('LTX_PYTHON', str(VLM/'envs/ltx25_env/bin/python'))
    elif name in ('da3', 'sam2'):
        python = os.getenv(name.upper()+'_PYTHON', python)
    outputs = {'qwen': anchor, 'flux': out/'wm0_ideation.png', 'da3': out/'depth.npy', 'sam2': out/'mask.png'}
    dest = outputs.get(name)
    key = [digest(frame) if name != 'flux' else PROMPT, python, digest(HERE)]
    key.extend(os.getenv(k) for k in ('H3_PYTHON', name.upper()+'_WEIGHTS', name.upper()+'_PYTHON',
                                      'SAM2_CHECKPOINT', 'SAM2_CONFIG'))
    if dest and old.get('status') == 'passed' and old.get('key') == key and dest.exists() and digest(dest)==old.get('sha256'):
        return dict(old, reused=True)
    if dest:
        dest.unlink(missing_ok=True)
    try:
        guarded([python, '-u', str(HERE), '--worker', name, '--run', str(run)], out/(name+'.log'))
    finally:
        if name in ('qwen', 'flux'):
            folder = Path(os.environ[name.upper()+'_WEIGHTS'])
            for sub in ('transformer', 'text_encoder', 'text_encoder_2', 'vae'):
                advise_cache(folder/sub)
    if not dest:
        return {'status': 'env_only'}
    if dest.suffix == '.png':
        with Image.open(dest) as img:
            if max(ImageStat.Stat(img.convert('RGB')).stddev) <= 0:
                raise ValueError('Blank image')
    return {'status': 'passed', 'output': str(dest), 'key': key, 'sha256': digest(dest), 'reused': False}


def schedule(run, out):
    path = out/'summary.json'
    cache = out/'verified.json'
    prior = json.loads(cache.read_text()) if cache.exists() else {}
    results = {k: {'status': 'pending'} for k in STAGES}
    needs = {'solar_e2': ['structure'], 'solar_e3': ['structure','qwen'],
             'qwen': ['structure'], 'da3': ['structure'], 'sam2': ['structure']}
    for name in STAGES:
        if any(results[k]['status'] != 'passed' for k in needs.get(name, ())):
            results[name] = {'status': 'blocked_dependency'}
        else:
            print('Starting', name, flush=True)
            results[name] = {'status': 'running'}
            save(path, results)
            start = time.monotonic()
            try:
                results[name] = run_step(name, run, out, prior.get(name, {}))
                if results[name]['status'] == 'passed':
                    prior[name] = results[name]
                    save(cache, prior)
            except GuardStop as exc:
                results[name] = {'status': 'guard_stop', 'error': str(exc)}
            except Exception as exc:
                traceback.print_exc()
                results[name] = {'status': 'failed', 'error': str(exc)}
            results[name]['seconds'] = round(time.monotonic()-start, 1)
        save(path, results)
        print(name, results[name]['status'], flush=True)
        if results[name]['status'] == 'guard_stop':
            break
    for stage, result in results.items():
        print(stage, result['status'], result.get('error', ''), flush=True)
    print('Summary', path, flush=True)
    return int(any(v['status'] not in ('passed', 'env_only') for v in results.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=REPO/'CoWorld/runs/solar-fresh-01')
    parser.add_argument('--worker', choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = args.run.resolve()
    out = run/'acceptance'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0',
                      HF_HUB_DISABLE_TELEMETRY='1', OMP_NUM_THREADS='4')
    os.environ.setdefault('H3_PYTHON','/tmp/h3-env/bin/python')
    os.environ.setdefault('SOLAR_DIR', str(VLM/'solarrenderer'))
    os.environ.setdefault('QWEN_WEIGHTS', '/mnt/images-ks3-hd/models/lmm/Qwen-Image-Edit')
    os.environ.setdefault('FLUX_WEIGHTS', '/mnt/images-ks3-hd/models/vae/FLUX_1-dev')
    if args.worker:
        worker(args.worker, out)
        return 0
    # Convert a normal termination request into stack unwinding for worker cleanup.
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Acceptance already running for this directory')
        print('PID', os.getpid(), 'output', out, flush=True)
        return schedule(run, out)


if __name__ == '__main__':
    raise SystemExit(main())
