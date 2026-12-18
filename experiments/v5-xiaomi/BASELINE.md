# Xiaomi 3DCodeVerse Blender baseline

From the repository root on the Xiaomi host, use the same environment as the
V5 run. The default case is `scn_hard_canal_town`. The launcher creates a
separate run under `CoWorld/runs/native-blender-canal-01`.

```bash
bash experiments/v5-xiaomi/baseline.sh check
bash experiments/v5-xiaomi/baseline.sh launch
bash experiments/v5-xiaomi/baseline.sh watch
tail -f CoWorld/runs/native-blender-canal-01.log
```

`check` is offline and optional. `launch` starts a detached live run with
preflight. `status` prints one snapshot. Ctrl-C on the watcher only ends the
watcher. For foreground execution use `start` or `resume`. Both accept
`--case ID --run NAME`. Use those same options to monitor a custom run.
Inspect any incomplete call in `calls/` before recovery. Resume validates
the manifest and reuses matching receipts. It refuses to automatically
resubmit an invocation whose outcome is unknown.

Use the clean 3DCodeVerse checkout pinned by `CoWorld/configs/upstreams.lock.yaml`
at `CoWorld/vendor/3dcodeverse`. The launcher reads `C3D_PYTHON`, optional
`NATIVE_PYTHON` (Python 3.13 with the harness dependencies), `BLENDER_BIN`
(5.2 LTS), `C3D_RUNTIME_JS`, Puppeteer cache and `MIFY_CODEX_BIN`. The
upstream probe needs Node and Chromium. Modeling uses bpy and rendering uses
Cycles on CPU. The V5 pipeline does not depend on these probes.

The host adapts the authoring loop for serial Mify calls. It supplies the
upstream instructions, receives JSON file contents, invokes the pinned native
CLI and gives a fresh judge the upstream brief and images. The protocol has
one scored round (r00), up to two plan corrections, two check repairs and one
visual review. There is no post-score optimization. Usage is tracked without
a token cap. No V5 scene or V5 verdict is supplied to either model.

Inspect `score.json` for the official scene v2 criteria, overall score and
pass flag. The scene is at `work/artifacts/scene.blend`, the evidence is in
`work/judge/r00/`. A scored run can fail. Compare overall scores only when
both sides were evaluated under the same rubric and evidence protocol.
