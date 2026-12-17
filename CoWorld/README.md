# Co-World

## V5 原生 Blender

默认的 `generate` 使用 Blender Python 建模并用 Cycles 渲染。交付目录包含可编辑的 `scene.blend` 和源码。运行需要 Python 3.13、Blender 和 Linux。默认使用 bubblewrap，[小米开发机与 GPT-6.2](docs/HARNESS-V5.md#小米开发机与-gpt-62) 使用 Landlock 和 seccomp。建模与渲染无需 Node 或 Chrome。

```bash
coworld generate --ablation C --prompt 'A furnished studio' --run studio-01 --prepare-only
coworld status --run studio-01
python -m pytest -q --import-mode=importlib -m 'not live' tests/unit/test_v5*.py
```

准备命令不会调用模型。默认 G 组在执行时需要本地 Qwen 权重。测试使用模拟模型并实际构建、重开和渲染场景。各组配置、恢复、计量和交付说明见 [V5 工作流](docs/HARNESS-V5.md)。

2026-12-16 的[离线验收](docs/HARNESS-V5.md#离线验收记录)分批去重后 195 项通过，其中 V5 36 项。测试使用真实 Blender 和模拟模型，未进行线上评分。

## 历史工作流与对照记录

[CoWorld V4 整体方案、运行命令与验证范围](docs/HARNESS-V4.md) 覆盖分层规划、外围巡检、受控修复、Three.js 与 Blender 交付，以及官方运河题串行对照。使用 `generate --v4` 启用，历史运行保留原入口。

Co-World 用 Python 驱动固定版本的 3DCodeVerse，用 Chrome 和 Three.js 采集对象级证据，并把图像或视频参考接入局部源码编辑。评测名称为「3DCodeVerse 历史场景题子集 × 当前 Scene Harness v2」。所有命令从本目录运行。

## 本地开放模型实测

FLUX.2 [klein] 4B 已在一张 RTX 4090 上将渔村原帧转换为 1344×768 图像参考。四步推理的端到端用时为 419.1 秒，PyTorch 峰值分配为 1,851 MiB，峰值保留为 2,872 MiB。使用 Apache 2.0 的官方 BF16 权重和固定 seed 0。 [三联对照](runs/coastal-klein-study/comparison/before-reference-after.jpg) · [生成记录](runs/coastal-klein-study/queries/request-0000/result.json) · [权重锁](configs/flux2-klein-4b.lock.json)

Codex CLI 的 `gpt-6-astra` 将图像参考中的木板、门窗与屋面细节应用于中央小屋，三个视角测得 17,689、17,683 和 15,904 个目标像素变化。小屋的 108 个三角面及几何哈希一致。生成图中邻屋出现了额外装饰，局部补丁的范围由场景对象注册表约束。 [验证报告](runs/coastal-klein-study/rounds/r01/attempt-0/validation/report.json) · [几何核对](runs/coastal-klein-study/comparison/geometry-check.json)

图像分支发布了版本 `65f913e76c92`。独立 `gpt-6-astra` 裁判对共享粗模和图像细化版分别打分 0.6444 和 0.6510，确认六项原题必选项均满足。0.0066 的变化小于此前同场景 0.0242 的 A/A 差，统计效果仍需正式配对评测。 [独立评分](runs/coastal-klein-study/image-only-score.json) · [发布指针](runs/coastal-klein-study/head.json)

`configs/local-gpu.yaml` 选择本地图像后端和 Solar 的八卡可见配置。Solar worker 在显存允许时按连续层分配权重，对其余层使用 CPU 卸载，并对 VAE 使用空间分块。小型 H3 实测将八层各放一张卡，BF16 输出逐元素匹配单卡结果。官方样例和渔村视频的完整运行状态由各自的编码、采样和媒体记录提供。 [八卡前向验证](runs/probes/solar/dispatch-smoke-retry.log) · [Solar 输出目录](runs/solar-eight-gpu/)

```bash
coworld --config configs/local-gpu.yaml reference --from-run coastal-base --run coastal-flux-replay --mode image --backend flux --live
```

迁移到另一台机器时，先复制项目源码和所需的 `runs/` 产物。在目标机按下文重建环境和两个锁定的 checkout。配置中的 `flux.python` 和 `flux.weights` 指向目标机的实际路径。Solar 的部署清单包含绝对权重路径，可用固定的文件哈希在目标机重新生成。

```bash
python runtime/solar/manifest.py --h3 "$COWORLD_H3" --loras "$COWORLD_SOLAR_WEIGHTS" \
  --out "$COWORLD_WEIGHT_MANIFEST" --deployment-license-verified
```

## 交付状态

|阶段|已验证|证据|
|---|---|---|
|T0|四道历史题逐字导入，固定上游版本，Python 3.13、Node 24、Three r182、真实 Chrome WebGL。Codex 双图结构化探针通过|[预检](runs/preflight.json) · [双图结果](runs/probes/default.result.json) · [题目清单](configs/cases.yaml)|
|T1|庭园和渔村通过上游技术门禁，各有两台 authored 相机。修改水面后，独立裁判确认两道题各 6/6 项原题必选项|[庭园评分](runs/smoke/rounds/r00/attempt-1/workspace/judge/r00/score.json) · [渔村评分](runs/coastal-base/rounds/r00/attempt-1/workspace/judge/r00/score.json)|
|T2|两个场景已生成 1344×768、24 fps、158 帧的灰盒视频。首、中、末帧保存 RGB、实例 ID、语义、区域和 16 位毫米深度|[庭园采集](runs/smoke/rounds/r00/attempt-1/capture/manifest.json) · [渔村结构视频](runs/coastal-base/rounds/r00/attempt-1/capture/structure.mp4)|
|T3|Codex 读取渔村原帧与对象注册表，主动选择静态图像。本地 FLUX 真实出图并完成局部源码修改。HTTP profile 单独完成离线验证|[真实决策](runs/coastal-base/decisions/real-codex-v2/decision.json) · [本地图像记录](runs/coastal-klein-study/queries/request-0000/result.json)|
|T4|锁定非流式四步 runner、Hub revision 与两份 LoRA 哈希。增加八卡可见的层分片和 CPU 卸载 worker|[部署探针](runs/probes/solar-deployment.json) · [八卡运行记录](runs/solar-eight-gpu/)|
|T5|真实 3D 网格和已应用材质经过重新构建，比较了三个视角、对象指纹和非目标对象。渔村结果来自 fixture 参考|[局部对照图](runs/coastal-fixture-loop/comparison/cottage.png) · [几何报告](runs/coastal-fixture-loop/rounds/r01/attempt-0/validation/report.json) · [材质报告](runs/coastal-fixture-loop/rounds/r02/attempt-1/validation/report.json)|
|T6|独立候选、原子发布、缓存、恢复和拒绝路径已运行。越界相机修改保留原 head，第一版渔村材质因重渲染不可见被拒绝|[相机越界](runs/smoke-rejected/rounds/r01/attempt-0/validation/report.json) · [不可见材质](runs/coastal-fixture-loop/rounds/r02/attempt-0/validation/report.json) · [恢复测试](tests/integration/test_failure_recovery.py)|
|T7|庭园四个离线 cell 使用同一 r00 和固定编辑响应，全部完成。真实渔村 pilot 的四个预注册 cell 都保留在分母中，正式评分缺失|[离线报告](runs/eval-offline/evaluation/report.md) · [真实试点报告](runs/eval-pilot/evaluation/report.md) · [独立 A/A 第二次评分](runs/aa-coastal/workspace/judge/r00/score.json)|

庭园 r00 得分 0.4806。四个离线臂的末态源码相同，两份独立裁判记录在各臂重放的均分为 0.6427。渔村 r00 独立重复得分为 0.6350 和 0.6108，A/A 差为 0.0242。渔村离线细化增加了 120 个窗框三角面，占全场 0.70%。后续木材处理使近景三个视角的 2821、2445 和 1728 个目标像素发生变化。末态一次独立评分为 0.6106。以上评分均低于 Scene v2 的 0.70 通过线。数据支持本地修改和工程重放；真实参考带来的增益仍待检验。

共享粗模由本次 Codex 主会话直接编写，未记录主会话精确子型号。独立 CLI 已验证的账号路径使用 Codex CLI 0.155.1、gpt-6-astra 和 ChatGPT 登录。渔村查询采用 medium 推理强度，日志记录 17,771 个输入 token 和 573 个输出 token。离线编辑使用固定响应，真实图片服务费用和 Solar 推理时间均为零。账户内 Codex 调用的货币成本未获供应商回执。

## 安装与快速重放

当前机器已包含运行环境和两个锁定的 checkout。以下命令只用已记录数据重新汇总。

```bash
cd /data5/ddong/CoWorld
source .venv/bin/activate
coworld eval report --run eval-offline --from-records
```

在新机器上使用 Python 3.13、Node 24、Git、ffmpeg 和 ffprobe。上游仓库应放在配置指定的路径。历史提交必须在 Git 对象库中。首次安装需要网络。

```bash
mkdir -p vendor
git clone https://github.com/gaoypeng/3dcodeverse.git vendor/3dcodeverse
git -C vendor/3dcodeverse checkout --detach 55d00d059d6d57a71eae9b73eccb910e773d6166
git -C vendor/3dcodeverse fetch origin tag v0.0.1
git clone https://github.com/Enderfga/SolarRenderer.git vendor/SolarRenderer
git -C vendor/SolarRenderer checkout --detach fa8e6f18695552c9d9a999996b7d44db2cf11d69
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
(cd vendor/3dcodeverse && bash harness/setup.sh --python "$VIRTUAL_ENV/bin/python" --extras '' --no-doctor)
export C3D_PYTHON="$VIRTUAL_ENV/bin/python"
coworld doctor --write runs/preflight.json
coworld cases verify --catalog configs/cases.yaml
python -m pytest -q -m 'not live'
```

重建共享粗模、采集和重放编辑时，给新运行选择独立名字。已完成的运行可用 `--resume` 验证 head 并返回结果。基线 fixture 先核对 init 生成的原题和约束，再恢复冻结的原始时间戳，保证 spec、plan 和源码哈希一致。

```bash
coworld baseline --case scn_easy_japanese_garden --run garden-replay --judge loop
coworld baseline --case scn_med_coastal_village --run harbour-replay --judge loop
coworld capture --run harbour-replay --revision head --profile solar-landscape
coworld loop --from-run garden-replay --run garden-replay-both --arm both --backend fixture
coworld loop --run garden-replay-both --resume --backend fixture
coworld reference --from-run harbour-replay --run harbour-stage --mode both --backend fixture
coworld patch --run harbour-stage --from latest-reference --stage-only --backend fixture
coworld validate --run harbour-stage --candidate latest
coworld eval run --experiment configs/experiment.yaml --stage offline --run eval-replay
```

## 真实运行

`--live` 允许编排器调用外部服务。图片编辑使用配置中的 HTTPS endpoint 和 auth_env。OpenAI profile 当前支持将已解码的图像作为外观参考，供应商返回的尺寸与 Solar 横向首帧不同；首帧只有在画幅和目标轮廓校验通过时可用。实际使用的输入哈希、采样帧与计费不确定状态都在引用记录中。未知计费超时会保留预留，在核对供应商记录前停止自动重发。

Solar 部署使用 `COWORLD_SOLAR_PYTHON`、`COWORLD_H3`、`COWORLD_SOLAR_WEIGHTS` 和 `COWORLD_WEIGHT_MANIFEST`。清单包含固定的 `h3_revision`、`solar_revision`、部署方核对的 `deployment_license_verified` 和路径到 SHA256 的 `files`。锁定 runner 把 BF16 Transformer 整体放到一张卡上，仅这些权重约 61.73 GiB。本机已有 H3 目录和 Torch、diffusers、flash-attn 环境，每张 4090 总显存约 24 GiB，现有目录也缺少经校验的非流式 LoRA 组合。依赖 revision 和上游权重哈希见[锁文件](configs/upstreams.lock.yaml)，运行机信息见[部署记录](runs/probes/solar-deployment.json)。

本次默认对外付费金额和 Solar GPU 秒数均设为零。实际服务、部署许可和运行配额确认后，在独立配置中设置金额、时间、token、模型调用和 GPU 上限。使用同一个配置执行官方样例、真实图像和视频 smoke，满足 T1/T3/T4 进入条件后运行四臂 pilot。扩展阶段的 24 个 cell 尚未执行。

```bash
coworld --config configs/mvp.yaml reference --from-run coastal-base --run live-image-test --mode image --backend image-api --live
coworld --config configs/mvp.yaml reference --from-run coastal-base --run live-video-test --mode video --backend solar --live
coworld --config configs/mvp.yaml loop --from-run coastal-base --run live-joint-test --arm both --backend live-stack --live
coworld --config configs/mvp.yaml eval run --experiment configs/experiment.yaml --stage pilot --run new-pilot --live
```

每个 cell 的计时、快照、评分、必选项、参考和失败详情保存在 `evaluation/cells.jsonl`。每次构建、候选源码差异、关键帧及验证报告都在对应的 `rounds/rNN/attempt-N` 下。采集采用列优先矩阵、局部 −Z 视线、左上角图像原点，深度为相机空间的正向距离，单位为毫米，零表示无效。实例 ID 的 RGB 小端编码对应注册表的 `instance_id`。技术门禁和独立裁判总分分别保存在 `artifacts/gates.json` 与 `judge/rNN/score.json`。

本机通过的离线测试和两项 live 尝试的原始输出分别保存在[离线日志](runs/probes/pytest-release.log)和[live 日志](runs/probes/pytest-live.log)。上游历史题目出处和原始许可证在 [fixtures](tests/fixtures/upstream/) 中。Python 测试环境的精确依赖版本保存在[环境锁](configs/python313.lock.txt)。

## 历史 V3 Prompt 入口

`generate --v3` 保存原文、原文定位的 SceneIntent、带假设的 ScenePlan、候选与验证交接、调用日志、快照和原生交付清单。配置与输入哈希在恢复时核对；未知状态的模型调用保留现场，不自动重发。Three.js 交付在独立副本重新构建之后发布；技术门禁通过不代表语义要求通过，未验项目在清单中保留。

```bash
.venv/bin/coworld --config configs/prompt-scene.yaml generate --v3 --prompt '你的场景及用途' --run my-scene --prepare-only
.venv/bin/coworld --config configs/prompt-scene.yaml generate --v3 --run my-scene --resume --live
```

已使用 Codex CLI 0.174.0 调用指定的 `gpt-6.2-astra / high`。自拟山城的模型源码经接口和注册表修复后通过原生构建、采集和独立重开。FLUX 与 Wan VACE 分别产出真实图像和视频，独立候选将 FLUX 图与 VACE 关键帧交给源码编辑调用。正式运河题对照尚未启动。Blender 目前验证分区粗模 `.blend` 保存、重开与尺寸。庭园 fixture 用于编排回归。

生成保留的各个粗模候选带有独立的原生多机位证据。`review-blockout` 可为指定候选发起两次同证据的独立视觉评审，保留分歧及证据不足的问题。尺度测量、时序和原生重开等要求仍需对应的证据。验收后的候选可通过 `refine-region` 进入隔离区域修改。

粗模尚有争议时，可以对两份评审各用同一个 `--trial-criterion` 和区域执行隔离试做。每次试做走原有区域与共享资源检查，同一计划和疑点使用同一个试做对照标识。

```bash
.venv/bin/coworld --config configs/prompt-scene.yaml review-blockout --from-run my-scene --run my-review --live
.venv/bin/coworld --config configs/prompt-scene.yaml refine-region --from-run my-scene --review runs/my-review/review.json --target my-region --run my-region-trial --live
```

[当前状态与恢复说明](docs/PROMPT-TO-SCENE-STATUS.md) · [未冻结的正式协议草案](configs/prompt-scene-comparison.draft.yaml)
