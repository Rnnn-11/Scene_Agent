# SolarRenderer 单卡验证

在 Scene_Agent 根目录运行。需要已配置的 `C3D_PYTHON`、`BLENDER_BIN`、`H3_PYTHON`、`H3_WEIGHTS` 和 `SOLAR_DIR`，以及 ffmpeg、ffprobe 和 nvidia-smi。检查使用本地 Blender、H3 和普通版两套 LoRA，不调用 Mify。运行目录应与正式实验分开。

```bash
source /tmp/coworld-env.sh
cd "$REPO"
export SOLAR_DIR="$VLM/solarrenderer"
export RUN="$REPO/CoWorld/runs/solar-fresh-01"
"$H3_PYTHON" -c 'import av, torch, accelerate, diffusers, safetensors, imageio'
"$C3D_PYTHON" -u experiments/v5-xiaomi/check_solar.py --out "$RUN"
```

只验证 Blender 时加 `--blender-only`。已有轨迹且哈希匹配时，可加 `--reuse-structure` 跳过渲染。默认无首帧，`--first /path/to/anchor.png` 可验证带首帧的编码。此测试不生成 Qwen 首帧。正式 E3 由流水线提供已采纳的图像。正式 E2 不传首帧。

```bash
tail -F "$RUN/video/video-backend.log"
```

完整执行会在 `video/` 下写出 `member.safetensors`、`latent.safetensors`、`render.mp4`、`solar-stages.json` 和 `video-receipt.json`。重试时使用同一目录和相同参数。每次解码重新产生视频，只有输入和中间产物校验通过的编码与采样阶段可以复用。模型目录按文件名、大小和修改时间检测变更，避免全量读取权重。更换模型时建议使用新目录。

单卡采用 6 层 CPU 卸载、1024 行前馈分块和分进程 VAE 解码。GPU 0 启动前至少需 80000 MiB 空闲显存。小米 cgroup v1 的启动和运行检查统一使用 190 GiB 总内存上限（含文件缓存）。达到上限时拒绝启动或终止本阶段。Working、RSS 和 Pressure 仅供观察。编码启动前总占用超过 95 GiB 时会对尚未使用的 transformer_ref 文件请求回收缓存。保护为轮询，无法保证拦截瞬时峰值。仅对已用完的权重文件请求回收页缓存，不清全局缓存，不复制权重到内存盘。共享存储可能忽略回收请求。

保留 `solar_split.py --member ... --blocks 6 --ff-chunk 1024` 和 `--decode ...` 用于单独诊断，它们不提供从新输入开始的完整实验记录。

## 一次运行剩余离线验收

在仓库根目录运行 `bash experiments/v5-xiaomi/remaining.sh start`。用同一入口的 `status` 查看汇总，`watch` 跟踪日志。重复执行 start 会校验并复用通过的文件。默认目录为 `CoWorld/runs/solar-fresh-01`，可用 `COWORLD_CHECK_RUN` 指定另一个测试目录。程序会先读取已有 Blender 轨迹，缺失时才执行预检和渲染。不会发起 Mify 调用、安装软件或制作镜像。

GPU 任务串行。Solar E2 不使用首帧，E3 使用从轨迹第一帧经 Qwen 四步编辑生成的锚点。FLUX 使用 512×512 四步冒烟测试。DA3 验证非恒定有限深度，SAM2 验证中心点分割。两个辅助模型默认尝试 H3 环境，可用 DA3_PYTHON、SAM2_PYTHON 和 DA3_WEIGHTS、SAM2_WEIGHTS 指定本地环境及模型目录。原生 SAM2 另支持 SAM2_CHECKPOINT 和 SAM2_CONFIG。WorldRender 与 LTX 只检查本地环境和权重，成功标为 env_only。日志位于验收目录下的 acceptance/，Solar E2 日志仍在 video/。

普通错误继续后续独立检查，缺少 Qwen 锚点时跳过 E3。显存不足、内存超限或保护程序触发时停止队列。查看 summary.json 与分项日志后可再次 start。不要同时开启另一份独立推理。

## 启动 E2 视频引导实验

在装好 H3 和 Blender 的小米开发机上执行。E2 的视觉引导只用 SolarRenderer，输入为结构视频和文本，不启动 Qwen 图像编辑，也不传首帧。实验的规划、精修和评审仍使用 Mify。下面的命令复用已有实验在引导前导出的中性 S3 白模。启动器会核对案例、提示词、中性标记和文件哈希。新实验另存目录，原实验保留。独立重新规划时可省略 `--baseline-run`。

```bash
if [ -r /tmp/coworld-env.sh ]; then source /tmp/coworld-env.sh; fi
cd /mnt/images-ks3-hd/workspace/chenkaijin/Scene_Agent
export C3D_PYTHON="${C3D_PYTHON:-$PWD/CoWorld/.venv/bin/python}"
export H3_PYTHON="${H3_PYTHON:-/tmp/h3-env/bin/python}"
export RUN=v531-canal-e2-r01
bash experiments/v5-xiaomi/run.sh start --run "$RUN" --arm E2 --baseline-run v531-canal-q3-r01
bash experiments/v5-xiaomi/run.sh watch --run "$RUN"
```

只做离线预检时把 `start` 换成 `check`。中断后使用 `bash experiments/v5-xiaomi/run.sh resume --run "$RUN"`，沿用冻结的基线配置。每次启动或恢复都需提供相同的 H3 环境和权重路径。预检会检查 Python 依赖、LoRA、模型索引、CUDA 和 GPU 0 空闲显存。正式推理在预检之后进行。

首段视频位于 `CoWorld/runs/$RUN/reference/global-anchor-video/video/render.mp4`，旁边有 `video-backend.log` 和 `video-receipt.json`。后续片段位于 `optimization/` 下各次请求的目录。视频用于指导三维场景精修，最终交付文件为 `deliverable/scene.blend`。

## 启动 E3 图像与视频联合引导实验

在已配置 H3 的 Solar 开发机上执行。E3 使用 Qwen-Image-Edit 生成参考图，SolarRenderer 使用已通过准入的锚图和 Blender 结构视频。两者在 GPU 0 上串行运行。无需 WorldRender。启动前需至少有 80000 MiB 可用显存。

```bash
source /tmp/coworld-env.sh
cd /mnt/images-ks3-hd/workspace/chenkaijin/Scene_Agent
export C3D_PYTHON="${C3D_PYTHON:-$PWD/CoWorld/.venv/bin/python}"
export RUN=v531-canal-e3-p2-r01
bash experiments/v5-xiaomi/run.sh start --run "$RUN" --arm E3 &&
bash experiments/v5-xiaomi/run.sh watch --run "$RUN"
```

启动器先检查两个后端、模型路径、CUDA 和 Blender。只做离线预检时执行 `bash experiments/v5-xiaomi/run.sh check --run "$RUN" --arm E3`。Qwen 优先使用 `QWEN_PYTHON`，其次尝试 `/tmp/coworld-media/bin/python`，该文件不可执行时使用 H3 的解释器。模型目录可用 `QWEN_WEIGHTS` 指定。恢复时使用 `bash experiments/v5-xiaomi/run.sh resume --run "$RUN"`，沿用原有 Qwen 配置，并确保同一套 H3 环境仍可用。

以上命令从头规划。做配对比较时，在 start 或 check 命令中加 `--baseline-run 既有运行名`，各组使用同一份已验证的中性 S3 白模。独立运行的分数不能直接用于计算配对增益。
