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

单卡采用 6 层 CPU 卸载、1024 行前馈分块和分进程 VAE 解码。GPU 0 启动前至少需 80000 MiB 空闲显存。针对小米 cgroup v1，监控总内存 175 GiB、扣除估算的干净文件缓存后的占用 125 GiB、RSS 55 GiB，启动门槛分别为 170、120、48 GiB。Working 保留用于观察，Pressure 用于保护。缓存估算排除共享内存、脏页和回写页。编码启动前总占用超过 95 GiB 时会对尚未使用的 transformer_ref 文件请求回收缓存。保护为轮询，无法保证拦截瞬时峰值。仅对已用完的权重文件请求回收页缓存，不清全局缓存，不复制权重到内存盘。共享存储可能忽略回收请求。

保留 `solar_split.py --member ... --blocks 6 --ff-chunk 1024` 和 `--decode ...` 用于单独诊断，它们不提供从新输入开始的完整实验记录。
