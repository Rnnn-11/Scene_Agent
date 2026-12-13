# 小米服务器上的官方运河小镇对照

一组预实验包含两次从空工作区开始的独立生成。两侧使用 Mify 的 `nxai/gpt-6.2-astra / high` 建模，用同一评分器和采样规则做盲评。正式验收需要三组配对结果。

## 源码和运行环境

在获准的项目目录中检出 Scene_Agent 实验分支。该分支的 `CoWorld/` 导入了提交 `8a081de`。准备两个固定的 3DCodeVerse 工作区。

```bash
git clone -b xiaomi/official-canal-pair https://github.com/Rnnn-11/Scene_Agent.git
cd Scene_Agent
mkdir -p CoWorld/vendor
git clone --no-checkout https://github.com/gaoypeng/3dcodeverse.git CoWorld/vendor/3dcodeverse
git -C CoWorld/vendor/3dcodeverse checkout --detach 55d00d059d6d57a71eae9b73eccb910e773d6166
git -C CoWorld/vendor/3dcodeverse worktree add --detach "$PWD/CoWorld/vendor/3dcodeverse-native" 42677226a856f645304439f7f28a0529cfa028f5
```

CoWorld 需要 Python 3.13。为其安装项目依赖，并为两份 3DCodeVerse 准备与各自锁文件匹配的 Node 依赖、本机 Chrome 和 3DCodeVerse Python 依赖。优先复用小米服务器已有的运行环境或内网依赖来源。把每份 `node_modules` 装在对应的 `harness/runtime_js` 内，渲染服务器只从该目录内读取模块。

## 在小米服务器验通 API

以下两条路径按服务器实际安装位置设置。把密钥留在服务器已有的私有凭证文件中，Git 提交只包含源码和启动配置。

```bash
export MIFY_CODEX_BIN=/absolute/path/to/installed/codex
export C3D_PYTHON=/absolute/path/to/installed/3dcodeverse/python
export MIFY_RESPONSES_BASE_URL=http://model.mify.ai.srv/v1
export XM_API_KEY="$(cat /absolute/path/to/private/api_key.txt)"
export CANAL_TOOLS="$PWD/experiments/official-canal"
export PATH="$CANAL_TOOLS/bin:$PATH"
cd CoWorld
codex --version
codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check \
  -s read-only --disable shell_tool -m nxai/gpt-6.2-astra \
  -c 'model_reasoning_effort="high"' 'Reply with exactly OK.'
```

看到成功的 `turn.completed` 后，检查本机 Chrome 能生成截图，并验证该网关的模型调用能接收图片和使用建模工具。文本连通测试只覆盖 API 路由、认证和文本生成。

## 启动一组

```bash
RUN=official-canal-xiaomi-01
.venv/bin/python "$CANAL_TOOLS/prepare.py" --run "$RUN" \
  --native vendor/3dcodeverse-native --native-python "$C3D_PYTHON"
PROTOCOL="runs/$RUN/frozen.json"
.venv/bin/python -m coworld.cli run-prompt-comparison --run "$RUN" --protocol "$PROTOCOL" --group 1 --side coworld
.venv/bin/python -m coworld.cli run-prompt-comparison --run "$RUN" --protocol "$PROTOCOL" --group 1 --side native
.venv/bin/python -m coworld.cli report-prompt-comparison --run "$RUN" --protocol "$PROTOCOL"
```

默认配置用 Mify 完成规划、建模和视觉评分，场景与渲染在本机运行。

原题由固定上游版本读取，准备脚本会校验内容哈希和全部 12 项验收要求，并记录 Scene_Agent 提交和其中的 CoWorld 源码树。CoWorld 的历史补评分数仅保留在旧运行记录。新结果保存在 `CoWorld/runs/<run>/comparison-report.json`，每侧的候选、验证、评分和调用原始记录位于同一运行目录。

## 启用 FLUX 与 Wan

仓库包含 FLUX.2-klein-4B 的 Diffusers 工作脚本，以及 Wan2.1-VACE-1.3B 使用的 Wan 上游源码。两套锁定权重共约 33 GiB，放在小米服务器批准的本地或共享权重目录。权重根目录下保留 `flux2-klein-4b/` 和 `wan21-vace-1.3b/` 两个文件夹。用现有兼容 CUDA Python，或在独立 Python 3.11 环境中从内网 wheel 仓库安装 [媒体依赖](requirements-media.txt)。Wan 还需要 `ffmpeg` 和 `ffprobe`。

从 `CoWorld/` 冻结新的一组，确保 `CANAL_TOOLS`、`C3D_PYTHON` 和 Mify 的环境变量已经设置。

```bash
RUN=official-canal-xiaomi-media-01
.venv/bin/python "$CANAL_TOOLS/prepare.py" --run "$RUN" \
  --native vendor/3dcodeverse-native --native-python "$C3D_PYTHON" \
  --local-media --media-python /actual/path/to/cuda-python \
  --media-weights /actual/path/to/weights
```

如果 Wan 的部分 Python 包安装在独立目录，追加 `--wan-dependencies /actual/path/to/packages`。冻结时会校验两份权重清单中的每个文件、Wan 源码哈希和两个工作脚本的依赖导入。冻结成功后，使用上一节的两条运行命令和汇总命令，并令 `PROTOCOL="runs/$RUN/frozen.json"`。

## 恢复期间检查 Chrome

在 `CoWorld/` 下设置庭园测试使用的 `C3D_RUNTIME_JS` 和 `C3D_PYTHON`。单独运行
`bash ../experiments/official-canal/recover.sh --browser-check` 可检查浏览器启动、WebGL2 绘制和像素读回，无需模型凭据，也不读写实验状态。

`recover.sh --live` 会先执行同一检查。出现 `BROWSER CHECK OK` 后才进入恢复流程。若 Puppeteer 缓存在 `/mnt/` 下且使用默认的 Linux Chrome 安装结构，脚本会将选定版本和可用的依赖库临时复制到本机 `/tmp`，退出时清理这份副本。已指定的 `PUPPETEER_EXECUTABLE_PATH` 优先，脚本不会替换它。

恢复时，CoWorld 采集和轨迹记录的 Chrome 启动等待默认为 120 秒。可通过 `COWORLD_CHROME_TIMEOUT_MS` 调整，取值范围为 1 到 180000 毫秒。原生上游的超时参数、评分条件和模型预算保持原值。

## 小米原生修复调用失败后的诊断

在 CoWorld 目录下使用原实验的 C3D_PYTHON、C3D_RUNTIME_JS 和 Mify 环境。运行
`bash ../experiments/official-canal/recover.sh --native-check`
检查本次 180 分钟实验的原生修复进程能否获得凭据，并输出 build.done 记录。该检查不调用模型，不测试网关余额或服务连通性。

原生 benchmark/results.json 写出后，若原日志中确有 XM_API_KEY 导致的修复失败，
`bash ../experiments/official-canal/recover.sh --native-repair --live`
会在 runs/canal-native180-repair-20261213-001750 下单独保存已组装源码、运行原生构建与修复、重开并独立评价。修复次数不超过凭据失败次数、原始修复预算和 3 次三者的最小值。构建和静态检查已通过时跳过编辑。独立评价最多调用一次。已有诊断目录会阻止重复执行。结果仅用于诊断，不替换原实验的提交或分数。

新冻结的 Mify 原生运行会验证适配器哈希和网关地址。已运行或从旧提交启动的进程保持原有行为。原生生成、修复与渲染仍使用各自的环境变量过滤规则，只有经核对的模型适配器获得 Mify 凭据。

## 从空目录重新运行小米 180 分钟原生诊断

在 CoWorld 目录沿用上一次修复的 Python、浏览器和 Mify 环境。可先用
`bash ../experiments/official-canal/recover.sh --native-clean`
核对原题、冻结文件、原生版本和凭据传递。预检仅使用本机程序，不向网关发送请求。

执行 `bash ../experiments/official-canal/recover.sh --native-clean --live` 会进行浏览器和上述预检，然后调用模型。
入口从 `runs/canal-native180-20261213-001750` 读取原协议，在 8539e34 的基础上仅替换 5fbd670 的两份传输适配代码。
3DCodeVerse 从空工作区生成一次运河小镇，原生预算为 180 分钟、最多两轮，随后独立评分。
该命令不重跑 CoWorld。并行运行旧任务可能触发网关限流。

结果位于 `runs/canal-native180-clean-01/diagnostic.json`。完整日志见同目录的
`group-01/native/engine/native.log`。目标目录存在时拒绝再次启动，保留所有历史记录。
本次只运行单侧，因此配对报告仍显示 incomplete，不能据此声明通过三组验收。
