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
入口读取 `runs/canal-native180-20261213-001750` 的原始协议，以 8539e34 为基础，从当前提交提取凭据适配、串行队列和取证代码。实际文件哈希、版本和采样规则保存在新运行的 frozen.json。原生预算为 180 分钟、最多两轮，随后独立评分。结果位于 `runs/canal-native180-clean-01/diagnostic.json`，建模日志位于同目录的 `group-01/native/engine/native.log`。

### 串行运行和补充证据

在 CoWorld 目录按当前状态选一条命令。所有带 --live 的命令均可能产生模型费用。

| 运行状态 | 命令 |
| --- | --- |
| 尚未启动新原生组，串行完成生成、终评和 CoWorld 补评 | `bash ../experiments/official-canal/recover.sh --native-clean --pair --live` |
| 已有完成的 clean-01，仅做配对评审 | `bash ../experiments/official-canal/recover.sh --evidence-pair --live` |
| 只对已修复的旧 180 分钟副本和 CoWorld 补评 | `bash ../experiments/official-canal/recover.sh --evidence-repair --live` |

配对时 CoWorld 使用已选定的 4a8daeb6 快照。若 clean-01 已按相同协议取得终评，核验附件后直接复用该分数。否则按同一新版规则每侧最多调用一次独立评委。新结果保存到对应原生目录名加 `-evidence-v2/diagnostic.json`，列出 12 项验收结果和未四舍五入的分差。单侧生成目录中的 comparison-report.json 仍为 incomplete。原始结果不覆盖，已有目标目录会阻止重复启动。全部对照均为诊断用途。

新命令会等待原 followup 和 repair 的运行锁。布局请求在子进程超时计时前排队。串行入口在同一主机、同一用户的 /tmp 中加锁，每次只放行一个 Codex 会话，两次启动至少间隔 5 秒。原生 ChatModel 报 429 时冷却 60 秒，不额外重放请求。仍受上游总时间预算和共享网关限额影响。其他容器、旧版入口和 CLI 内部请求不受该会话锁控制。

两侧均保留原图和 0–1.5 秒、60 Hz 的相机测试。近裁剪面另测 3×3 射线。新增河道俯视、两岸各四段、桥洞固定机位八个时刻（0 至 6 秒）。辅助镜头只用于检查内容和船的运动，相机和构图仍看原始镜头。按 Z 轴河道、接近零水位取景，计划包围盒仅指引用途。船体名称可能漏检，向上射线可能碰到其他几何体，离散采样也不能保证连续无穿模。缺证时保留未验证结果。每侧 timing/evidence.json 保存图片顺序、源文件哈希、轨迹摘要与附件清单。

### 恢复 clean-01 的独立评分超时

在 CoWorld 目录使用原来的 C3D_PYTHON、C3D_RUNTIME_JS 和 Mify 环境。适用于 3c3a7e4 的 clean-01 已选版、重开成功，且独立评委在写出终分前出现 TimeoutExpired 的情况。

```bash
bash ../experiments/official-canal/recover.sh --resume-judge
bash ../experiments/official-canal/recover.sh --resume-judge --live
```

第一条只预检。第二条也会先核对原始协议、源码、提示词与各张图片的哈希。若原生评委已经输出答案，先用锁定的原生评分器处理该答案。否则原样提交已归档的评审包一次，再为已选定的 CoWorld 快照采集同协议证据、独立评审一次。两侧串行，新增调用的等待上限为每次 1200 秒。超时请求可能已计费，服务端计费信息未取得。已有有效评分会复用，新的未决调用不会静默重试。

诊断结果写入 `runs/canal-native180-clean-01-judge-resume/diagnostic.json`。原始记录和内部选版均保留。此流程不会重新生成场景或重评原生 R01。

### 并排查看 clean-01 两个独立终评版

在小米服务器的 `Scene_Agent/CoWorld` 目录运行，使用原实验 Python 环境和 Three.js 依赖。

```bash
"$C3D_PYTHON" -u ../experiments/official-canal/preview_pair.py --serve 35144
```

程序读取 `runs/canal-native180-clean-01-judge-resume`，核对两侧的评分文件、时序证据和场景源码哈希，在新的 `runs/canal-html-*` 目录中生成文件。省略 `--serve 35144` 即可仅导出。无需调用模型。

通过 VS Code 端口代理访问 `/proxy/35144/index.html`。两个单独的文件 `coworld.html` 和 `native.html` 都能下载后直接在支持 WebGL2 和 import maps 的现代浏览器中打开。离线对比时请将三个 HTML 文件放在同一目录。文件包含场景代码和资源，请按项目权限保管。

初始画面暂停在第 0 秒。可以播放、拖动时间条、切换原相机和自由观察。后排与俯视镜头根据各自布局估算，软件渲染时关闭阴影以减少等待。预览镜头与画质调整均不参与终评。

旧版 `native.html` 若提示 `Failed to construct 'URL': Invalid URL`，更新仓库后用上方命令重新导出。新文件包含招牌模块需要的 Three.js 字体和许可，浏览器离线解析字体与着色器的相对路径。旧文件保持原样，请打开新目录中的文件。

### 续跑已交付但在原生 Judge 的 git add 阶段中断的 v3 诊断

在 CoWorld 目录运行。默认读取 canal-v3-diag-20261214-175426 及本机已生成的 /tmp/coworld-judge.LFfvJB6K。其他工作区可传 --run 和 --local（包含 workspace 和 judge-retry.json 的目录）。可显式设置 C3D_PYTHON、C3D_RUNTIME_JS、PUPPETEER_EXECUTABLE_PATH 和已有 Mify 环境。缺少缓存时使用原生 Judge 在临时副本重新打包，需有可用的本机浏览器环境。

```bash
bash ../experiments/official-canal/recover.sh --continue-v3 --max-calls 60 --live
```

移除 --live 可离线校验、归档评分材料和锁定续跑预算。初次执行会生成 continuation.json。每次恢复使用同一命令。仍有未决的模型请求时，先核实调用回执，不自动重复计费。共享账本累计限制 60 次，包含历史和未确定调用，最多用 59 次做选版与优化，剩余一次供单独终评。原配置和原评分失败日志保留。评估调用超时改为 1200 秒。整场修复、主动检查和候选取舍沿用原配置，可能提前停止。

检查 completion/optimization.json、completion/delivery.json 与 diagnostic-final/report.json。首次评分、选版分和新工作区的独立终评分开报告。保留该次诊断原有的四帧时序协议。这次恢复不启动 Native，不进入正式三组统计。
