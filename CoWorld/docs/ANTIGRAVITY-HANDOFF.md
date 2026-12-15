# CoWorld V4 分层生成交接给 Antigravity

更新于 2026-12-15，上海时间。当前任务是让远处住宅、背街和后排建筑也能被建模、检查和修复。先在官方运河小镇跑 **一组** 对照，确认流程可靠，再考虑三组正式实验。

## 接手先看

- 开发仓库在 `/data5/ddong/Scene_Agent`，工作目录是其下的 `CoWorld/`。原始项目 `/data5/ddong/CoWorld` 保留历史实验和工具环境。两者是不同的 Git 仓库。
- 本地分支 `feat/coworld-4-specialists`，实现提交 `3e96b64238ba6326fef4e19ac46aeb04652f4106`，基于 `feat/coworld-4` 的 `d50dd95`。本次新分支未推送、未合并。小米服务器拉旧 V4 分支拿不到新功能。推送新分支和发起新付费实验要分别获得用户授权。
- 先读仓库根目录的 `AGENTS.md` 和 [V4 方案](HARNESS-V4.md)。根目录保留了一份未跟踪的 `AGENTS.md`。它会影响冻结脚本的干净工作树检查。用独立 Git worktree 预检，不清理原工作区。
- 只用服务端现有私有凭据配置。不要把密钥、历史聊天中的令牌、模型权重、实验目录或本机临时路径配置提交到 Git。不要修改 vendor、重置工作区、删除历史结果或用旧目录启动新实验。

```bash
cd /data5/ddong/Scene_Agent/CoWorld
git status --short --branch
git log -3 --oneline
git diff --stat d50dd95..HEAD
export PATH="$HOME/.nvm/versions/node/v24.22.2/bin:/data5/ddong/CoWorld/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src"
python -c 'import coworld, sys; print(sys.executable, coworld.__file__)'
python -m coworld.cli generate --help
```

确认导入的是 `Scene_Agent/CoWorld/src/coworld`。下文除小米操作外，命令都在这个 CoWorld 目录运行。

## 当前实现

通过 `generate --v4 --specialists` 启用。旧 V4 保留原入口。各角色复用同一个 Codex 适配器、调用账本和串行队列。它们按任务接收不同的提示词、结构化输入和参考图。没有五个独立常驻服务。

| 顺序 | 实际行为 | 关键文件与记录 |
|---|---|---|
| 1 | 意图、全局计划、参考准入、导演任务树。参考素材按区域与用途过滤 | `generation.py`、`world/scheduler.py`、`world/media.py` |
| 2 | 区域角色调整本区 XZ 和朝向，可补充 SDK 构件与逻辑组，保护区域归属。按顺序锁定已处理区域 | `world/specialists.py`、`world/tasks/district-*/` |
| 3 | 检查区域原点、旋转住宅轮廓和住宅体块重叠。允许共墙。导出米制、Y 向上的独立白模 | `world/massing.py`、`world/whitebox/{scene.obj,review.json}` |
| 4 | 环境角色决定主光、半球光和地景要求。建筑按区域每批最多 12 栋，选择配色、百叶窗或花箱。资产和动画分别生成独立模块 | `world/specialists.json`、`world/queue.json`、`runtime/world/specialists.js` |
| 5 | 原生组装、五项门禁、快照、粗模评审、整场修复。核对挂载后的对象 ID、区域和编辑路径 | `world/compiler.py`、`scene_completion.py`、`blockout-evidence.json` |
| 6 | 按区域和层轮换，优先补拍缺少构件证据的可达建筑。双对象修复需要同区、同父、双方互相指认且各有两张支持图 | `world/active.py`、`coverage_repair.py`、`completion/active-*/` |
| 7 | 同机位对比、整场复验、选版、重开、按最终源码汇总证据、独立评分 | `world/atlas.py`、`world/quality.py`、`world/pipeline.py`、`comparison_run.py` |

表中 Python 路径相对 `src/coworld/`，运行记录相对生成目录。对照时生成目录为 `runs/<run>/group-01/coworld/engine/`。单独生成时为 `runs/<run>/`。角色输出校验失败最多补两次，仍受账本约束。网络故障和调用状态未知不能当成普通格式错误重试。

### 白模和质量图的边界

白模是构件包围体，能检查规划的建筑体量。完整原生场景仍须另做视觉粗模评审。白模没有验证通行、桥下净空、船只轨迹和复杂资产形状。环境中的地形、天空、反射仍由组装调用实现。动画回调存在也不能证明船已过桥。

`coverage/<revision>/delivery-atlas.json` 记录对象可见性。对象须在至少两个视角各占 512 像素，其中一个对准本区。相邻的 `quality.json` 记录建筑四面和屋顶的实例掩码、缺失视角、局部评审和区域汇总。构件阈值是单视角 64 像素。遮挡、缺图或没有对应版本的评审时保留 `unverified`。内部分数不得进入盲评包。

## 已保留的本机证据

本机目录为 `/data5/ddong/Scene_Agent/CoWorld/runs/specialists-fixture-3W0Qn3t2/`。这些文件由 Git 忽略，适合直接检查，不能作为正式运河结果。模型决策与评审回复为测试输入，Three.js 渲染、掩码、文件校验和 Blender 重开实际执行。

| 文件 | 可以核查的内容 |
|---|---|
| `streets/world/whitebox/scene.obj`、`whitebox-reopen.log` | Blender 导入 6 个独立体块，每个 8 个顶点、6 个面 |
| `streets/inspection.html`、`streets/coverage/*/quality.json` | 浏览器加载了 33 张图。双排六栋住宅各有后立面、屋顶证据。未调用视觉评分，质量值保留未知 |
| `garden.html`、`blender/scene.blend`、`blender/manifest.json` | 浏览器加载了 13 张图。庭园重开，244 个网格、18,912 个多边形、2 台相机 |
| `scope.json`、`comparison.json`、`decision.json` | 两棵树共同修改，无越权。模拟评审平局，保留父版 |
| `regression.log` | 本次 106 项通过，涵盖单元与指定集成测试，耗时 262.49 秒 |

还可查看旧版对照 `runs/v4-fixture-1nWEIEMK/comparison.html`。它比较原 V3 与 V4，未包含当前分支。不要把不同机位的两张截图当作配对增益。

### 离线复验

以下是验证过的开发机命令。单元和指定集成测试共 106 项通过。额外的实验脚本测试 12 项通过，Native 凭据与串行测试 5 项通过。三组分别见 `regression.log`、`experiment-scripts-native.log`、`native-auth-unittest.log`。目录中早期失败日志记录了测试环境路径问题。实验脚本要能导入同目录模块，Native 虚拟环境直接用 unittest。

```bash
export TMPDIR="$(mktemp -d /tmp/coworld-regression.XXXXXXXX)"
export C3D_CACHE_DIR="$TMPDIR/cache" XDG_CONFIG_HOME="$TMPDIR/config" XDG_CACHE_HOME="$TMPDIR/xdg"
export C3D_BROWSER_REUSE=off C3D_RENDER_GPU=off COWORLD_CHROME_TIMEOUT_MS=120000
export PUPPETEER_EXECUTABLE_PATH="$(command -v google-chrome)"
unset C3D_PYTHON
node --input-type=module --check < runtime/world/specialists.js
python -m pytest -q --import-mode=importlib -m 'not live' tests/unit \
  tests/integration/test_specialist_streets.py tests/integration/test_world3.py \
  tests/integration/test_v4_streets.py tests/integration/test_coverage_repair.py

NATIVE=/data5/ddong/CoWorld/runs/official-canal-pair-01/native-upstream/harness
PYTHONPATH="$PWD/src:$PWD/../experiments/official-canal" \
  C3D_RUNTIME_JS="$NATIVE/runtime_js" \
  CANAL_TEST_LIB="$NATIVE/codeverse3d/languages/scene_threejs/starter/src/lib" \
  python -m pytest -q --import-mode=importlib \
  ../experiments/official-canal/{test_continue_v3,test_preview_pair,test_resume_judge}.py
PYTHONPATH="$NATIVE" /data5/ddong/CoWorld/vendor/3dcodeverse-paper/.venv/bin/python \
  ../experiments/official-canal/test_native_auth.py
```

测试覆盖区域越权、重复房屋设计、局部重试、任务缓存与篡改、运行时动画、联合修改、退回父版、终评中断恢复。若准备合并，另跑完整离线套件 `python -m pytest -q --import-mode=importlib -m 'not live'`。

已用 `--prepare-only` 验证自由输入，记录位于 `runs/specialists-offline-3W0Qn3t2/`。仅完成初始化。独立干净工作树的冻结样例在 `/data5/ddong/verify-specialists.Wh9TZ09j/verified/CoWorld/runs/check-only/frozen.json`，双方均为 `pending`。该文件含本机路径，小米必须重新冻结。

同一组的模型失败、超时和网关限流要分别记录。不要拿原生工作流内部的 picked 分与 CoWorld 外层独立分直接比较。

下面这组命令在开发机创建干净的预检目录，复用现有上游。用它验证冻结，不在这里调用小米网关。

```bash
(
  set -eu
  cd /data5/ddong/Scene_Agent
  CHECK=$(mktemp -d /data5/ddong/verify-specialists.XXXXXXXX)
  git worktree add --detach "$CHECK/verified" HEAD
  cd "$CHECK/verified/CoWorld"
  mkdir -p vendor
  ln -s /data5/ddong/3dcodeverse vendor/3dcodeverse
  export PYTHONPATH="$PWD/src" C3D_PYTHON=/data5/ddong/CoWorld/.venv/bin/python
  export MIFY_CODEX_BIN="$(command -v codex)"
  bash ../experiments/official-canal/recover.sh --v4-freeze --specialists \
    --run check-only --groups 1 --native-minutes 180 --max-calls 60 \
    --native /data5/ddong/CoWorld/runs/official-canal-pair-01/native-upstream \
    --native-python /data5/ddong/CoWorld/vendor/3dcodeverse-paper/.venv/bin/python
  "$C3D_PYTHON" -m coworld.cli status --run check-only
)
```

## 下一步在小米服务器试跑

先确认用户允许将本地功能分支同步到 GitHub。小米仅通过 Git 取代码。拉取后检查目标提交、干净工作树、Python、Node、Chrome、Mify 和两个固定上游。历史临时目录可能已失效。使用新运行名，首轮建议不启用额外媒体，以隔离分层生成的影响。

```bash
cd /mnt/images-ks3-hd/workspace/chenkaijin/Scene_Agent/CoWorld
git status --short --branch
git merge-base --is-ancestor 3e96b64238ba6326fef4e19ac46aeb04652f4106 HEAD
export PYTHONPATH="$PWD/src"
export C3D_PYTHON=/tmp/coworld-smoke.8oVN2H/venv/bin/python
export MIFY_CODEX_BIN="$PWD/../../Agent_tryout/Xiaomi-World/.bin/node/bin/codex"
export PATH="$(dirname "$MIFY_CODEX_BIN"):$PATH"
export C3D_RUNTIME_JS=/tmp/coworld-render.RK9u3Q/harness/runtime_js
TOOLS=../experiments/official-canal
RUN="canal-specialists-pilot-$(date +%Y%m%d-%H%M%S)"
bash "$TOOLS/recover.sh" --browser-check
bash "$TOOLS/recover.sh" --v4-freeze --specialists --run "$RUN" --groups 1 \
  --native vendor/3dcodeverse-native --native-python /tmp/coworld-native.UYEIJB/native-python \
  --native-minutes 180 --max-calls 60
"$C3D_PYTHON" -m coworld.cli status --run "$RUN"
```

以上是预检和冻结。确认配置、模型调用和预算获准后才执行下一条。这里的 60 是建议的 CoWorld 调用上限，包含一次独立终评。旧 V3 的预算授权仅适用于原诊断实验。Native 单独使用其冻结限制。默认不会启动 FLUX 或 Wan。

```bash
nohup bash "$TOOLS/recover.sh" --v4-pair --run "$RUN" --live >"runs/$RUN.console.log" 2>&1 &
echo "$!"
tail -F "runs/$RUN.console.log"
```

## 中断处理和验收

- 只启动一个执行器。遇到 429、超时或 `reconcile_required`，保留原调用目录、`pending.json`、日志和账本。先查供应商回执，避免重复计费。旧实验曾因共享盘 Git 快照、Chrome 启动、子进程凭据缺失而中断。优先检查本机临时盘和环境变量，不绕开工程门禁。
- `generation-state.json` 的 `delivered` 只说明技术交付。`pipeline.json` 的 `submitted` 表示待外层评分。`scored` 表示已有分数，能否通过还要看 `passed`。以 `group-01/<side>/independent/workspace/judge/r00/score.json` 和 `comparison-report.json` 核对独立结果。
- 官方题目 `scn_hard_canal_town`，原题版本 `5f66671`，12 条必选项。Native 固定 `42677226`，渲染器 `55d00d05`。两侧建模均请求 `nxai/gpt-6.2-astra` high，独立评分 medium，使用 canal-v2 动态证据。低分保留，系统自身失败计零。外部故障需在查看对手得分前登记证据和重跑原因。没有计费凭证写“未取得”。
- 一组用于检查交付、后排证据覆盖、时序取证、硬项、调用量和修复保留率。正式验收另建三组，双方各从空工作区生成三次。用未舍入的均分严格比较，平分不通过。当前没有新分支的真实比分。
- 后续优先验证白模的街道可达性、船桥净空与相机碰撞，再扩展跨区审批、修复后复评与评分波动分析。局部优化仍有轮次上限，当前联合修复只开放两个同级对象。Blender 当前通过 Three.js 转换交付，复杂着色与动画等价性仍待验证。
