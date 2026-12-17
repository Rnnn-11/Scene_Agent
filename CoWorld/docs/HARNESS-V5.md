# CoWorld V5 原生 Blender 工作流

`coworld generate` 默认进入 V5。建模使用 `bpy`，渲染使用 Cycles，主交付文件为可编辑的 `scene.blend`。V5 无需 Node、Chrome 或 Three.js。显式指定 `--v3`、`--v4` 可重放历史工作流。原官方协议绑定历史引擎，V5 的独立 Blender 报告不能用来宣称原协议的对照胜负。

## 准备与验证

从 CoWorld 目录运行。需要 Python 3.13、Blender 和 Linux。默认使用支持用户及网络命名空间的 bubblewrap，小米开发机可使用下文的独立配置。生产调用另需可用的 Codex CLI。图像引导组使用本地 Qwen-Image-Edit 权重。离线测试将模型替换为测试驱动，实际运行 Blender。

```bash
python -m pip install -e '.[test]'
blender --version
bwrap --version
coworld generate --ablation C --prompt 'A furnished studio' --run studio-01 --prepare-only
coworld status --run studio-01
python -m pytest -q --import-mode=importlib -m 'not live' tests/unit/test_v5*.py
```

`--prepare-only` 只冻结输入。获得实际调用授权后，可使用同一配置和 `generate --run studio-01 --resume --live` 继续。注册案例使用 `--case`，程序核对历史内容哈希，保留原题、全部必选项、尺寸和约束。用原题做 Blender 诊断不改变历史协议。指定不兼容的协议语言会失败。

## 小米开发机与 GPT-6.2

从已有的 Scene_Agent 根目录运行。启动器读取 `CoWorld/configs/v5-xiaomi.yaml`，建模和巡检使用 Mify 的 `nxai/gpt-6.2-astra` high，A/B 与独立终评使用同模型 medium。单次调用超时为 1200 秒。调用经过 `experiments/official-canal/serial/codex` 串行转发。保留原有 V3/V4 工作区及评分文件，V5 创建独立运行目录。

```bash
cd /mnt/images-ks3-hd/workspace/chenkaijin/Scene_Agent
git fetch origin feat/coworld-v5-recursive
git switch feat/coworld-v5-recursive
git merge --ff-only origin/feat/coworld-v5-recursive
bash experiments/v5-xiaomi/run.sh check
bash experiments/v5-xiaomi/run.sh check-qwen
```

`check` 验证题目哈希、CLI、凭据存在性、隔离执行、重开、运动、Cycles 渲染、像素掩码和 Qwen 推理环境。 `check-qwen` 还会在本机加载权重并对测试渲染执行 4 步编辑，诊断日志写入 `CoWorld/runs/<运行名>.qwen-check.log`。两项预检都不调用 Mify，无法证明网关接受请求。

小米启动器首次使用共享盘上的便携版 Blender 时，将可执行文件、版本资源目录和动态库复制到当前用户的私有 `/tmp` 缓存。复制阶段单独显示进度，后续预检与正式任务复用本地副本。Blender 子进程每次默认限时 300 秒，与模型超时分开计算。若预检失败，请查看 `CoWorld/runs/<运行名>.blender-check.log`，其中包含已执行的构建、重开和渲染日志。仅见 `sandbox ready` 表示尚未看到 Blender 脚本进入标记，`saving scene.blend` 表示已开始保存。

默认 Linux 安装使用 bubblewrap。小米配置明确选择 x86-64 Linux Landlock 和 libseccomp.so.2，限制 Blender 进程的文件读写和系统调用，禁止网络套接字。此模式可以看到部分文件元数据，运行库和 Blender 资源目录只读。运行环境不支持所选隔离机制会阻止预检，禁止切换到无隔离执行。

| 变量 | 小米机默认位置 |
| --- | --- |
| `C3D_PYTHON` | `/tmp/coworld-smoke.8oVN2H/venv/bin/python` |
| `QWEN_PYTHON` | `/tmp/coworld-media/bin/python` |
| `QWEN_WEIGHTS` | 优先 `/dev/shm/Qwen-Image-Edit`，其次 `/mnt/images-ks3-hd/models/lmm/Qwen-Image-Edit` |
| `BLENDER_BIN` | 同级 Agent_tryout 下的 `3dcodeverse/.bin/blender52/blender` |
| `MIFY_CODEX_BIN` | 同级 Agent_tryout 下的 `Xiaomi-World/.bin/node/bin/codex` |

只使用本人可信的解释器和私有凭据。容器重建后请检查临时路径。凭据来自 `XM_API_KEY` 或既有私有文件，不写入运行配置。Codex CLI 本身可以使用 Node 启动，V5 的建模和渲染全程使用 Blender。

默认 G 组使用运河镇原题和运行名 `v5-canal-g-01`。**start 和 resume 可能产生费用，V5 不设 Token 或金额硬上限。** 启动器先做基础预检，再将任务放到后台。切换案例或组别时使用新的运行名，例如 `start --arm C --run v5-canal-c-01`。查看和恢复时传相同的 `--run`。

```bash
bash experiments/v5-xiaomi/run.sh start
bash experiments/v5-xiaomi/run.sh watch
```

`watch` 每 10 秒报告一次最近的检查点、候选数量、已知 Token 和用量缺失的调用数。按 Ctrl+C 停止查看。单次查询用 `status`。中断后用 `resume`，待核对的请求不会自动重发。相同运行名已有执行器时拒绝重复启动。输出位于 `CoWorld/runs/v5-canal-g-01/`，包括 `console.log`、`deliverable/scene.blend` 和 `experiment-report.json`。

## 各组的执行差异

| 组 | 新增的步骤 |
| --- | --- |
| C | 纯代码建模、工程门禁、渲染与独立评价 |
| D | 全局参考准入、从参考图取色并锁定风格、全局编辑候选 |
| E | Hero 与动态原型的多视角精修 |
| F | 具备独占源码的区域精修 |
| G | 按实测覆盖和缺陷调整优先级、补拍与修复、跨区联合编辑 |

默认组为 G。D 至 G 启动前检查 `--qwen-weights` 目录中的 `model_index.json`，可用 `--qwen-python` 指定推理环境。`--qwen-mock` 显式标记离线图像替身，**仍会在搭配 CLI 的 `--live` 时调用 Codex**。纯离线端到端验证应使用上述 pytest 命令。参考没有通过准入时保留拒绝记录，后续编辑只使用准入允许的证据。

## 从原文到交付

1. **意图与规划**。逐条检查原文引文及字符偏移。递归规划器按组细分，检查区域、父子关系、原型族、实体、通道、地形支撑和相机路径。显式体积使用绝对世界坐标，默认实体使用实例尺寸、缩放和变体。坐标系为右手、+Y 向上、米制。
2. **组装与隔离**。参数化模块由编译器生成，定制原型必须提供源码。模块导出 `build(instance_spec, collection, root_origin)`，返回挂在 `root_origin` 下的锚点，每个网格标记 `coworld_id`。实例输入的尺寸已计入缩放。生成代码只在隔离进程内执行，输入只读，临时输出单独挂载，网络和宿主凭证隔离。源码、IR、worker 与成品哈希用于判断重建。缺少 Blender 或隔离能力时直接失败。
3. **重开与取证**。独立进程重开场景，检查预期节点、评估后网格、BVH、实体边界、贴地、通道和净空。`contained_in` 与 `passes_through` 无法豁免真实实体穿插。每个网格有独立的掩码编码，同一实例的像素按视角汇总。单视角对象至少 512 像素、构件至少 64 像素。对低覆盖实例补拍，仍不足的证据标记为 `unverified`。巡检只能提供评分和缺陷，原型和区域采用最弱实例的有效视角数。
4. **时序**。`camera_graph` 使用 `points`、固定 `target` 和可选 `fov`。`motion_graph` 绑定叶节点 `node_id`，首点为原始底座位置。两者均可指定严格递增的整数 `frames`，默认从第 1 帧起每隔 24 帧插值。重开后在关键帧和相邻关键帧的中间帧采样真实画面、网格中心位移、相机位置和净空。采样结果只证明所测时刻。
5. **候选选择**。每次编辑在独立副本上执行，按文件白名单、网格和材质指纹、灯光、轨迹与整场门禁复核。区域共享原型受保护，跨区候选需要对应的空间关系和双向邻接。A/B 使用随机顺序、相同机位和去元数据的真实渲染。空改、相同画面、回归、失败或无明确胜者均保持父版本。
6. **交付和终评**。重新打开交付副本并生成最终图集。独立评委的输入限于匿名原题、重开渲染和时序事实。每个必选项需要结论、理由和存在的图像编号。分数须在 0 到 1 之间。空评语、漏项、重复索引、伪造证据或矛盾结论会阻断评分。程序接口设置 `external_final=True` 时状态为 `submitted`，不产生模型评分。

## 恢复与审计

模型调用按顺序执行。V5 使用 `track_only`，总 Token 为输入与输出之和，缓存和推理分别属于对应子集。缺失用量记为 `unknown`，供应商成本记为 `not_obtained`。调用失败或超时保留已返回的用量，同一调用键只记一次。未确认的调用保留 pending 记录，禁止自动重发。递归深度、补拍、失败修复及自适应轮次都有工程上限。V5 不接受 `--max-calls`。

| 运行目录中的路径 | 用途 |
| --- | --- |
| `v5-config.json`、`v5-state.json` | 冻结配置、输入指纹、累计耗时、阶段和当前版本 |
| `receipts/`、`versions/` | 内容寻址的任务回执、快照和场景版本 |
| `world/` | 规划、IR、白模和重复度诊断 |
| `reference/`、`optimization/`、`inspection/` | 内部参考、候选、盲评回执及巡检 |
| `deliverable/scene.blend`、`deliverable/manifest.json` | 可编辑场景、配套源码及文件哈希 |
| `atlas/`、`quality.json` | 重开渲染、掩码、时序证据与覆盖状态 |
| `usage_ledger.jsonl`、`usage_summary.json` | 调用明细与按角色、阶段汇总的用量 |
| `independent/verdict.json`、`experiment-report.json` | 终评与独立 Blender 运行报告 |

使用 `--resume` 恢复时校验配置、模板、Blender worker、版本与成品哈希。变更这些输入应使用新运行名。历史快照和内部参考不会作为终评附件。

## 离线验收记录

2026-12-16 在 `feat/coworld-v5-recursive` 当前工作树分批执行，使用 Python 3.13.12、Blender 2.82 和 bubblewrap 0.4.0。按测试用例去重后 **195 项通过**。未运行 live 标记的测试，未调用真实 Codex、Qwen 或小米服务。模型返回值用于测试控制流，不计入正式对照。

| 范围 | 通过 | 核验内容 |
| --- | ---: | --- |
| V5 | 36 | 室内外重开、Cycles、225 个共享网格实例、低覆盖补拍与清单、动态采样、越权编辑、匿名评审、C 至 G 分组、崩溃续跑和重复恢复 |
| 其余单测及三组历史实验脚本 | 113 | 包含恢复、预览及独立评审恢复 |
| 旧版集成 | 41 | 首批通过 39 项，两项轨迹测试超时，指定本机 Chrome 后单独复测均通过 |
| Native 授权 | 5 | 锁定的独立 Python 环境、模拟凭据、串行及失败处理 |

V5 测试使用前文命令。最终图集逐实例与构件记录覆盖，交付清单的 `unverified` 列出补拍后仍未达标的实例 ID 或 `实例 ID/构件 ID`。另在 CLI 直接验证了默认 V5 的准备、状态查询和再次准备，恢复前后的 JSON 输出完全一致。

室外回归用例在同一台相机下验证墙面材质修改。两张图均为 Blender 实际渲染，仅用于确认可见改动和视角一致性。

| 修改前 | 修改后 |
| --- | --- |
| ![墙面修改前](assets/v5/hero-before.png) | ![墙面修改后](assets/v5/hero-after.png) |

以下命令仅用于历史回归。将 `NATIVE` 指向版本 `42677226a856f645304439f7f28a0529cfa028f5` 的本地检出，使用已安装的历史依赖。缺少默认的 Native 路径时，预览测试会跳过。本次显式指定了下列路径并复测通过。

```bash
export PYTHONPATH="$PWD/src:$PWD/../experiments/official-canal"
export PUPPETEER_EXECUTABLE_PATH="$(readlink -f "$(command -v google-chrome)")"
export C3D_RUNTIME_JS="$NATIVE/harness/runtime_js"
export CANAL_TEST_LIB="$NATIVE/harness/codeverse3d/languages/scene_threejs/starter/src/lib"
python -m pytest -q -rs --import-mode=importlib -m 'not live' tests/unit \
    --ignore-glob='*test_v5*' ../experiments/official-canal/test_{continue_v3,preview_pair,resume_judge}.py
python -m pytest -q --import-mode=importlib -m 'not live' tests/integration
python -m pytest -q --import-mode=importlib tests/integration/test_capture.py -k trajectory
PYTHONPATH="$NATIVE/harness" "$NATIVE/.venv/bin/python" ../experiments/official-canal/test_native_auth.py
```

## 自主修复和断点恢复

所有阶段按结构、几何、运行证据和权限决定修复范围。对象名称只用于查找绑定。模型调用串行执行，仍按实际用量记账。以下行为适用于 V5 内置驱动。

| 阶段 | 自动处理 | 保留的限制 |
|---|---|---|
| 0 意图 | 将无效响应和校验错误一起交回模型纠正 | 必须保留原始指令和有效引用 |
| 1 规划、递归细分 | 结构错误反馈原响应，细分只改当前分支。空间错误先尝试确定性对齐，再由模型生成局部补丁 | 保留其他对象、原始要求、容差和相机轨迹 |
| 2 白模 | 将失败源码和检查结果交回作者，只替换返回的模块，再重新建模、重开并验证 | 初次生成须给齐全部定制模块，修复不得写入其他路径 |
| 3 视觉参考 | 被拒的参考图按拒绝原因和新种子重试，每次保存独立回执 | 未获准的参考图不能用于指导建模 |
| 3 至 5.5 全局、原型、区域与边界 | 将检查失败的候选源码和错误交回作者，从父版本重新编辑。适用时提供巡检问题并变换自适应补拍角度 | 越权修改直接回滚。只有检查通过且盲评获胜的候选才能替换父版本 |
| 6 交付 | 对全景或补拍中的无效图像、渲染超时分目录重试 | 重开、哈希或完整性检查失败仍阻断交付 |
| 7 独立评审 | 无效响应可重新提交，终评再次核对逐项索引、证据和结论 | 有效低分、否决或平局原样保留，不向评委传入作者的修复记录 |

规划回放依次验证历史请求及结果哈希。若没有直接通过的规划，从通过结构和时序校验的候选中选冲突条数最少的一份。模型可平移冲突中的可编辑静态叶节点，也可为间接连接提出实际连接件。后者只适用于失败的 `attached_to` 关系，必须有连续实体包围体，并对两个端点分别执行原容差检查。实际网格仍需在 Blender 中复核。补丁必须减少冲突且不得改变其余冲突记录。未解决全部冲突时不能进入白模阶段。超出这两类编辑范围的几何问题可能仍需人工诊断。

`max_failed_repairs` 默认值为 2，分别限制输出纠错、规划局部修复、参考重试和每次精修的建模重试。渲染补拍和失败重试使用 `max_capture_attempts`。各层限制独立，调用次数可能叠加，不能当成总费用上限。未确认的模型调用保留 pending，禁止自动重发。

在 CoWorld 目录执行 `python -m coworld.v5.plan_repair runs/<运行名>` 可离线回放规划。出现 `missing_cache` 表示下一步需要尚未缓存的结果。使用原运行名执行 live resume 会调用模型并产生用量。小米启动器的 `status` 和 `watch` 会读取 `optimization/plan-repair.json`。字段 `accepted` 表示最近一个补丁得到保留，是否完成需同时检查剩余冲突和阶段。每轮候选及反馈见 `optimization/plan-patch-*.json`，精修拒绝记录见各编辑目录下的 `rejected-edit.json`。跨版本恢复用于诊断，正式对比实验请统一代码版本和配置。

### 离线复核白模

在仓库根目录运行 `bash experiments/v5-xiaomi/run.sh check-coarse --run <运行名>`。适用于停在 `stage2_coarse` 且尚未选定工作区的实验。优先读取最新白模源码回执，在临时目录隔离构建并重开验证，首个合格版本即停止。命令不修改实验断点，不加载 Qwen，不调用模型。失败时按错误类型及相关原型列出代表性冲突；通过后可使用原运行名恢复。

声明浮动关系的对象按实际网格的表面高度与最低点之差检查浸入深度，保留接触检查。侧向附着与支撑字段指向同一对象时，仅在底部与声明地面高度吻合且未显式指定承重关系时按落地和附着分别检查。显式承重检查底部与支撑网格的间隙。若双方都声明同一落地标高，且两者实际底部都落在该平面上，也允许侧向支撑，必须实测满足 0.015 米的接触要求。穿越检查根据明确的穿越关系及空间用途判定，仍检查实体碰撞和净空。

### 视觉请求断流恢复

盲评每批至多 8 对原始视图，保持固定的匿名 A/B 顺序和相同机位。各批串行调用并分别使用回执。只有非平局批次都明确接受同一方、增益为正且没有任何批次报告退化时，才允许胜方进入原有的候选筛选。增益取胜出批次中的最小值。全部平局、分歧或退化都保留父版本。跨批次与整组评分的统计口径有差异，正式比较时应统一版本。

新的建模和终评请求超过 32 张实景渲染图时，每 9 张以内拼为一张无损 PNG，保留原始像素并附逐格视图编号。参考图单独附加。拼图减少附件数，无法保证减少传输字节数或模型耗时。恢复时优先复用已完成的调用及全局编辑前的图像回执。

只有 CLI 非零退出、调用键匹配、事件以断流导致的 turn.failed 结束且没有 turn.completed 或成功回执时，才允许带图请求在独立目录额外重试一次。满足分批条件的历史失败大请求直接拆分。保留原始调用记录和未知用量。超时、未确认调用和其他故障不自动重发。分批及断流恢复可能增加计费用量。


### 巡检输入容量

巡检把所有视图按原顺序均分，每批至多 72 个视图、8 张附件。大于 8 个视图时启用拼图。每批只发送实例的可见视角数、像素合计、验证统计和像素最多的四个视角索引。完整逐网格逐视角计数保留在本地，用于证据检查。多个批次评估同一对象时，各维度取有效分数中的最低值，缺陷列表去重。调整分批方式可能改变质量图及后续优化顺序。

V5 内置驱动在调用前按模板和实际 JSON 序列化结果检查 1,048,576 字符上限。超长的纠错请求会先省略上一轮原始回答，若仍超长则本地阻断。全局精修通过后的渲染会保存为 `global-after` 断点，重试前核对文件哈希。旧实验缺少该断点时需要重新渲染一次，已接受的编辑和盲评结果仍然保留。
