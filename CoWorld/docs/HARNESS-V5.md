# CoWorld V5 原生 Blender 工作流

`coworld generate` 默认进入 V5。建模使用 `bpy`，渲染使用 Cycles，主交付文件为可编辑的 `scene.blend`。V5 无需 Node、Chrome 或 Three.js。显式指定 `--v3`、`--v4` 可重放历史工作流。原官方协议绑定历史引擎，V5 的独立 Blender 报告不能用来宣称原协议的对照胜负。

## 准备与验证

从 CoWorld 目录运行。需要 Python 3.13、Blender、Linux 和支持用户及网络命名空间的 bubblewrap。生产调用另需可用的 Codex CLI。图像引导组使用本地 Qwen-Image-Edit 权重。离线测试将模型替换为测试驱动，实际运行 Blender。

```bash
python -m pip install -e '.[test]'
blender --version
bwrap --version
coworld generate --ablation C --prompt 'A furnished studio' --run studio-01 --prepare-only
coworld status --run studio-01
python -m pytest -q --import-mode=importlib -m 'not live' tests/unit/test_v5*.py
```

`--prepare-only` 只冻结输入。获得实际调用授权后，可使用同一配置和 `generate --run studio-01 --resume --live` 继续。注册案例使用 `--case`，程序核对历史内容哈希，保留原题、全部必选项、尺寸和约束。用原题做 Blender 诊断不改变历史协议。指定不兼容的协议语言会失败。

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
