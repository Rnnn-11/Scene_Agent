# CoWorld V5 交接 · 2026-12-16

> **更新于 2026-12-16 晚间**　下文保留迁移中途的原始交接记录。当前工作树已完成 Blender 单后端迁移及离线修复，最新用法和验收结果见 [V5 工作流](HARNESS-V5.md)。迁移结果随分支交付，未进行线上实验。

## 新会话从这里开始

用户要求「全部修复并只保留 Blender 建模，不需要 JS」。本次在迁移中途切换会话。继续修改现有工作树，不要重置到 M4。仅做离线开发验证，未经新授权不推送、不合并、不调用付费 API。密钥不写进文档、配置或日志。

- 仓库为 `/data5/ddong/Scene_Agent`，分支 `feat/coworld-v5-recursive`，本地基线 `532e65e`。修改尚未提交。根目录 `AGENTS.md` 和本文也需随工作树保留。单独 clone 或切换机器不会带走本地改动。
- 工作目录为 `/data5/ddong/Scene_Agent/CoWorld`。同级的 `/data5/ddong/CoWorld` 是另一份检出，仅借用其 Python 环境。先检查导入路径。
- 新 V5 只做原生 Blender 建模。保留旧 V3/V4、冻结的历史实验、上游依赖和重放入口。原官方对照锁定 Three.js，Blender 结果独立报告，不可据此宣称原对照获胜。旧 `docs/HARNESS-V5.md` 的双引擎设计已过时。
- V5 按实际 Token 记账，不设调用次数上限。缓存与推理属于子集，缺失用量、供应商成本写未取得。串行调度避免小米限流。原 V3 诊断的 60 次额度不适用于 V5。

## 本地检查

```bash
cd /data5/ddong/Scene_Agent/CoWorld
git status --short --branch
git diff --stat
export PYTHONPATH="$PWD/src:$PWD/../experiments/official-canal"
PY=/data5/ddong/CoWorld/.venv/bin/python
"$PY" -c 'import coworld; print(coworld.__file__)'
blender --version
"$PY" -m pytest -q --import-mode=importlib -m 'not live' tests/unit/test_v5*.py --tb=short
"$PY" -m pytest -q --import-mode=importlib -m 'not live' tests/unit ../experiments/official-canal/test_{continue_v3,preview_pair,resume_judge}.py
git diff --check
```

## 已落地的部分

- 移除 V5 的 `backends/threejs.py` 及工厂导出，路由只允许 Blender。普通 `generate` 默认进入 V5，`--backend auto` 在 CLI 归一为 Blender。明确指定 V3/V4 仍走历史路径。CLI 准备阶段保存 case，尚需打通后续消费。
- `world/ir.py` 补充轨迹、命名与缩放检查，`world/massing.py` 收窄通行和跨区豁免。`world/recursive_plan.py` 允许子规划带关系和原型族，检查跨区冲突。渲染端尚未同步全部规则。
- `ledger.py` 兼容 `budget_mode` 和 `reasoning_output_tokens`。V5State 新增字段仅是脚手架，尚未实现逐任务恢复。室内外 V5 测试已切换 Blender。

## 下一步按依赖顺序修复

1. **先修真实构建和门禁**。检查 `src/coworld/backends/blender.py` 和 `runtime/blender/v5_runner.py`。目前缺 Blender、缺成品或空采集可能误报成功，已有 .blend 会跳过源码重建。按源码与 IR 哈希校验，变更必须重建，禁止残留 pyc 或旧产物充当新结果。缺 Hero 源码不能静默生成方块。统一变体缩放、材质、屋顶、背面细节和多实体体积。实测 BVH、贴地、净空与对象完整性。移除 contained_in 和 passes_through 对真实交叠的无条件放行。
2. **补采集与质量证据**。掩码颜色每 200 个对象重复，改用唯一 ID 和逐视角实测像素，处理共享网格。对象 512 px、构件 64 px，低覆盖先自动补拍，仍不足记 unverified。按实例汇总到原型和区域，禁止 inspect_fn 覆盖实测值。绑定 IR 的相机与动画到 Blender 关键帧，重开后采多时刻画面、物体位移、相机轨迹和净空，禁止按题名硬编码。
3. **修候选隔离与盲评**。统一 `optimization/*_refine.py` 的候选事务，独立工作区重建，核验编辑白名单、邻居几何材质和整场硬项。A/B 随机匿名，仅同机位真实渲染，禁止传 Qwen 或内部质量图。空改、相同画面、退步、失败均保持父版源码和 .blend 一致。现有部分测试把只加注释当成功，应替换为真实可见编辑和反例。区域任务、跨区契约需要单独验证可达性。
4. **修编排与计量**。`v5/pipeline.py` 按不可变版本、任务回执、冻结模型配置和源码哈希恢复，覆盖部分成功后崩溃、累计耗时、超时已有用量和重复记账。C 纯代码，D 全局锚定，E 加 Hero，F 加区域，G 加自适应与跨区。要求图像引导的组必须有真实权重或明确标注的离线 mock。风格锁定应实际读取准入参考图。核对 `adapters/codex.py`、`comparison_run.py` 和 Native 记录的失败状态。
5. **接入真实驱动前先保证隔离**。CLI 的 `live_driver_required` 仍在。新增 `v5/live_drivers.py` 及模板，接入意图原文锚定、规划、粗模、巡检、修复、A/B、终评。生成代码须在隔离环境执行，避免暴露密钥或宿主目录。官方案例原始必选项完整传递，独立评委只能接收匿名原题、真实重开渲染和动态证据。校验分数范围、逐项结论和依据，拒绝空结果。保存 delivery、atlas、quality、inspection 和报告，隔离内部产物。
6. **验收**。用真实 Blender 室内外场景及 mock Codex/Qwen 做测试。覆盖无 Node、无 Blender、超过 200 个对象、真实修改后回退、重复恢复、盲评泄漏与失效评分。更新 README 和 HARNESS-V5.md，记录实际结果。不要将 mock 评分、单组诊断或旧对照分数当作新实验结果。

## 测试记录

2026-12-16 使用上述工作树及 Python 环境分两批执行。V5 的 20 项测试全部通过，耗时 51.91 秒，包含本机 Blender 室内外构建、Cycles 渲染、掩码和重开。其余单测和三个实验脚本用 `--ignore-glob='*test_v5*'` 去重后 112 通过、1 跳过，耗时 3.53 秒。合计 **132 通过、1 跳过**。`git diff --check` 通过。未跑独立的 Native 授权套件、真实 Qwen 或 Codex，也未在小米服务器验证。测试通过不代表上述审查问题已修完。
