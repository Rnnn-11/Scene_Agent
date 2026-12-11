# Co-World 2.0 实验与验收

## 评分协议

四个固定条件共享已验证的初始源码、原题、计划、相机和判分工具。A 用源码和渲染证据，B 加图像，C 加视频关键帧，D 同时加两类参考。另设自适应组，与固定 D 配对。协议指定改善轮数和首轮参考预算，并冻结配置、上游裁判规约、提示词和各配对块的起点。优化选择和真实最终评价分别调用独立裁判；Fixture 可按源树、原题和计划哈希重放判分记录。

主要比较为 B−A、C−A、D−A、D−B−C+A 及自适应−D。报告包含样本数、缺失状态、维度分、开销、置信区间和双侧配对符号翻转检验。单配对仅给点估计。注册的正式阶段覆盖两个场景和各五次独立块；运行结果以实际有效配对数为准。美元费用只统计可确认的参考模型费用，Codex 另记实际 token。

## 已有基线

| 记录 | 评分 | 解释 |
|---|---:|---|
| 历史四组首轮纯代码、图像、纯视频、联合 | 0.6340 / 0.6279 / 0.6608 / 0.6322 | 同一原始渔村的中央小屋外观探索，只有首轮，A/A 绝对差 0.0232。 |
| 发布期完整 3DCodeVerse Harness 渔村 | 0.8000 | 同一原题的独立从零构建，使用不同 Harness 版本和评分流程。六项工程门禁通过，必选项通过 3/6。 |
| 本轮真实裁判连通性测试 | 0.6234 | GPT-6 Astra 对原始渔村的一次独立评分。 |

[历史基线和调用核对](CO-WORLD-2.0-AUDIT.md) · [0.8000 原始报告](../runs/coastal-paper-harness/benchmark/report.md) · [本轮真实裁判回执](../runs/coworld-v2-live-judge-01/independent-judge/call/invocation.json)

## 复现与产物

- `runs/coworld-v2-audit/` 保存阶段测试、已核对的历史清单、诊断以及模型试点日志。
- `runs/coworld-v2-fixture-coastal-01/evaluation/` 保存渔村离线配对流程。起始版本的两次真实历史判分重放为 0.6350 和 0.6108，均值 0.6229，A/A 极差 0.0242。Fixture 编辑无需外部模型，未匹配到评分记录的候选标为 provisional。
- `runs/coworld-v2-live-editor-01/` 保存使用相同已校验起点及原 FLUX/VACE 媒体的真实 Planner、Editor 和验证运行。复现脚本位于 `runs/coworld-v2-audit/reproduction/live-editor-fixed-media.py`。
- `runs/coworld-v2-live-coastal-01/evaluation/` 保存本轮 FLUX/VACE 正式 Pilot 的冻结登记与实际运行状态。

## 已通过的端到端检查

渔村 Fixture 的 A/B/C/D 和自适应对照共 5 组，每组实际走两轮编辑和渲染，并生成 A/A、候选、全局最优和配对报告。五组的基线终点均为 0.6229。由于生成的 Fixture 候选没有对应的两份裁判存档，最优仍指向同一个基线。庭园补充运行只有一份基线判分存档，检查点按预期保持 provisional。

[五组 Fixture 报告](../runs/coworld-v2-fixture-coastal-01/evaluation/report.md) · [庭园补充运行](../runs/coworld-v2-fixture-01/evaluation/report.md)

真实 Planner 的计划引用原 FLUX 图片和 VACE 第 24 帧。真实 Editor 回执登记了这两张参考、三张本地视图以及中央小屋裁剪，并成功修改 `src/hero.js`。变更包括蓝灰风化木板、木纹、窗门饰边和屋面纹理。候选通过工程验证，场景三角面均为 17,148。三个视图在目标实例区域分别测得 12,992、13,402、12,434 个变化像素。编辑阶段已使用 226,626 个输入加输出 token，原运行的 250,000 token 上限不足以启动需要预留 32,000 token 的复评。独立复评在另外冻结的盲评分运行中进行。

[编辑器回执](../runs/coworld-v2-live-editor-01/rounds/r01/attempt-0/edit-call/invocation.json) · [源码差异](../runs/coworld-v2-live-editor-01/rounds/r01/attempt-0/validation/changes.diff) · [工程验证](../runs/coworld-v2-live-editor-01/rounds/r01/attempt-0/validation/report.json) · [左原始右编辑渲染](../runs/coworld-v2-live-editor-01/before-left-after-right.png)

历史文件和符号链接全量复核 12,140 项，差异为 0。

[历史复核记录](../runs/coworld-v2-audit/history-recheck.json)

全量非 live 测试通过 59 项，2 项被筛除。随后针对 VACE 中间采样、共享权重符号链接与评分报告兼容性补跑 6 项，全部通过。

[全量测试](../runs/coworld-v2-audit/phase-5-final-pytest.log) · [末次定向回归](../runs/coworld-v2-audit/phase-5-final-regressions.log)

## 同裁判真实复评

两份冻结源码均使用当前 3DCodeVerse 裁判规约与 GPT-6 Astra 各盲评两次。各自保留原始场景计划及其评分相机。

| 冻结版本 | 单次分数 | 均值 |
|---|---:|---:|
| 论文期完整 Harness 渔村 r03 | 0.7654、0.7702 | 0.7678 |
| Co-World 共用原始渔村 | 0.6436、0.6228 | 0.6332 |
| Co-World 2.0 本轮 FLUX+VACE 外观候选 | 0.6566、0.6424 | 0.6495 |

本轮 Co-World 候选比论文期 r03 在当前裁判下低 0.1183。候选比共同起点高 0.0163，低于起点 A/A 波动 0.0208，且候选的两次复评均通过六个必选项。这个对照固定场景输出后重评分，两个方法的优化起点、编辑范围和评分相机有差异。独立裁判调用属于同一场景的重复测量。对实际图像、视频、互补性、自适应收益和额外成本是否划算的因果结论仍待配对实验。

[复评比较 JSON](../runs/coworld-v2-audit/current-rubric-comparison.json) · [Co-World 候选原始记录](../runs/coworld-v2-editor-rescore-01/outcome.json) · [论文 r03 原始记录](../runs/coworld-v2-paper-r03-rescore-01/outcome.json)

用户在五小时额度剩余 10% 时叫停了真实试点。本地 FLUX 已生成试点图片，独立的新 VACE 视频推理和四组正式配对评测在停止时尚未完成。已落盘的独立复评和 Fixture 结果可复查。

[停止记录](../runs/coworld-v2-audit/stop.json)

## 论文版渔村 r03 的整场景对照

从相同的论文版 r03 源码开始，保留一份作对照，由 Codex 在另一份修改地表、码头陈设、渔船设备和灯塔光束。两份源码使用相同的四个固定镜头和匿名 3DCodeVerse 评测协议。两组均通过构建、摆放和运动验证。

五对盲评中候选均领先，论文版均分为 **0.7521**，候选均分为 **0.8215**。平均配对增益为 **+0.0694**，配对 bootstrap 95% 区间为 **[+0.0552, +0.0843]**。候选每次均通过六个必选项，达到预登记判胜条件。论文版五次触发平坦地面扣分，候选五次均通过该项。候选的技术洁净度均分为 0.8120，论文版为 0.8360。

这是同一渔村成品的重复盲评，验证的是从论文版成品出发进行整场景源码优化的增益。完整源码副本、冻结协议、评测记录和对比渲染保存在服务器的独立运行目录。

[完整报告](../runs/coworld-v2-whole-coast-01/REPORT.md) · [冻结协议](../runs/coworld-v2-whole-coast-01/protocol.json) · [配对结果](../runs/coworld-v2-whole-coast-01/summary.json) · [同机位对比](../runs/coworld-v2-whole-coast-01/matched-views/CoastAndVillage_t0_paper-left.png)
