# 通用 Prompt-to-Scene 工作记录

本次从本地 main `a6e84c4` 创建 `feat/prompt-to-scene`；仅本地提交，不推送、不合并。
历史实验、原场景和 vendor checkout 保留。新审计目录为 `runs/prompt-scene-audit/`。

## 审计与边界

- 现有入口固定 CaseSpec；已有原子快照、发布、Ledger、恢复、Three.js 构建、采集、区域补丁和独立评分。
- 历史题库：`5f66671f562e351cdb17b04ecc332708873bdf86`，`eval/bench/prompts/scenes_v2.yaml`。
- 当前执行 Harness：`55d00d059d6d57a71eae9b73eccb910e773d6166`。题库和执行版本分开记录。
- 官方运河题已逐字本地导入，12 项 must_have；内容哈希 `382244ff854c017aee1072855a02501f02ff6ede69c65a4b87a2452ada2cfe9b`。
- 历史渔村整场优化及重复复评不是本次三组独立从零生成实验。
- 新任务正式建模仅允许 `gpt-6.2-astra` / `high`，任何替代不计正式结果。
- 付费 API 上限保持零；先本地离线验证。未知调用状态不可自动重发。
- 进程不脱离作业进程组；外层监控控制五小时额度暂停，本实现不重置额度。

## 阶段顺序

1. 通用 CLI、可校验交接记录、Three.js 场景适配器、可恢复执行；自拟山城功能验证。
2. 无快照布局提案、现有 FLUX / VACE / Solar 适配、多候选与局部试做。
3. 显式区域及邻区/共享资源保护；最新整场复验、质量取舍与最佳合格候选。
4. 中断、发布、原生重开；Blender 第二后端真实能力检查。
5. 冻结完整协议和两套提交后才可启动官方运河题三组正式对照。

所有尚未完成的阶段及正式比较均为未验证，不声明通过。环境、历史清单、阶段日志见审计目录。

## 当前证据（2026-12-08）

- 历史清单记录 31,802 个文件/链接，见 `runs/prompt-scene-audit/history-inventory.json`。
- 基线非 live 测试 60 passed / 2 deselected；新增单元测试 6 passed；真实 Three.js 工具的离线编排测试 1 passed。
- `coworld generate --prompt … --run … --prepare-only` 与 `--resume` 已实现。
- `runs/prompt-scene-mountain-live-01/` 实际请求 `gpt-6.2-astra`、high 后，账号返回 HTTP 400 `model_not_found` / `model_not_in_accessible_catalog`，说明该模型不支持当前 ChatGPT 账号。`calls/intent/events.jsonl` 为错误证据，`generation-state.json` 为恢复入口。
- 未替换模型，未启用付费 API。山城真实生成尚未完成，正式运河题 0/3 组，未评分，不能判断胜负。
- Three.js 编排测试使用明确标注的庭园 fixture 替代模型，不计入自由 Prompt 或正式评分。
- 系统 Blender 为 2.82；需要独立原生保存/重开实测，不能据安装状态声称完整后端通过。

## 已保存产物与下一步

- Three.js 离线原生链路与发布前中断恢复产物：`runs/prompt-scene-native-recovery/`。建模为庭园 fixture，语义验收保持 unverified。
- Blender 第二表示探针：`runs/prompt-scene-blender-probe/scene.blend`、`reopen.json`。只验证独立区域对象、尺寸和原生重开。
- 区域授权、共享资源/邻区变化检测、硬约束优先选版辅助模块：`src/coworld/regions.py`。尚未接入实时自主修复循环；不能据单元测试声明完整区域闭环通过。
- 历史回归：`runs/prompt-scene-regression-coast/` 与 `runs/prompt-scene-regression-garden/`。分别重放 0.6350、0.4806 历史评分，均未达旧评分通过线；不是新裁判评分，也不是本次正式结果。
- 历史完整性复核 31,802 项：只有当前外层监控的三个活动日志/状态文件变化，历史实验产物无变化。详见 `runs/prompt-scene-audit/history-recheck.json`。
- 正式协议仅草案 `configs/prompt-scene-comparison.draft.yaml`，尚未冻结，未运行正式组。不能提前填入终版 Harness 提交和未确定的评分器/采样规则。

恢复顺序：

1. 当前账号获得指定模型访问能力后，先核对已保存失败回执。该调用无成功回执，自动恢复会要求 reconciliation；保留失败现场，在新独立 run 中验证指定模型即可，无需替换模型或启用付费 API。
2. 完成山城真实生成及用途/布局/尺度验收；当前 `--resume` 可从已完成且校验一致的阶段继续，未知调用不会静默重发。
3. 把无快照程序/生图/世界模型布局提案接入主流程；真实调用现有本地 FLUX、VACE/Solar，按本次产物表现登记用途与空间证据缺口。
4. 完成双候选保留、相同疑点的局部试做、RegionTask 自主细化和最新整场复验；接通独立评分与有依据的质量取舍、历史最佳发布。
5. 扩展 Blender 原生表示的完整建模/运行能力并验证实际缺口；当前 bounds-only .blend 不代表自由 Prompt 交付。
6. 全部必要能力完成后冻结正式协议和两套提交，执行三组双方独立从零生成，保留桥下行船、相机升起及防穿模时序证据，用同一匿名独立评分器评判。原始失败、低分成功交付及未知计费均保留。

截至当前，最终验收未完成，无法给出 CoWorld 胜出结论。

最终离线测试：70 passed、2 live deselected（`runs/prompt-scene-audit/final-tests.log`）；随后针对注册表绑定、原生恢复与模型调用持久化补跑定向检查。最终原生恢复产物固定保存在 `runs/prompt-scene-native-final-tests/test_native_generation_and_reo0/generation/`。机器可读验收状态及官方原文副本分别为 `runs/prompt-scene-audit/acceptance-status.json`、`official-case.json`。

## CLI 升级后的进展

- 独立最小模型探针确认 Codex CLI 0.174.0 可使用当前 ChatGPT 登录调用 `gpt-6.2-astra / high`。旧 0.155.1 的失败回执保留。山城使用原 Prompt 和原配置在 `runs/prompt-scene-mountain-live-02/` 从空目录重试。
- `generate --case scn_hard_canal_town` 绑定官方原文与 12 项必选要求，恢复时从固定题库重新校验整个案例。与自由 Prompt 共用生成入口。
- 启用 `configs/prompt-scene-multimodal.yaml` 后，可在首个场景快照之前从区域规划生成 2D 示意图，并调用已锁定的 FLUX 与 VACE。真实图片和视频保留原生格式与哈希，视频附关键帧。此阶段的示意图和模型输出均保持空间关系未验证。定向测试覆盖示意图、MP4、哈希篡改和实际 Three.js 模型替代编排。模型媒体实际运行与候选比较单独登记。

## 山城真实运行与原生对照准备

- 山城原样调用 `gpt-6.2-astra / high`。意图分析及原生计划校验成功。首轮建模写出了分区、道路、建筑和地形模块，单次 600 秒上限到达时入口尚未落盘。失败回执和源码草稿完整保留。独立修复目录为 `runs/prompt-scene-mountain-recovery-03/`，沿用已验证计划并携带原 token 账本。
- 布局提案实跑位于 `runs/prompt-scene-mountain-layout-pilot/`。FLUX 图片和 Wan2.1 VACE 视频均通过文件格式校验。保留原生 PNG、MP4、关键帧、种子、模型和输入哈希。该实跑使用山城计划且发生在任何已发布场景之前；媒体的适用范围是引导外观和构图，空间关系仍需在原生场景验证。
- 可选双候选保留模式通过真实 Three.js 工具的 Fixture 编排测试。它保留两份独立技术合格稿并标记语义未验证。面向已验收粗模的 `refine-region` 支持作用域与同版证据、共享资源和邻区比对，当前仅通过定向测试。
- 论文期原生 runner 的 (git archive) 干净源码副本已用于离线预检，提交为 `42677226a856f645304439f7f28a0529cfa028f5`。它原生识别 `codex:gpt-6.2-astra@high` 生成代理。现有账号的规划和内环裁判调用需要外置 CLI transport；`runtime/benchmark/native_runner.py` 已通过该固定源码上的解析器及适配器加载检查，保留原生阶段图、选择和计算。正式协议仍为草案。

### 山城技术检查点

- 定向 `gpt-6.2-astra / high` 修复生成了 `src/scene.js` 及相机上坡函数。随后在独立本地副本中修正原生相机描述、资产模块命名和坡地床的支撑，保留模型调用和原始源码。
- `runs/prompt-scene-mountain-native-05/` 中五项原生门禁通过，三个固定机位可渲染，摆放保留一项 13% 包围盒重叠警告。采集在 TeaSquare 缺稳定对象 ID 处失败，交付重开及连续行走防穿模证据尚未取得。语义验收保持未验证。
- 下次从上述副本修复采集对象注册并复跑原生采集与重开。区域级独立评审和局部试做仍待联通。官方对照仍为 0 / 3，未冻结或启动。

[五项门禁](../runs/prompt-scene-mountain-native-05/validation/gates.json) · [山城成图](../runs/prompt-scene-mountain-native-05/workspace/artifacts/tool_renders/r00_scene_authored_0_1p5/AscentWalk_t0.png) · [布局提案](../runs/prompt-scene-mountain-layout-pilot/pilot-summary.json)

### 山城采集和重开

- `runs/prompt-scene-mountain-native-06/` 中，保留五项工程检查通过，对象注册、多机位实例采集及独立原生重开均成功。候选由指定模型生成，再经本地接口、资产命名和稳定 ID 修复。全部原始运行保留。
- `runtime/capture/trajectory.mjs` 在重开副本上执行实际 AscentWalk 相机。46 秒内采样 461 次，测得净升高 6.8 米，采样范围无探测到的相交，记录四张时序画面。该检查使用 10 Hz、近裁剪面半径约 0.166 m，尚未达到规划要求的 60 Hz 和 0.50 m 连续球扫，因而保留该验收项未验证。
- [原生重开与采集结果](../runs/prompt-scene-mountain-native-06/result.json) · [行走时序](../runs/prompt-scene-mountain-native-06/trajectory/trajectory.json) · [到达观景台](../runs/prompt-scene-mountain-native-06/trajectory/route-0460.png)

### 山城真实图像与视频关键帧编辑

- `runs/prompt-scene-mountain-visual-07/` 复用同一山城技术版。`gpt-6.2-astra / high` 的真实 CLI 编辑调用携带一张 FLUX 图和三张 Wan2.1 VACE 视频关键帧。调用日志和资产清单逐张记录内容哈希。源码只改动全场共用材质、地表和环境光的三个模块。五项工程检查和独立重开通过。服务返回的单独模型标识及计费回执均未取得。
- [原图与视频](../runs/prompt-scene-mountain-layout-pilot/pilot-summary.json) · [附件回执](../runs/prompt-scene-mountain-visual-07/call/invocation.json) · [多模态版成图](../runs/prompt-scene-mountain-visual-07/workspace/artifacts/tool_renders/r00_scene_authored_0_1p5/sheet.png) · [检查结果](../runs/prompt-scene-mountain-visual-07/result.json)
- 山城一次匿名配对复评采用同一原生打包和评分规则，分开向评分模型提供画面。原版 0.5858，多模态外观修改版 0.5964，原始分差 +0.0106。两版均确认 9 项必选中的 6 项。剩余三项涉及可编辑粒度、行走路线及防穿模，需对应的原生和时序证据。此试验从同一已有技术版派生，只评一次，无法分离图像与视频作用。 [精确分值](../runs/prompt-scene-mountain-rating-08/exact-result.json) · [原始评分记录](../runs/prompt-scene-mountain-rating-08/result.json)
- 原生网格复测中，两版 40 个登记对象的初始顶点位置、索引、绘制范围、局部和实例变换的指纹一致，21 个对象的材质指纹变化。常规几何指纹变化的 5 处以顶点色变化为主。该复测不覆盖完整动画轨迹。 [形状指纹](../runs/prompt-scene-mountain-visual-07/mesh-audit/report.json) · [对象与材质](../runs/prompt-scene-mountain-visual-07/geometry-audit/report.json)

### 双候选粗模评审

- 每个保留候选从其验证过的快照采集原生机位图。`blockout-evidence.json` 按版本绑定快照、注册表和画面哈希。
- `review-blockout` 为单个候选发起两次独立的同证据评审。缺少可引用画面或结论存在分歧时，保留局部试做问题。尺度测量和时序等非视觉证据另行核验。`refine-region --trial-criterion` 支持按同一疑点在两份保留粗模中分别试做并记录同一对照标识。尚未接通自动选择疑点、试做后复验及发布最佳候选。
- 交付期要求可单独标记。区域任务校验粗模验收阶段的证据。经审核的保留候选可以作为区域编辑起点，原发布版本独立保留。

### 运河题正式汇总

- `report-prompt-comparison` 读取冻结协议和正式目录中的 `submissions.json`。它核对原题哈希、登记的 Harness 提交及各行实验产物哈希，对齐 3 组双方结果，按评分文件中的原始封顶分数计算均值，并在 6 份结果齐备时给出判胜。
- 有故障记录且修复机会用尽的系统失败计 0 分。可加载版本以独立评分记录为准。逐组输出 12 项必选结果、动态证据、门禁、用量、耗时、计费回执和故障链接。汇总器通过 fixture 单元测试。正式协议仍为草案，执行状态仍为 0/3 组。
