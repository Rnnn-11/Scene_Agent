# Co-World 2.0 实施前审计

## 工作区、环境与保护

审计在 2026-12-07 于 `/data5/ddong/CoWorld` 执行。工作区在 `main`，HEAD 与 GitHub 实测 `refs/heads/main` 均为 `dd15f6229d1236bcf566bbe556ddfae8169553d2`，开始时没有未提交或常规未跟踪文件。远程只有 Git 跟踪的源码、配置和测试。服务器的 `.venv/`、`runs/`、`vendor/`、本地缓存和安装元数据由现有规则忽略。服务器约有 1.2 GiB 历史运行和 31 GiB 依赖及权重。新增分支和运行目录独立保留所有历史树。

本地 Co-World 环境为 Python 3.13.12，Node 24.22.2，Codex CLI 0.155.1 可用 ChatGPT 登录。Three.js、Chrome、上游固定 checkout、模型进程和 GPU 由隔离的 [预检记录](../runs/coworld-v2-audit/preflight.json) 核对。图像路径有 HTTP 和本地 FLUX。正式视频接入走 Solar。VACE 本地权重和 smoke 产物完整，历史配对试验由 `runtime/wan/coastal_pilot.py` 固定引用已生成媒体。真实运行仍受显式授权、资源预算和服务商额度约束。读取 `stage` 实现位于 `loop.py`。

## 执行流程

```mermaid
flowchart LR
  A["原题 → init、规划、构建、r00"] --> B["当前源码快照 → 固定相机和注册表"]
  B --> C["采集 RGB、灰盒视频、ID、深度"]
  C --> D["QueryDecision → Adapter → 媒体回执"]
  C --> E["本地 Evidence"]
  D --> E
  E --> F["Codex 规划 → PatchPlan"]
  F --> G["Codex 编辑独立候选"]
  G --> H["门禁、前后重渲染、校验"]
  H --> I["候选判分、发布或保留旧 head"]
  I --> J["独立重复评分和实验报告"]
```

- `reference.py` 以场景版本、输入哈希、模型 profile 和权重信息计算请求键。预算账本区分已完成、预留和未核清的请求。视频主线回执登记 MP4 和合成接触图，独立 VACE 试验回执还登记首、中、尾 PNG。
- `loop.stage` 的 Planner 通过 Codex CLI `--image` 收到 RGB 和参考 PNG，Editor 的调用只收到 PatchPlan JSON。历史四组 `plan-call/invocation.json` 与 `edit-call/invocation.json` 证实。适配器只对实际传入的图片计算缓存键，旧日志仅记图片名。P1 应冻结按用途索引的附件，并核验实际传输字节。
- `validate.py` 对比源码白名单、快照版本、相机计划、对象 ID、伴随对象记录、环境和变换。实际比较网格属性/索引指纹、材质指纹、三角面预算和目标 ID 像素。默认锁定全部对象 Transform。单对象可见像素测量使用第一项编辑的采集轨迹。
- `loop.py` 维护事务账本与版本指针。当前在线候选以一次评分和基线容差 0.02 发布，原题必选项必须通过。离线以工程验证发布。评测端可独立复评并冻结协议，但当前没有独立于 head 的跨轮最佳版本索引。现有 Fixture 保留固定几何、外观各一轮，在线查询可以跳过。
- 仓库现有的 API Schema、快照校验、Gate 输出格式和旧命令将作为兼容契约保留。改造通过增量模块进入现有调用路径。

## 历史证据

| 结果 | 评分与范围 | 文件 |
|---|---|---|
| Co-World 共享渔村 r00 | 冻结共享源码哈希，历史 A/A 为 0.6350、0.6108，首轮试验另在同一粗模得到 0.6358、0.6126 | [粗模 head](../runs/coastal-base/head.json) |
| 四组首轮外观 | 从共同 r00 编辑中央小屋。按同一当前 Scene v2 规约由 GPT-6 Astra 对匿名重渲染分别评两次。纯代码 0.6340、图像 0.6279、纯视频 0.6608、联合 0.6322。原计划两轮因账号额度和预算中断。 | [首轮报告](../runs/coastal-wan-paired/comparison-report.md) |
| 纯视频 0.6608 | 结构条件 Wan2.1-VACE-1.3B。源码 diff 只有 hero.js，中央小屋三角面 108→108，顶点属性和索引的指纹一致，材质变化可见。部分组的实际 token 不同。 | [纯视频复评](../runs/coastal-wan-paired/round-one/video-blind-order.json) |
| 论文发布期原始 Harness | 历史 checkout 42677226，原题从零自动生成并修复四轮。因可用账号，规划和裁判使用 Codex CLI 适配。得分 0.1592、0.6000、0.6000、0.8000、0.8000，选 r03，commit de3c0184950f4e441eece6a4e95b2d13d9987157。6 项工程门禁通过，裁判只认可 3/6 必选。 | [运行报告](../runs/coastal-paper-harness/benchmark/report.md) · [选版](../runs/coastal-paper-harness/benchmark/runs/scn_med_coastal_village/selection.json) |

论文期结果的预览经完整解码，768×432、64 帧、4 s。67 份选版文件按 manifest SHA256 校验，源码 ZIP 验读通过。浏览器运动记录确认三艘船、灯塔旋转光束和海浪随时间变化。历史 Runner 从计划读取评分相机，部分场景源码中修改的作者相机未进入当轮评测输入。论文期 Harness 与局部 Co-World 实验的起点、范围、相机、修复轮数、裁判证据和选择规则不同，分数仅在各自协议内解读。

历史运行目录逐项盘点，包括庭园与渔村的基线、离线重放、失败恢复、Solar/FLUX/VACE 探针、正式试点和首轮探索性试验。文件和符号链接的校验清单保存在 `runs/coworld-v2-audit/history-sha256.json`。今后的测试和真实试验使用新目录。

## 风险与按阶段修改计划

| Phase | 交付路径 | 主要风险及处理 |
|---|---|---|
| 1 | reference_assets、loop、reference、Codex 适配器 | 图片用途、来源和引用容易丢失。在独立日志冻结映射及 SHA256，Planner 与 Editor 附上各自证据，复用编辑前核对资产。 |
| 2 | diagnosis、独立诊断入口 | 裁判目标可能只给区域或文字。在真实注册表上做精确匹配，保留未知和全局标记，建议链接具体证据。 |
| 3 | patch_permissions、patch、validate | 共享文件会影响未授权对象。验证对象级属性、区域、Transform 上限、相机和环境，快照仅在成功时发布。 |
| 4 | optimization_policy、loop、query | 固定轮序无法响应新缺陷。按结构诊断排名，决策取实验臂允许的模式，逐轮写策略和结果。 |
| 5 | global_best、evaluate、实验配置 | 单次判分会误更新最优。采用独立复评、A/A 和双层记录，分开试点、正式、Fixture 与基础设施失败。 |

测试及预检结果补录在下节。每阶段先验收，再独立提交在功能分支。

## 审计测试结果

服务器原始版本执行 `.venv/bin/python -m pytest -q -m 'not live'`，47 项通过，2 项未运行，耗时 183.39 秒。完整 doctor 的 Chrome 探针超时 100 秒，随后保存跳过 GPU 探针的上游 doctor 结果。真实 Chrome 渲染及采集已由离线集成测试覆盖。当前未配置 OpenAI 或 Gemini API 密钥以及 Solar 部署环境变量。GPU 查询识别 8 张 RTX 4090。上游两个运行时 HEAD 均与锁文件一致。历史清单包含 12,140 个文件或链接。
