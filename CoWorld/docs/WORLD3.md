# CoWorld 3.0 实施与验证记录

## 阶段 0 基线

Scene_Agent 从 146ed1a 分支开发。独立项目从 d3aa811 和已有工作区开始。渲染器 55d00d05，Python 3.13.12，Node 24.22.2。改动前 Scene_Agent 的 70 项单元测试通过。历史渔村、庭园、山城、运河运行均保留在原项目。小米内网运行目录在本机不可见，未将历史诊断分当作新实验成绩。

原有生成流程从 intent、plan 和可选媒体提案进入 scene_build，随后执行五项工程检查、快照、重开、内部评价和发布。原有区域检查只掌握顶层文件权限。历史运河样本 official-canal-pair-01 的 c001 用 environment.js 构造后排体块，该文件同时是多个区域的共享资源。对这类文件直接放宽权限会影响邻区和环境。原有 15 视角巡检对 5 区均有覆盖，4,594 个登记项中 3,648 个未达到 64 像素。小构件、遮挡及远距都会造成这一结果。

升级按新增配置隔离。保留旧入口、上游文件、原实验数据和独立终评。先确定任务层级、专有文件与生成接口，再接入串行模型、主动取证、受控优化和实验报告。所有新增巡检用于内部优化，不能代替冻结终评。

## 使用

在 CoWorld 目录使用现有 Python 3.13 环境。先安装锁定版本的 Three.js 渲染环境。Blender 交付另需 PATH 中可用的 blender 和 Cycles。新增行为通过开关启用。

### 无 API 的原生 Blender 交付

```bash
export PYTHONPATH="$PWD/src"
python examples/world3_street.py --run street-demo-01
python -m coworld.cli export-blender --from-run canal-recovery-20261213-001750 --run canal-blend-01
```

第一条生成程序化双排住宅，输出在 runs/street-demo-01/blender。第二条优先读取已选交付快照，也支持只有 head.json 的工程快照。可将 --from-run 替换为 --workspace 和 Three.js 工作区路径。两种方式都保留原始场景。

浏览器从原生 Three.js 场景采集网格、UV、基础材质贴图、变换和相机。Blender 用 bpy 建立分区集合和对象，贴图内嵌。第二个进程重开 scene.blend，核对数量与登记对象变换并通过 Cycles 生成 preview.png。输出目录的 manifest.json 记录哈希与能力缺口。--backend blender 或 both 均保留源工程，当前 Blender 后端通过 Three.js 中间表示生成。仅采样前 1.5 秒、24 fps 的对象和相机变换。自定义水面、天空、动态顶点、蒙皮、实例颜色、部分贴图及光照不能保证等价。项目的官方独立终评仍使用原始 Three.js 提交件。

### 新任务

```bash
python -m coworld.cli generate --v3 --prompt '山坡上的两排联排住宅，背街可步行' --run hill-v3 --prepare-only
python -m coworld.cli generate --v3 --run hill-v3 --resume --live --complete --backend both
```

第二条会消耗模型额度。先通过 --config 选择已有可用模型和预算，准备和恢复时保持相同配置。默认保留旧模型设置。--prepare-only 仅准备输入，完整任务树需经过模型规划。不要用此选项将历史 2.1 运行原地升级。

- world/graph.json 保存类型、尺寸、父节点、世界坐标和检查项。group 是逻辑分组。所有模块归属既有原生区域。world/queue.json 按子节点在前的顺序记录任务和模块哈希。
- world/tasks 记录串行计划及特殊资产、运动模块的请求与结果。生成器使用既有模型预算。完成任务可复用，未确认调用仍要求核对，避免双重计费。普通建筑、道路、树木和体块使用 Three.js SDK。最终组装由建模调用完成并校验注册表。
- 配置中的图像和视频提案需经过准入。按用途和区域传给对应作者。生成媒体仅供参考。现阶段没有逐栋重新生图。
- 完成阶段从实测遮罩选择候选，对可探索建筑优先补拍前后视角，使用包围盒初筛遮挡。每批默认至多检查三项，证据不足保留未知。局部修改限于一个专有模块，再检查邻居、全场工程门禁、同机位对比、重开和内部评分。默认最多三轮，遇到无可执行建议可提前停止。查看 completion/active-*/ 和 completion/optimization.json。模型预算可能早于优化上限耗尽。
- learn-recipes --from-run RUN1 --from-run RUN2 --run LIB 可收集多个合格交付件重复使用、未被编辑的 SDK 参数。generate --v3 --world-library runs/LIB/library.json 显式复用参数。此机制不加载跨任务 JavaScript，不自动提炼任意新函数。禁止用评测集产物反向构造正式实验的资产库。

## 对照和验证

Scene_Agent 的 experiments/official-canal/prepare.py 支持 --v3、--groups 1 或 3、--native-minutes 60 或 180、--world-repairs 0 至 8。先把 experiments/official-canal/serial 放在 PATH 首位。默认一组 Pilot。冻结与执行须使用同一串行包装器。三组正式实验需要重新冻结，单组不能宣称比较通过。未启动付费对照。

基线 70 项单元测试，升级后 Scene_Agent 84 项、独立 CoWorld 78 项通过。庭园模型和分数使用替身，真实浏览器跑通原生生成、检查和恢复。独立复用同一庭园测试运行验证了局部偏好与整体降分冲突时回退。服务器 Blender 2.82 实测新庭园、双排住宅和历史运河样本。运行示例与真实模型成绩须分开报告。
