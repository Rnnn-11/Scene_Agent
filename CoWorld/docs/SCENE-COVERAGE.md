# CoWorld 全场景巡检与区域修复

## 只读巡检

在 CoWorld 目录运行。需要已有的 Three.js 运行环境、Node、Chrome 和 Python 依赖。巡检只渲染，不需要 API 密钥，不改动原始场景。

```bash
export PYTHONPATH="$PWD/src"
python -m coworld.cli inspect-coverage --from-run canal-recovery-20261213-001750 --run coverage-01
```

也可将 `--from-run ...` 换为 `--workspace /path/to/workspace --plan /path/to/scene-plan.json`。前者读取交付记录并校验选中快照，后者检查指定工作区。每次使用新输出目录。

在 Scene_Agent 的小米部署中可复用浏览器检查脚本，按实际安装位置设置 Python 和渲染器。

```bash
export C3D_PYTHON=/tmp/coworld-smoke.8oVN2H/venv/bin/python
export C3D_RUNTIME_JS=/tmp/coworld-render.RK9u3Q/harness/runtime_js
bash ../experiments/official-canal/recover.sh --inspect-coverage \
  --from-run canal-recovery-20261213-001750 --run "coverage-$(date +%Y%m%d-%H%M%S)"
```

下载输出目录下的 `inspection.html` 后可离线查看静态图册。原始 RGB、实例遮罩、机位、哈希及各物体的可见像素保存在同一目录。若临时渲染器已清理，可取消设置 C3D_RUNTIME_JS，使用已安装依赖的 vendor 运行环境。

## 新实验

仅在新生成任务中给 `generate --complete --live` 加 `--coverage-repair`。小米新实验可在 `experiments/official-canal/prepare.py` 冻结配置时加入同名开关。不要修改已冻结的实验。该模式使用现有预算，可能增加模型用量。规划和建模会要求区分可探索的后排建筑和远景，分开区域所有权，保留建筑与构件层级。

整场修复后，选中版本需要有评分、重开记录和五项通过的工程检查。系统以 768 × 432 分辨率在时间零采集五个全景和每区两个定向机位。区域需有至少两张各覆盖 512 像素的图，其中至少一张为定向图。物体可见阈值为 64 像素。遮罩只反映已登记的可见范围，无法证明每栋楼完工、动画正确或所有背面可见。

按顺序每批审查最多三个区域。对有两张可核实证据且提出具体修复建议的区域，最多选择一个分数最低的区域。编辑器接收渲染截图、许可文件列表及已准入的参考素材。共享文件、邻区、相机与环境保持受保护。越界修改只记录提案。原场景及候选在相同机位重渲染。局部对比必须改善且无退步，工程检查、重开、已确认硬性要求及整场评分仍须通过选版规则。单次候选选择不能代替独立终评。

查看 `completion/coverage/` 下的 `before/coverage.json`、`diagnosis.json`、`request.json`、`scope.json`、`after/coverage.json`、`comparison.json` 和 `decision.json`。提前退出时只生成已执行步骤的记录。旧版实验的独立评分机位、量表及预算不变。
