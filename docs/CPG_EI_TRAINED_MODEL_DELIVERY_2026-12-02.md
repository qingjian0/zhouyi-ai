# CPG-EI 研究模型交付记录（2026-12-02）

状态：**已训练、已封存、已重新加载并执行推理验证的合成任务研究模型**。这不是古籍训练模型、通用语言模型或已完成的原生 Classiang 基础模型。

## 交付与复现

- 仓库：`qingjian0/zhouyi-ai`
- 分支：`dev`
- 训练代码提交：`9697fb21b4d7e853f7e166501c9fc3b0146383f4`
- 训练工作流：[Actions #46898621582](https://github.com/qingjian0/zhouyi-ai/actions/runs/46898621582)
- 同一提交全仓测试：[Actions #46898621347](https://github.com/qingjian0/zhouyi-ai/actions/runs/46898621347)
- 产物：[zhouyi-cpg-ei-research-preview-upgraded-20261202](https://github.com/qingjian0/zhouyi-ai/actions/runs/46898621582/artifacts/15614481752)
- Artifact ID：`15614481752`
- ZIP SHA-256：`30832e7f2405bdcb72e1325b08e0425f3326f5ed2471225fae1672405e7995f2`
- 保留期：90 天（截至 2027-03-02，按 GitHub Actions artifact 到期策略）

工作流完成了训练完整性单测、两个训练过程、报告与权重摘要核验、模型重新加载及样例推理，并成功上传以下四个文件：

| 文件 | 用途 | SHA-256 |
|---|---|---|
| `cpg-ei-research-preview.model.json` | 16 个合成布尔关系族的多输出逻辑模型 | `a23344887428030bbcd370795fc4583872383f2a9eb8554625d01343817cef4e` |
| `cpg-ei-research-preview.report.json` | 第一模型的开发集/锁定集报告 | `f8cd11ff4f0e0eb04c30fb4aa1fa9dc1020f07684f427101611ddcf1727be943` |
| `cpg-ei-support-hybrid.model.json` | 32 个合成布尔关系族的符号支持混合模型 | `2b13fe7b2c6068a01ff58775f84c0361d88b11ce3d0c35d1e1f8b9b020c31a5f` |
| `cpg-ei-support-hybrid.report.json` | 第二模型的质量、计算量与对照结果 | `e9f8c30b4e44a246d3dc2924d257f419093a0da8c5fdece2cd3938c0236834a3` |

## 训练结果

### 1. 多项式基线

- 训练目标：16 个混合布尔关系教师族；每族独立监督拟合。
- 输入/输出：6 维输入、8 维输出。
- 模型：完整 Boolean monomial basis 上的多输出逻辑回归；180 epochs；零初始化。
- 开发集平均 bit accuracy：`0.82568359375`；exact-state accuracy：`0.18359375`。
- 锁定集平均 bit accuracy：`0.8271484375`；exact-state accuracy：`0.19921875`。
- 全部 16 个族的训练损失下降。
- Checkpoint bundle SHA-256：`645597491348db81f7abfbcc478f88872901ab1849350fb283af965f39576bdb`。

### 2. 符号支持约束混合模型

- 训练目标：32 个合成关系族、8,192 行、8 维输入和 8 维输出；每族 train/dev/locked 为 128/64/64。
- 训练：最多 400 epochs，patience 25；NumPy 向量化 float64 优化。
- 混合模型锁定集平均 bit accuracy：`0.90228271484375`；exact-state accuracy：`0.39697265625`。
- 对照：完整多项式早停模型锁定集 bit accuracy `0.879638671875`，exact-state accuracy `0.29931640625`。
- 穷举符号搜索在该有限语法的锁定测试上达到 bit accuracy `0.99951171875`、完整真值表 exact rate `0.9921875`；该方法是有限假设空间中的符号搜索，不是神经网络模型。
- 混合模型 checkpoint bundle SHA-256：`08b2d5a236294275f773f8e160c0835e03a0677efa1ae946dc6e4469588c2ac1`。

## 能力边界

两个 checkpoint 都在**合成有限布尔关系任务**上训练。它们证明当前 CPG-EI 可执行训练、封存权重、重新加载和执行预测；不证明：

- 模型学习过《周易》《老子》或其他古籍；
- 模型是自然语言模型，能够理解或生成中文；
- 模型实现跨关系族 zero-shot 迁移、开放世界关系发现或因果发现；
- 易象知识已获得语义验证，或 CPG-EI 优于 Transformer。

该产物可以作为 CPG-EI 结构学习研究基线与本地推理接口开发的可复现起点，不能替代真实古籍训练模型。

## 与原生 Classiang 训练的关系

原生 UTF-8 byte-LM 与原生结构联合训练入口仍然存在，但它要求 M19/M1/M2 准入、M2 字节级证据跨度、train/validation/locked-test 隔离，以及按来源和模型用途分别授权的权利回执。当前古籍候选和 AI 初筛结果不能自动升级为 Gold；AI 内容审核也不能替代来源权利授权。

因此本次合成研究模型已交付；**真实古籍驱动的原生 Classiang checkpoint 尚未产出**。后续必须先完成实际来源转录/审核、M1/M2 准入和来源级训练权利回执，再调用既有联合训练 CLI。
