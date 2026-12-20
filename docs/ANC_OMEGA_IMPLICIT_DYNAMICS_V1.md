# ANC-Ω：自适应非线性递归与前向认证原型 v1

状态：可执行研究原型；不是完整 ANC 架构、不是全梯度严格认证，也不是性能胜出结论。

## 1. 目标与边界

ANC-Ω 将原生 Classiang/CPG-EI 的结构表示、语言状态和动态记忆向多尺度神经动力系统统一。当前研究切片包括前向固定点证书、条件式隐式伴随证书、求解器对照，以及原生 Classiang 字节语言模型的可选 ANC 状态转移集成。

现有原生 GRU 模型保持为对照，不修改 `dev` 默认行为，不替换既有 Classiang 结构工作区。

## 2. 单尺度隐式状态方程

\[
 z^* = s + \\alpha\\tanh(Az^* + Bx + Dm + Cc + b), \\qquad
 q=\\alpha\\lVert A\\rVert_2.
\]

若 q<1，F 是全局压缩映射。对近似解 z_K，残差 r_K=||z_K-F(z_K)||₂ 给出

\[
 ||z_K-z^*||_2 \\leq r_K/(1-q).
\]

当前前向证书基于浮点数值谱范数/残差，没有区间算术或向外舍入；属于实数理论界的数值估计，不是严格机器舍入证明。

## 3. 求解与回退

Picard 迭代采用收缩率驱动的自适应提前停止：利用 ||z_k-z*||₂≤q/(1-q)||z_k-z_(k-1)||₂ 作为迭代差后验界；退出后再计算残差/(1-q) 作最终前向证书。q≥1 或最终误差界超限时走确定性显式回退。回退是所声明显式映射的精确计算，不伪装成固定点解。

## 4. 条件式隐式梯度与参数 VJP

新增 `prototype/anc_omega_gradients.py`。给定 J=∂F/∂z 和上游梯度 g，隐式伴随满足

\[
 (I-J^T)v=g.
\]

Neumann 迭代后，若有效上界 ||J||₂≤q<1，伴随残差 r_v=||(I-Jᵀ)v_k-g||₂ 给出

\[
 ||v_k-v^*||_2\\leq r_v/(1-q).
\]

参数块 VJP 误差界使用显式 Jacobian Frobenius 范数：||Δgrad(θ_i)||₂≤||∂F/∂θ_i||_F r_v/(1-q)。不使用随机 Hutchinson 估计，但逐块显式 Jacobian 成本高，只用于小规模诊断。

**认证边界：** 该证书以传入 equilibrium 和 q 上界为条件；尚未传播近似 equilibrium 的前向误差到 J/参数梯度，也未覆盖浮点舍入，因此不是端到端完整隐式梯度严格认证。`certification_scope` 字段明确标记条件范围。

## 5. 固定点求解器

新增 `prototype/anc_omega_solvers.py`：Picard 与 safeguarded dense Newton。Newton 解 (I-J_F)Δ=F(z)-z，回溯线搜索只接受残差严格下降的步骤；失败时确定性尝试 Picard，仍不下降则保留最佳状态并停止。只有提供有效 q<1 上界时，最终残差/(1-q) 才作为前向误差界。Dense Jacobian 当前仅适用于小规模诊断，无 GPU/Broyden 性能结论。

## 6. 原生 Classiang 语言模型集成

新增 `prototype/anc_omega_classiang.py`，构建独立的 `ANCClassiangLanguageModel`：
- 复用原生 UTF-8 byte vocabulary、embedding、position embedding、Classiang slot workspace、relation mixing、causal loss 与 generation 接口；
- 将每层原生 GRU 转移替换为多时间尺度 ANC 状态组，默认更新步幅为 1/4/16；
- 慢尺度按各自步幅聚合期间输入，更新时读取过去的快/慢尺度状态；每个尺度只使用当前或过去信息；
- 学习一个跨尺度 softmax gate，对各尺度状态进行动态融合；
- 保留每层、每 token、每尺度的前向认证/回退报告，并把 scale_strides 写入 checkpoint 与训练报告；
- 独立 checkpoint model_type、保存/加载函数和严格参数量核验；
- 原生 GRU 模型不变，作为后续同数据、同参数/算力预算的对照。

这是多尺度结构接线与可训练性验证，不代表已经在权利审核语料上完成训练，也不代表 ANC 优于 GRU/Transformer。当前每个时间尺度仍通过 Python 循环调用 PyTorch cell 并逐步保留反向图，长序列吞吐和显存开销尚未优化。

`prototype/classiang_native_language_train.py` 增加 `--architecture anc_omega`、`--anc-alpha`、`--anc-max-iterations` 和 `--anc-tolerance`。原有默认 `gru` 不变；ANC 训练仍复用同一套 M19/M2/M1 rights preflight、train/validation admission 和 checkpoint-sealed isolated locked-test evaluator。训练与评估子进程传递并核对 ANC 配置，防止用错模型架构加载检查点。

## 7. 专项测试

```bash
python -m unittest tests.test_anc_omega_dynamics tests.test_anc_omega_gradients tests.test_anc_omega_solvers tests.test_anc_omega_classiang -v
```

覆盖前向误差界、失败回退、有限程序梯度差分、伴随及参数 VJP 闭式核验、无效 q 拒绝、Newton/Picard 迭代对照、Classiang 前向/反向训练步和 ANC checkpoint roundtrip。

## 8. P0 研发队列

| 顺序 | 任务 | 验收证据 |
|---|---|---|
| P0-A | 前向误差到梯度误差联合传播 | equilibrium 误差、Jacobian 变化、参数 VJP 完整误差预算 |
| P0-B | Broyden/Anderson/低秩求解器 | 收敛域、失败率、迭代数、真实硬件延迟 |
| P0-C | 多尺度状态与动态记忆 | 长上下文信息保真、状态/RSS/显存随长度曲线 |
| P0-D | 原生语言主干统一训练 | clean-checkout 训练、checkpoint、独立评估 |
| P0-E | GPU/Triton 融合内核 | profiler、数值误差、吞吐、延迟、显存 |
| P0-F | 竞争基线 | 同数据、参数/FLOPs、目标暴露量、硬件、解码协议下对照 GRU/Transformer/Mamba/RWKV |

所有结果记录代码 SHA、数据 manifest、种子、训练目标暴露量、参数量、实际 FLOPs/硬件 profiler、训练时长、峰值内存、置信区间和失败案例。未测量指标标记为未验证。

## 9. 先行工作与原创性判据

DEQ 固定点隐式层、Broyden/Anderson、隐式微分、多尺度 DEQ、异构收敛及自适应求解预算均已有研究。ANC 不把隐式递归、Newton、Broyden 或多尺度本身声明为原创。候选差异是：按层动态求解预算与多时间尺度记忆协同、前向状态与反向梯度误差联合预算、证书失败时语义明确的精确回退，并以同预算硬件实测证明收益。

## 10. 当前结论

当前代码包含单尺度前向证书、条件式伴随/VJP 证书、dense safeguarded Newton/Picard 求解器、原生 Classiang ANC 替换式语言模型和 checkpoint 路径。尚无完整前向-反向联合严格认证、Broyden/Anderson 实测、真实长上下文实验、GPU kernel、权利审核语料上的 ANC 训练或同预算能力胜出证据。
