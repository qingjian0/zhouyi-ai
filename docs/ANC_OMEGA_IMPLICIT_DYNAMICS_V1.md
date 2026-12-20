# ANC-Ω：自适应非线性递归与前向认证原型 v1

状态：可执行研究原型；不是完整 ANC 架构、不是全梯度严格认证，也不是性能胜出结论。

## 1. 目标与边界

ANC-Ω 研究把原生 Classiang/CPG-EI 的结构表示、原生语言状态和动态记忆统一到多尺度神经动力系统。当前切片验证非线性隐式递归的收敛条件、后验前向误差界、条件式隐式伴随误差界及带回退的固定点求解器。

现有原生 Classiang 语言模型的因果 GRU、NativeStructureEncoder、ParallelSparseHyperedgeModel 与联合训练入口保留为复用组件/竞争基线。本原型不替换它们，也不改变 dev 主线模型默认行为。

## 2. 单尺度隐式状态方程

对状态宽度 d，定义

\[
 z^* = s + \\alpha\\tanh(Az^* + Bx + Dm + Cc + b),
\]

其中 s 是上一时刻状态，x 是当前输入，m 是记忆读出，c 是高层上下文，A/B/D/C/b 为可学习参数，\(\\alpha>0\)。令 F(z)=s+αtanh(Az+Bx+Dm+Cc+b)，q=α||A||₂。

若 q<1，F 是全局压缩映射，固定点存在且唯一。对 Picard 近似 z_K，残差 r_K=||z_K-F(z_K)||₂ 给出后验误差上界

\[
 ||z_K-z^*||_2 \\leq r_K/(1-q).
\]

当前前向证书使用浮点数值谱范数/残差，没有区间算术或向外舍入；属于实数理论界的数值估计，不是严格机器舍入证明。

## 3. 求解与回退

1. 从上一状态 s 初始化，执行 Picard 迭代。
2. 计算 q、最终残差和后验误差界。
3. 认证通过时输出迭代状态。
4. q≥1 或误差界超限时，输出确定性显式回退。
5. 报告执行分支、收缩上界、残差、误差界、迭代次数及回退标志。

回退是精确计算所声明的显式映射，不伪装成固定点解。

## 4. 隐式梯度：条件式伴随与参数 VJP

新增 `prototype/anc_omega_gradients.py`。对 z*=F(z*,θ)，定义 J=∂F/∂z，给定上游梯度 g，隐式伴随满足

\[
 (I-J^T)v=g.
\]

采用 Neumann 迭代 v_(k+1)=g+Jᵀv_k。若有效上界 ||J||₂≤q<1，则伴随残差 r_v=||(I-Jᵀ)v_k-g||₂ 给出

\[
 ||v_k-v^*||_2\\leq r_v/(1-q).
\]

对参数块 θ_i，梯度为 (∂F/∂θ_i)ᵀv。实现显式计算每个参数块 Jacobian 的 Frobenius 范数，得到条件误差界

\[
 ||\\widehat{\\nabla_{\\theta_i}L}-\\nabla_{\\theta_i}L||_2
 \\leq ||\\partial F/\\partial\\theta_i||_F\\;r_v/(1-q).
\]

逐块显式 Jacobian 代价较高，定位为小规模诊断/验证实现，不是大模型训练内核。**证书以传入 equilibrium 和 q 上界为条件**，尚未把近似 equilibrium 的前向误差传播到 J 与参数梯度，也未覆盖浮点舍入误差；不能解读为端到端完整隐式梯度严格认证。证书的 `certification_scope` 字段记录此边界。

## 5. 固定点求解器竞争原型

新增 `prototype/anc_omega_solvers.py`，提供 Picard 与阻尼 Newton 两条可复现路径：

- Newton 对 G(z)=F(z)-z 构造精确小规模 Jacobian，解 (I-J_F)Δ=G(z)。
- 回溯线搜索只接受残差严格下降的 Newton 步。
- Newton 线搜索/线性求解失败时，确定性尝试 Picard 更新；若残差仍不下降则停止并保留最佳已知状态。
- 若提供有效 q<1 上界，则以最终残差/(1-q) 给出前向误差界；未提供时只报告数值收敛，不标记 certified。
- 当前是 dense Jacobian 研究求解器，复杂度和内存不适合直接外推到大宽度模型；尚无 GPU kernel 或 Broyden 实现。

测试用收缩标量非线性映射比较 Newton 与 Picard 的迭代次数、解一致性及证书，并覆盖无证书模式与无效方法输入。

## 6. 当前专项测试

运行命令：

```bash
python -m unittest tests.test_anc_omega_dynamics tests.test_anc_omega_gradients tests.test_anc_omega_solvers -v
```

覆盖前向误差证书、失败回退、有限程序梯度差分、伴随及参数 VJP 闭式核验、无效收缩界拒绝、Newton/Picard 迭代对照与确定性回退路径。

## 7. P0 研发队列

| 顺序 | 任务 | 验收证据 |
|---|---|---|
| P0-A | 前向误差到梯度误差的联合传播 | equilibrium 误差、Jacobian 变化及参数 VJP 的完整误差预算 |
| P0-B | Broyden/Anderson/低秩扫描求解器 | 收敛域、失败率、迭代数、真实硬件延迟 |
| P0-C | 多尺度状态与动态记忆 | 长上下文信息保真、状态/RSS/显存随长度曲线 |
| P0-D | 与原生语言主干统一训练 | clean-checkout 端到端训练、checkpoint、独立评估 |
| P0-E | GPU/Triton 融合内核 | profiler、数值误差、吞吐、延迟、显存实测 |
| P0-F | 竞争基线 | 相同数据、参数/FLOPs、训练目标暴露量、硬件与解码协议下对照 Transformer、Mamba、RWKV、ParaRNN |

所有结果记录代码 SHA、数据 manifest、种子、训练目标暴露量、参数量、实际 FLOPs/硬件 profiler 结果、训练时长、峰值内存、置信区间和失败案例。未测量指标标记为未验证。

## 8. 先行工作与原创性判据

DEQ 已研究固定点隐式层、Broyden/Anderson 求解器及隐式微分；Jacobian 正则化、多尺度 DEQ、异构收敛和自适应求解预算也有先例。ANC 不把隐式递归、Newton、Broyden 或多尺度本身声明为原创。值得验证的候选差异是：按层动态求解预算与多时间尺度记忆协同、前向状态与反向梯度误差联合预算、证书失败时语义明确的精确回退，以及同预算硬件竞争中的可复现实证收益。

## 9. 研究结论状态

当前包含单尺度 CPU/PyTorch 前向证书、条件式隐式伴随/VJP 证书原型、dense safeguarded Newton/Picard solver 原型。尚无完整前向-反向联合严格认证、Broyden/Anderson 实测、真实长上下文实验、GPU kernel、ANC 语言模型训练或对 Transformer/Mamba/RWKV/ParaRNN 的同预算胜出证据。
