# ANC-Ω：自适应非线性递归与前向认证原型 v1

状态：首个可执行研究切片；不是完整 ANC 架构、不是全梯度认证，也不是性能胜出结论。

## 1. 目标与边界

ANC-Ω 研究把原生 Classiang/CPG-EI 的结构表示、原生语言状态和动态记忆统一到多尺度神经动力系统。首个切片只验证一个关键数学机制：非线性隐式递归能否给出可计算的局部/全局收敛条件、后验前向误差界，并在条件不成立时执行确定性的显式回退。

现有原生 Classiang 语言模型的因果 GRU、NativeStructureEncoder、ParallelSparseHyperedgeModel 与联合训练入口均保留为复用组件/竞争基线。本原型不替换它们，也不改变 dev 主线模型默认行为。

## 2. 单尺度隐式状态方程

对状态宽度 d，定义

\[
 z^* = s + \alpha\tanh(Az^* + Bx + Dm + Cc + b),
\]

其中 s 是上一时刻状态，x 是当前输入，m 是记忆读出，c 是高层上下文，A/B/D/C/b 为可学习参数，\(\alpha>0\)。令

\[
 F(z)=s+\alpha\tanh(Az+Bx+Dm+Cc+b),\qquad
 q=\alpha\lVert A\rVert_2.
\]

由于 tanh 的 Lipschitz 常数为 1，若 \(q<1\)，F 是全局压缩映射，固定点存在且唯一。对 Picard 近似 \(z_K\)，残差

\[
 r_K=\lVert z_K-F(z_K)\rVert_2
\]

给出后验误差上界

\[
 \lVert z_K-z^*\rVert_2\leq \frac{r_K}{1-q}.
\]

原型逐 batch 样本计算残差，采用最坏样本上界；只有 q<1 且误差上界不超过配置容差时才标记 certified=true。

## 3. 求解与回退

1. 从上一状态 s 初始化，执行固定上限的 Picard 迭代。
2. 计算谱范数收缩上界 q、最终残差和后验误差界。
3. 认证通过：输出迭代状态。
4. 认证失败（q≥1 或残差界超限）：输出确定性的显式回退
   \[
   z_{fallback}=s+\alpha_f\tanh(As+Bx+Dm+Cc+b).
   \]
5. 输出报告字段：执行分支、收缩上界、残差、误差界、迭代次数、回退标志及梯度路径。

回退是精确计算所声明的显式映射，不伪装成隐式固定点解。后续可比较 Newton、阻尼 Newton、Broyden 与 Picard，并在每种求解器前增加可验证的线搜索/残差下降条件。

## 4. 梯度语义

当前实现对实际执行的有限 Picard 迭代或显式回退保留 PyTorch 计算图。因此梯度是该有限计算程序的精确自动微分结果；测试以中心有限差分核验输入梯度。

**当前尚未实现**：固定点隐式函数梯度的独立误差界、伴随/Neumann 求解残差证书、参数梯度误差界、双向（状态与梯度）联合认证。报告明确写入 implicit_gradient_certified=false，不得把有限迭代 autograd 称为隐式梯度认证。

下一步梯度认证候选：对 \(J=\partial F/\partial z\)，解伴随方程

\[
 (I-J^T)v=g,
\]

并对近似 \(v_K\) 的伴随残差 \(r_b=\lVert (I-J^T)v_K-g\rVert\) 给出

\[
 \lVert v_K-v^*\rVert\leq r_b/(1-q)
\]

（同样要求 \(\lVert J\rVert_2\le q<1\)）。随后还需把伴随误差传播到每个参数块的梯度误差界，并以完整反向 unroll/autograd 作为精确有限算法对照。

## 5. 多尺度统一扩展

目标形式：

\[
 h_t^{(k)}=\Phi_{\theta_k}(h_{t-1}^{(k)},x_t,m_t,c_t),
\]

其中 k 层分别承载短期状态、长期记忆、抽象表征与迭代推理。后续统一控制器输出每层求解器、迭代预算、更新频率、精度目标和记忆读写预算。跨层通信应通过受限接口与显式预算完成，不能让高层上下文泄漏未来信息。

必须单独测量：训练并行度、反向激活内存、每 token 延迟、吞吐、峰值显存、状态读写带宽、长序列信息保真及批量大小变化。常量运行状态需要在固定状态维度和固定记忆索引预算下，以增长上下文长度的实验验证；不能从递归形式直接推断 O(1) 内存。

## 6. 首轮验收

tests/test_anc_omega_dynamics.py 覆盖：
- 收缩条件下前向证书成立；
- 后验误差界覆盖高迭代参考解；
- 非收缩条件触发确定性显式回退；
- 实际执行算法的 autograd 输入梯度与中心有限差分一致；
- shape 和非有限输入校验。

本地命令：

\`\`\`bash
python -m unittest tests.test_anc_omega_dynamics -v
\`\`\`

## 7. 后续 P0 研发队列

| 顺序 | 任务 | 必须交付的证据 |
|---|---|---|
| P0-A | 隐式梯度/伴随残差认证 | 参数块梯度误差界、有限差分与完整 unroll 对照 |
| P0-B | Newton/Broyden/低秩扫描求解器 | 收敛域、失败率、迭代数、真实硬件延迟 |
| P0-C | 多尺度状态与动态记忆 | 长上下文信息保真、状态/RSS/显存随长度曲线 |
| P0-D | 与原生语言主干统一训练 | clean-checkout 端到端训练、checkpoint、独立评估 |
| P0-E | GPU/Triton 融合内核 | profiler、数值误差、吞吐、延迟、显存实测 |
| P0-F | 竞争基线 | 相同数据、参数/FLOPs、训练目标暴露量、硬件与解码协议下对照 Transformer、Mamba、RWKV、ParaRNN |

所有结果必须记录代码 SHA、数据 manifest、种子、训练目标暴露量、参数量、实际 FLOPs/硬件 profiler 结果、训练时长、峰值内存、置信区间和失败案例。未测量的指标标记为未验证。

## 8. 研究结论状态

当前仅有一个 CPU/PyTorch 可执行单尺度前向认证原型和 5 项通过的单元测试。尚无 ANC 语言模型训练、GPU kernel、Newton/Broyden 竞争、真实长上下文实验、全梯度认证或对 Transformer/Mamba/RWKV/ParaRNN 的同预算结果。该原型没有证明 ANC-Ω 的整体能力或效率优势。
