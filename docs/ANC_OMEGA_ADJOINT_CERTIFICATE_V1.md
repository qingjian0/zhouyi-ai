# ANC-Ω：收缩伴随方程残差认证 v1

状态：独立可执行数学组件；不等于完整隐式反向传播，也不代表参数梯度已获认证。

## 问题

固定点 z*=F(z*,x) 的隐式微分需要求解 (I-J^T)v=g，其中 J=∂F/∂z|z*。
若已知真实算子范数上界 ||J||₂≤q<1，则 Neumann 迭代 v(k+1)=g+J^T v(k) 是压缩映射。对近似解 vK，伴随残差 rK=||vK-J^T vK-g||₂ 满足 ||vK-v*||₂≤rK/(1-q)。

## 实现

prototype/anc_omega_adjoint.py 提供矩阵无关的 VJP 接口，不显式构造 Jacobian；当 q≥1 时拒绝认证；当迭代预算耗尽或误差界超过容差时明确报告未认证。报告同时声明参数梯度误差和浮点舍入误差尚未认证。

## 验收

tests/test_anc_omega_adjoint.py 覆盖：
- 与线性系统精确解比较，并验证后验误差界覆盖实际误差；
- 非收缩上界拒绝认证；
- 迭代预算耗尽明确报告；
- 非有限输入、非法上界与 VJP 形状校验。

命令：python -m unittest tests.test_anc_omega_adjoint -v

## 与现有 ANC-Ω 原型的关系

该组件补充 PR #775 的前向固定点证书。它只认证伴随向量求解误差，暂不计算完整模型参数梯度误差界。接入自定义 autograd backward 前，还需处理前向近似固定点导致的 Jacobian 偏差、每个参数块的导数算子范数、批次耦合及有限精度误差传播。

## 相关工作与原创性边界

Deep Equilibrium Models（Bai、Kolter、Koltun，NeurIPS 2019）已提出固定点隐式微分，并通过 VJP 迭代求解反向线性系统；Broyden/Anderson 求解器与多尺度 DEQ 也已有先例。因此本实现不主张“固定点伴随求解”本身原创。研究增量仅在于把可审计的收缩上界与伴随残差后验误差界组合成显式运行契约，并与 ANC-Ω 前向证书形成配对接口。

参考：
- https://arxiv.org/abs/1909.01377
- https://github.com/locuslab/deq
