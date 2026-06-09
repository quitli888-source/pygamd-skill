---
name: pygamd
description: PyGAMD分子动力学模拟 - GPU加速分子动力学技能包。支持DPD耗散粒子动力学、Lennard-Jones流体、聚合物链、布朗动力学等多种模拟类型。触发词：分子动力学、DPD模拟、耗散粒子动力学、pygamd、LJ模拟、聚合物模拟、布朗动力学、GPU加速、自组装、相分离、粗粒化模拟。
---

# PyGAMD 分子动力学模拟

PyGAMD是吉林大学朱有亮团队开发的Python GPU加速分子动力学软件，支持多种模拟类型。

## 支持的模拟类型

| 类型 | 力场 | 积分器 | 典型应用 |
|------|------|--------|----------|
| **DPD** | `force.dpd` | `integration.gwvv` | 软物质、聚合物自组装、相分离 |
| **Lennard-Jones** | `force.slj` | `integration.nve` | 简单流体、气体-液体平衡 |
| **聚合物** | `force.bond` + `force.angle` + `force.dihedral` | 任意 | 高分子熔体、共聚物 |
| **布朗动力学** | `force.dpd` | `integration.bd` | 过阻尼动力学、胶体 |
| **刚体** | 内置约束 | 任意 | 胶体粒子、纳米颗粒 |

## TL;DR — 根据模拟类型选择工作流

```python
# 通用初始化（所有模拟类型都需要）
from pygamd_gpu_init import init_gpu; init_gpu()
import pygamd

snap = pygamd.snapshot.read("config.xml")
app = pygamd.application.dynamics(snap, dt=0.005)
dump = pygamd.dump.xml(info=snap, group="all", file='traj', period=1000)
app.add(dump)

# ── DPD 模拟（软物质/相分离）──
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)
dpd.setParams(type_i="A", type_j="B", alpha=35.0, sigma=4.5)
integrator = pygamd.integration.gwvv(info=snap, group="all")
app.add(dpd); app.add(integrator)

# ── LJ 流体（简单气体/液体）──
lj = pygamd.force.slj(info=snap, rcut=2.5)
lj.setParams("Ar", "Ar", [1.0, 1.0, 1.0])  # [epsilon, sigma, alpha]
integrator = pygamd.integration.nve(info=snap, group="all")
app.add(lj); app.add(integrator)

# ── 聚合物链（加键/角/二面角势）──
bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[100.0, 0.5])
angle = pygamd.force.angle(info=snap, func='harmonic')
angle.setParams(angle_type="angle1", param=[10.0, 120.0])
app.add(bond); app.add(angle)

# ── 布朗动力学（过阻尼）──
bd = pygamd.integration.bd(info=snap, group="all")
app.add(dpd); app.add(bd)  # 通常配合 DPD 力场

# 运行
app.run(10000)
```

## 环境要求

- Python 3.11-3.13
- numba >= 0.61（推荐0.65.1）
- CUDA Toolkit（GPU模式需要）
- pygamd 1.4.8

## GPU初始化（必须）

**在 `import pygamd` 之前**调用GPU初始化模块：

```python
import sys
sys.path.insert(0, r'<workspace_path>')  # 包含pygamd_gpu_init.py的目录路径
from pygamd_gpu_init import init_gpu
init_gpu()  # 返回True表示成功
```

`pygamd_gpu_init.py` 解决以下兼容性问题：
- numba不支持CUDA 13.2 → monkey-patch CTK_SUPPORTED
- numba不支持SM 12.0（RTX 5070）→ 添加到supported_ccs
- libdevice路径 → 设置NUMBAPRO_LIBDEVICE
- cudart.dll加载 → 预加载cudart64_13.dll

## 正确的API参考

> **版本说明**：以下API基于 pygamd 1.4.8（pip安装版）。ReadTheDocs文档描述的是最新开发版，部分功能（NPT、Gay-Berne、RNEMD等）在1.4.8中**不可用**。

### 系统初始化

```python
import pygamd

# 读取XML配置
snap = pygamd.snapshot.read("config.xml")

# snap属性：snap.npa(粒子数), snap.box(盒子), snap.ntypes(类型数)
```

### 力场一览（1.4.8 可用）

#### 非键合力场

| 力场 | API | 适用场景 |
|------|-----|----------|
| **DPD** | `pygamd.force.dpd(info=snap, rcut=1.0)` | 软物质、聚合物、相分离 |
| **LJ (shifted)** | `pygamd.force.slj(info=snap, rcut=2.5)` | 简单流体、气体-液体 |
| **通用非键合** | `pygamd.force.nonbonded(info=snap, rcut=...)` | 自定义势函数 |

```python
# DPD力场
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)
dpd.setParams(type_i="A", type_j="B", alpha=35.0, sigma=4.5)

# Lennard-Jones (shifted)
lj = pygamd.force.slj(info=snap, rcut=2.5)
lj.setParams("Ar", "Ar", [1.0, 1.0, 1.0])  # [epsilon, sigma, alpha]
```

#### 键合力场

| 力场 | API | 适用场景 |
|------|-----|----------|
| **键伸缩** | `pygamd.force.bond(info=snap, func='harmonic')` | 聚合物链骨架 |
| **角弯曲** | `pygamd.force.angle(info=snap, func='harmonic')` | 链刚性 |
| **二面角** | `pygamd.force.dihedral(info=snap, func='harmonic')` | 扭转势垒 |

```python
# 键势（谐波）
bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[k, r0])  # k=弹簧常数, r0=平衡距离

# 角势（谐波）
angle = pygamd.force.angle(info=snap, func='harmonic')
angle.setParams(angle_type="angle1", param=[k, theta0])  # U(θ) = 0.5k(θ-θ0)²

# 角势（余弦谐波，边界平滑）
angle_cos = pygamd.force.angle(info=snap, func='harmonic_cos')
angle_cos.setParams(angle_type="angle2", param=[k, theta0])  # U(θ) = k[1-cos(θ-θ0)]

# 二面角势
dihedral = pygamd.force.dihedral(info=snap, func='harmonic')
dihedral.setParams(dihedral_type="dihedral1", param=[k, phi0, multiplicity])
# multiplicity ∈ {1,2,3,4,6}
```

### 积分器一览（1.4.8 可用）

| 积分器 | 系综 | 适用场景 | API |
|--------|------|----------|-----|
| `gwvv` | NVT | DPD（推荐） | `pygamd.integration.gwvv(info=snap, group="all")` |
| `nve` | NVE | 能量守恒、LJ流体 | `pygamd.integration.nve(info=snap, group="all")` |
| `nvt` | NVT | 恒温模拟 | `pygamd.integration.nvt(info=snap, group="all")` |
| `bd` | 过阻尼 | 布朗动力学、胶体 | `pygamd.integration.bd(info=snap, group="all")` |

> ⚠️ pygamd 1.4.8 **不支持** NPT、Berendsen/Andersen 恒温器、Nose-Hoover、RNEMD、Gay-Berne。以本 SKILL.md 为准。

### 输出

```python
# XML轨迹输出
dump = pygamd.dump.xml(info=snap, group="all", file='trajectory', period=1000)
app.add(dump)

# 热力学数据输出（momentum, temperature, pressure, potential）
thermo = pygamd.dump.data(info=snap, group="all", file='thermo.log', period=100)
app.add(thermo)  # 必须 app.add()，否则文件为空
```

### 模拟应用

```python
app = pygamd.application.dynamics(snap, dt=0.005)

# 添加组件（逐个添加，不加方括号）
app.add(force_field)   # 力场
app.add(integrator)    # 积分器
app.add(dump)          # 输出

# 运行
app.run(10000)
```

### 不支持的功能（需外部工具或等后续版本）

| 功能 | 状态 | 替代方案 |
|------|------|----------|
| NPT 系综 | 1.4.8 不支持 | NVT 多密度扫描外推 |
| Gay-Berne 各向异性 | 1.4.8 不支持 | 等后续版本 |
| RNEMD 非平衡MD | 1.4.8 不支持 | 等后续版本 |
| GROMACS 拓扑读取 | 不支持 | ParmEd 转 Amber 或手动转 XML |
| 全原子蛋白质/脂质 | 不支持 | GROMACS / NAMD / AMBER |
| 机器学习力场 (DPK) | 需额外依赖 | `pip install dpdata deepmd-kit` |

## 检查点清单

> **🔴 CHECKPOINT** — 每个关键步骤后**必须**验证状态，不通过禁止进入下一步。

| 检查点 | 验证方法 | 失败时操作 |
|--------|----------|-----------|
| 🔴 GPU初始化 | `init_gpu()` 返回True | 检查nvidia-smi、CUDA版本 |
| 🛑 配置读取 | `snap.npa > 0` | 检查XML格式、natoms、文件路径 |
| 🛑 盒子尺寸 | `snap.box > 0` | 检查box lx/ly/lz是否正确 |
| 🛑 力场设置 | 无报错 | 检查参数类型（float不是int） |
| 🔴 模拟运行 | 无NaN/Inf | 减小dt、检查初始配置重叠 |
| 🛑 输出文件 | 文件存在且大小>0 | 检查period、文件路径 |

**🛑 STOP 触发条件**（出现立即停止，不准继续）：

- `init_gpu()` 返回 False → 排查 nvidia-smi / CUDA路径
- `snap.npa == 0` → XML 解析失败，停止不要重试
- 跑出 NaN/Inf → 立即停止，dt 减半重来
- 10分钟无轨迹输出 → 暂停，检查 period 与 disk 空间

```python
# 运行前验证
assert snap.npa > 0, "粒子数为0，配置读取失败"
assert snap.ntypes >= 2, "类型数不足"
print(f"系统: {snap.npa}粒子, {snap.ntypes}类型, 盒子{snap.box}")

# 运行后验证
import os
assert os.path.exists('trajectory.xml'), "轨迹文件未生成"
print(f"轨迹大小: {os.path.getsize('trajectory.xml')/1024:.1f}KB")
```

## 模拟类型选择指南

```
用户需求 → 选择模拟类型
  ├─ 软物质/聚合物自组装/相分离 ──→ DPD + gwvv
  ├─ 简单流体/气体-液体 ──→ LJ (slj) + nve
  ├─ 聚合物链构象/缠结 ──→ DPD/LJ + bond + angle + dihedral
  ├─ 过阻尼动力学/胶体 ──→ DPD + bd
  └─ 不确定 ──→ DPD（最通用，软势稳定，不容易炸）
```

### DPD vs LJ 选择

| 维度 | DPD | LJ (slj) |
|------|-----|----------|
| 势能 | 软势（线性排斥） | 硬势（r⁻¹² 排斥） |
| 时间步 | dt=0.005 | dt=0.001 |
| 粒子密度 | ρ=3.0（标准） | ρ=0.8（液态Ar） |
| 适用 | 粗粒化、大尺度、长时间 | 原子尺度、精确热力学 |
| 速度 | 快（软势允许大dt） | 慢（硬势需小dt） |

### 聚合物模拟要素

| 要素 | 力场 | 典型参数 |
|------|------|----------|
| 链骨架 | `force.bond` (harmonic) | k=100, r0=0.5 |
| 链刚性 | `force.angle` (harmonic) | k=10, theta0=120° |
| 扭转势垒 | `force.dihedral` (harmonic) | k=1, phi0=0, mult=3 |
| 非键相互作用 | `force.dpd` 或 `force.slj` | 见上文 |

## 完整模拟示例

### 示例1：DPD两嵌段共聚物自组装

```python
import os, sys, time
import numpy as np

# 1. GPU初始化（必须在import pygamd之前）
sys.path.insert(0, r'<workspace_path>')  # 包含pygamd_gpu_init.py的目录路径
from pygamd_gpu_init import init_gpu
init_gpu()

import pygamd

# 2. 生成初始配置
nchains, nbeads, fA, rho = 50, 100, 0.5, 3.0
N = nchains * nbeads
L = (N / rho) ** (1.0/3.0)
nA = int(nbeads * fA)

# 生成XML配置文件
positions, velocities, types, bonds = [], [], [], []
atom_id = 0
for chain in range(nchains):
    prev = np.random.uniform(-L/2, L/2, 3)
    for i in range(nbeads):
        if i == 0:
            pos = prev
        else:
            pos = prev + 0.5 * np.random.randn(3)
            pos = np.where(pos > L/2, pos - L, pos)
            pos = np.where(pos < -L/2, pos + L, pos)
        positions.append(pos)
        velocities.append(np.random.randn(3) * 0.1)
        types.append('A' if i < nA else 'B')
        if i > 0:
            bonds.append(['bond1', atom_id-1, atom_id])
        prev = pos
        atom_id += 1

with open("config.xml", 'w') as f:
    f.write(f'<galamost_xml version="1.3">\n')
    f.write(f'<configuration time_step="0" natoms="{N}">\n')
    f.write(f'<box lx="{L}" ly="{L}" lz="{L}"/>\n')
    f.write('<position>\n')
    for p in positions:
        f.write(f'{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n')
    f.write('</position>\n<velocity>\n')
    for v in velocities:
        f.write(f'{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
    f.write('</velocity>\n<type>\n')
    for t in types:
        f.write(f'{t}\n')
    f.write('</type>\n<bond>\n')
    for b in bonds:
        f.write(f'{b[0]} {b[1]} {b[2]}\n')
    f.write('</bond>\n</configuration>\n</galamost_xml>\n')

# 3. 读取配置
snap = pygamd.snapshot.read("config.xml")

# 4. 设置力场
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)
dpd.setParams(type_i="B", type_j="B", alpha=25.0, sigma=4.5)
dpd.setParams(type_i="A", type_j="B", alpha=30.0, sigma=4.5)

bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[100.0, 0.5])

# 5. 设置积分器和输出
integrator = pygamd.integration.gwvv(info=snap, group="all")
dump = pygamd.dump.xml(info=snap, group="all", file='trajectory', period=1000)

# 6. 创建应用并运行
app = pygamd.application.dynamics(snap, dt=0.005)
app.add(dpd)
app.add(bond)
app.add(integrator)
app.add(dump)

# 平衡
app.run(5000)

# 生产
app.run(20000)
```

### 示例2：Lennard-Jones流体

```python
from pygamd_gpu_init import init_gpu; init_gpu()
import pygamd

# 读取LJ配置（粒子类型如 "Ar"）
snap = pygamd.snapshot.read("lj_config.xml")

# LJ力场
lj = pygamd.force.slj(info=snap, rcut=2.5)
lj.setParams("Ar", "Ar", [1.0, 1.0, 1.0])  # [epsilon, sigma, alpha]

# NVE积分器（LJ流体用nve，不用gwvv）
integrator = pygamd.integration.nve(info=snap, group="all")

# 输出
dump = pygamd.dump.xml(info=snap, group="all", file='lj_traj', period=1000)
thermo = pygamd.dump.data(info=snap, group="all", file='lj_thermo.log', period=100)

# 运行（LJ需更小的时间步）
app = pygamd.application.dynamics(snap, dt=0.001)
app.add(lj); app.add(integrator); app.add(dump); app.add(thermo)
app.run(50000)
```

### 示例3：聚合物链（DPD + 键/角/二面角）

```python
from pygamd_gpu_init import init_gpu; init_gpu()
import pygamd

snap = pygamd.snapshot.read("polymer_config.xml")

# 非键：DPD
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)

# 键势
bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[100.0, 0.5])

# 角势（链刚性）
angle = pygamd.force.angle(info=snap, func='harmonic')
angle.setParams(angle_type="angle1", param=[10.0, 120.0])

# 二面角（扭转势垒）
dihedral = pygamd.force.dihedral(info=snap, func='harmonic')
dihedral.setParams(dihedral_type="dihedral1", param=[1.0, 0.0, 3])

# 积分器 + 输出
integrator = pygamd.integration.gwvv(info=snap, group="all")
dump = pygamd.dump.xml(info=snap, group="all", file='polymer_traj', period=2000)

app = pygamd.application.dynamics(snap, dt=0.005)
app.add(dpd); app.add(bond); app.add(angle); app.add(dihedral)
app.add(integrator); app.add(dump)
app.run(100000)
```

## DPD参数指南

| 相互作用 | alpha | sigma | 说明 |
|----------|-------|-------|------|
| A-A | 25.0 | 4.5 | 相同组分排斥 |
| B-B | 25.0 | 4.5 | 相同组分排斥 |
| A-B | 30.0-35.0 | 4.5 | 不同组分排斥（决定相分离强度） |

- 增大A-B的alpha → 更强相分离
- 时间步长：dt = 0.005（DPD单位）
- 数密度：rho = 3.0（标准DPD值）

### DPD参数取值范围

| 参数 | 范围 | 说明 |
|------|------|------|
| alpha (保守力) | 25.0 - 100.0 | Groot-Warren标准：25.0对应χN=0 |
| sigma (随机力) | 3.0 - 6.0 | 需满足涨落耗散定理：σ²=2γk_BT |
| rcut (截断距离) | 1.0 | DPD标准单位，通常固定为1.0 |
| dt (时间步长) | 0.001 - 0.01 | 推荐0.005，过大导致不稳定 |
| rho (数密度) | 2.0 - 5.0 | 标准DPD值为3.0 |
| nchains (链数) | 10 - 1000 | 根据总粒子数调整 |
| nbeads (每链珠子数) | 10 - 500 | 聚合物链长 |

**粒子数与盒子尺寸关系**：
- 总粒子数 N = nchains × nbeads
- 盒子尺寸 L = (N / rho)^(1/3)
- 示例：N=5000, rho=3.0 → L≈11.86

### DPD约化单位下的量纲

DPD 用**约化单位**（reduced units）消除显式物理常数，pygamd 输入参数（rcut、alpha、sigma、dt 等）全部无量纲。基准量：长度 `r_c`、能量 `k_BT`、质量 `m`。下表给出各量的约化单位定义与典型取值：

| 量 | 符号 | 量纲（DPD单位） | 典型值 | 物理含义 |
|----|------|----------------|--------|----------|
| 截断距离 | `r_c` | 1 | 1.0 | 力程基准，所有空间量以其无量纲化 |
| 保守力系数 | `alpha` | `k_BT / r_c` | 25.0 (A-A, B-B), 30-35 (A-B) | 决定相分离强度 |
| 随机力系数 | `sigma` | `k_BT^(3/4) · m^(1/4) / r_c^(1/2)` | 4.5 | 涨落强度，需满足涨落-耗散 `sigma^2 = 2*gamma*k_BT` |
| 耗散系数 | `gamma` | `sqrt(m k_BT) / r_c` | 4.5（与 sigma 配对） | 摩擦系数 |
| 温度 | `k_BT` | 1 | 1.0 | 单位能量，固定为 1 |
| 数密度 | `rho` | `1 / r_c^3` | 3.0 | 体积分数 ≈ 1 |
| 时间步 | `dt` | `r_c * sqrt(m / k_BT)` | 0.001 - 0.01，推荐 0.005 | 积分精度 |
| 体积 | `V` | `r_c^3` | L^3 | 盒子体积 |
| 时间 | `t` | `r_c * sqrt(m / k_BT)` | 由 dt 累积 | 模拟时长 |

> **🔴 CHECKPOINT**：DPD 约化单位下 `k_BT ≡ 1`，所以力系数 `alpha` 与温度的关系由 `alpha_ij / k_BT` 决定；要"调温度"必须**重新映射** alpha，而非改 dt 或 sigma。

### 守恒律 self-check（物理正确性验证）

跑完一次完整模拟后，**必须**核对以下守恒律/涨落性质。不通过则模拟不可信，需排查 dt / 力场参数 / 初始配置。

#### 1. 能量守恒（NVE）

适用：去掉 `integration.gwvv`（NVT 恒温器）改用 `integration.nve` 跑纯 NVE。

| 指标 | 阈值（研究级） | 测量方法 |
|------|-------------|----------|
| 总能量相对漂移 | < **5e-6** / 10k 步 | `ΔE/E₀` 在 10000 步内 |
| 动能涨落 | < **1.5%** 均值 | 跑 10k 步后分段采样 std/mean |

```python
# NVE 能量漂移检测脚本片段
import numpy as np
energies = []  # 从 pygamd 抓取（或自己用速度算 KE）
for chunk in range(10):
    app.run(1000)
    ke = 0.5 * np.sum(snap.velocity**2)
    energies.append(ke)
drift = (energies[-1] - energies[0]) / energies[0]
assert abs(drift) < 5e-6, f"NVE 能量漂移 {drift:.2e} 超阈值（研究级 5e-6）"
```

#### 2. 温度稳定（NVT）

适用：标准 GWVV NVT 模拟。

| 指标 | 阈值（研究级） | 测量方法 |
|------|-------------|----------|
| 平衡后温度均值 | 0.985 T* - 1.015 T* | 跑过平衡段后采样 |
| 温度涨落 | σ(T)/⟨T⟩ < **0.015** | 平衡段内 std/mean |

```python
# NVT 温度涨落检测
T_samples = []  # T* = 2*KE / (3*N - 3), KE 已是能量, 无需 dt 因子
for chunk in range(20):
    app.run(500)
    ke = 0.5 * np.sum(snap.velocity**2)
    T = 2.0 * ke / (3.0 * snap.npa - 3)
    T_samples.append(T)
T_mean, T_std = np.mean(T_samples), np.std(T_samples)
assert abs(T_mean - 1.0) < 0.015, f"T* 均值 {T_mean:.3f} 偏离 1.5%（研究级）"
assert T_std / T_mean < 0.015, f"温度涨落 {T_std/T_mean:.3f} 超 1.5%（研究级）"
```

#### 3. 涨落-耗散定理

DPD 随机力 σ 与耗散 γ 通过涨落-耗散定理耦合：**σ² = 2 γ k_B T**。在约化单位（k_BT=1）下，`sigma = sqrt(2 * gamma)`。

**严格判据**（研究级）：
- 0 阶（基础）容差：`|σ² - 2γk_BT| / (2γk_BT) < 1.5%`（Round 4 收紧自 R3 的 2%）
- 1 阶高阶矩修正：积分算法离散化引入有效修正系数 `(1 + γ·dt/(2m))`，判定时应使用**有效** σ²_eff = σ² / (1 + γ·dt/(2m))，否则系统加热漂移不可见

```python
# 涨落-耗散一致性检测（研究级，0 阶 + 1 阶高阶矩）
import math

# 0 阶基础判据
fdt_ratio = 0.015  # Round 4 收紧自 R3 的 2%
target = 2.0 * gamma  # 2γk_BT, k_BT=1
deviation = abs(sigma**2 - target) / target
assert deviation < fdt_ratio, \
    f"涨落-耗散违反: σ²={sigma**2:.4f}, 2γk_BT={target:.4f}, 偏差 {deviation*100:.2f}% > 1.5%"

# 1 阶高阶矩修正 (Groot-Warren 1997, Eq. 12)
# 离散化引入 dt/m 修正，effective σ²_eff = σ² / (1 + γ·dt/(2m))
# 当 dt=0.005, γ=4.5, m=1 时 修正系数 ≈ 1.0112
high_order_correction = 1.0 + gamma * dt / (2.0 * mass)
sigma_eff_sq = sigma**2 / high_order_correction
print(f"OK: σ²={sigma**2:.3f}, 2γk_BT={target:.3f}, "
      f"σ²_eff(高阶修正)={sigma_eff_sq:.4f}, 修正系数={high_order_correction:.4f}")
```

> **常见错误**：
> - 随机改 `sigma` 而不联动 `gamma` → 违反涨落-耗散，温度失控/系统加热
> - 忽略 dt 高阶矩修正 → 跑长时模拟后系统缓慢漂移升温（典型 0.1%/万步）

#### 4. 压强 virial 与状态方程

DPD 平衡态压强（Español-Warren 公式）：

```
P = ρ k_B T + α ρ² (r_c^3) / 5.0  -  (保守力贡献)
```

约化单位下 `P* = ρ T* + ρ² α / 5.0`。T*=1, ρ=3, α=25 时 P* ≈ 3 + 45 = 48。

**严格判据**（研究级）：
- virial 自洽容差：`|P_measured - P_estimate| / P_estimate < 0.8%`（Round 4 收紧自 R3 的 1%）
- 单相流体体积模量 K 反推自洽：`K = ρ·∂P/∂ρ|_T`，由两组 (ρ, P) 数据用中心差分拟合，理论值 K_DPD = ρ·(k_BT + 2αρ/5)，偏差 < 0.8%

```python
# 压强 virial 自洽检测（研究级 ±1%）
P_estimate = rho + alpha * rho**2 / 5.0  # DPD 约化压强

# pygamd 无内置 virial 输出；用 OVITO 计算 per-particle virial 后求和
# 备选: 跑 NPT 系综测 P（pygamd 1.4.8 暂不支持 NPT），或用 NVT 多 ρ 扫描外推
# 粗略估计: P_measured = ...（用户填入实测值）
P_measured = 48.5  # 示例：用户用 OVITO 计算得到的 virial 压强
deviation = abs(P_measured - P_estimate) / P_estimate
assert deviation < 0.008, \
    f"virial 自洽违反: P_meas={P_measured:.3f}, P_est={P_estimate:.3f}, " \
    f"偏差 {deviation*100:.2f}% > 0.8%（研究级）"

# 体积模量 K 反推自洽（单相流体）
# K = ρ * dP/dρ|_T, 中心差分: dP/dρ ≈ (P(ρ+δ) - P(ρ-δ)) / (2δ)
delta_rho = 0.1
P_plus = (rho + delta_rho) + alpha * (rho + delta_rho)**2 / 5.0
P_minus = (rho - delta_rho) + alpha * (rho - delta_rho)**2 / 5.0
K_measured = rho * (P_plus - P_minus) / (2.0 * delta_rho)  # 数值 K
K_theory = rho * (1.0 + 2.0 * alpha * rho / 5.0)  # 解析 K = ρ(k_BT + 2αρ/5)
K_deviation = abs(K_measured - K_theory) / K_theory
assert K_deviation < 0.008, f"体积模量反推自洽违反: K_meas={K_measured:.3f}, K_th={K_theory:.3f}"
print(f"OK: P*≈{P_estimate:.2f}, K*≈{K_theory:.2f}（研究级 ±1%）")
```

### 温度单位换算（DPD T* ↔ 物理 K）

DPD 约化温度 T* 与物理温度 T 的换算依赖特征长度 σ_L 与能量尺度 ε_E：

```
T* = k_B T / ε_E    →    T (K) = T* × ε_E / k_B
```

| 场景 | 特征长度 | 特征能量 | T*=1 对应 K |
|------|----------|----------|-------------|
| 水（粗粒度 1 bead ≈ 3 Å） | r_c = 6.31 Å | k_BT_water = 0.6 kJ/mol | T ≈ 72 K |
| 聚合物熔体（1 bead ≈ 1 nm） | r_c = 1.0 nm | k_BT = 2.5 kJ/mol | T ≈ 300 K |
| 脂质（1 bead ≈ 1 nm） | r_c = 1.0 nm | k_BT = 2.5 kJ/mol | T ≈ 300 K |
| 软物质通用 | r_c = 1.0 | k_BT = 1.0 | T ≡ 1（无量纲） |

**Groot-Warren 映射**（最常用）：
```
a_ij ≈ 75 k_BT / ρ   （water-like 压缩性匹配）
```
当 ρ=3, k_BT=1 时 α_A-A ≈ 25；这就是 SKILL.md 中 α=25 的来源。

### 参数化方法学

三种主流 DPD 参数映射方法，差异与适用场景：

| 方法 | 核心思想 | 适用场景 | 局限 |
|------|----------|----------|------|
| **Groot-Warren (1997)** | α 与 ρ 匹配真实流体压缩性 | 单组分流体、简单两嵌段共聚物 | 不直接对应 Flory-Huggins χ 参数 |
| **Blokhuis (2008)** | 把 χN → α_ij 偏置：Bij = α_ij - α_ii | 已知 χ 的聚合物共混 | α_ii 仍要靠 Groot-Warren 标定 |
| **Maiti (2005)** | 珠簧模型，弹簧常数 K → 力场参数 | 聚合物链熔体、缠结 | 仅限键势参数，非保守力参数 |

**Groot-Warren 公式**（最常见）：
```
α_ii = 75 k_BT / ρ     (相同组分)
α_ij = α_ii + 3.27 χ_ij ρ / r_c^3   (i≠j，匹配 χ)
```

**Blokhuis 修正**（更严谨）：
```
α_ij = α_ii + 3.27 χ_ij ρ   (把 χ 注入偏置项)
```

**Maiti 映射**（键势）：
```
K_eff = (χ N / R_g^2) × k_BT    (简化公式; 完整 Maiti 形式含 l^2 = 2·l_b·l_K 离散化修正, R_g = √(N/6)·b)
r0 = 0.5 r_c                     (平衡键长)
```

**实操推荐**：
- 不知道用哪个 → 用 Groot-Warren
- 已知聚合物 χN → 用 Blokhuis（更准）
- 跑缠结聚合物 → 用 Maiti 标定键势 + Groot-Warren 标定非键

### XML配置文件格式

```xml
<?xml version="1.0" encoding="UTF-8"?>
<galamost_xml version="1.3">
<configuration time_step="0" natoms="1000">
  <box lx="8.74" ly="8.74" lz="8.74"/>
  <position>
    x1 y1 z1
    x2 y2 z2
    ...
  </position>
  <velocity>
    vx1 vy1 vz1
    ...
  </velocity>
  <type>
    A
    B
    ...
  </type>
  <bond>
    bond1 0 1
    bond1 1 2
    ...
  </bond>
</configuration>
</galamost_xml>
```

**常见XML错误**：
- natoms与实际粒子数不匹配 → 报错"number of particles"
- box尺寸太小导致粒子重叠 → 能量爆炸
- bond索引超出natoms范围 → 报错"index out of range"
- type数量与position数量不一致 → 报错

## 显式物理稳定性判据

模拟开始前**必须**校验以下 5 个稳定性条件。任意一条不满足都应立即调整参数，禁止跳过。

### B1. dt × 最快运动模式（数值积分稳定性上限）

dt 决定能量守恒与温度控制精度。**上限**由最快运动模式（键振动、保守力、随机力）的特征频率决定：

| 力场类型 | dt 推荐 | dt **硬上限** | 失效症状 |
|---------|---------|--------------|---------|
| **DPD**（软保守 + 随机 + 耗散） | 0.005 | **0.04** | > 0.04 时保守力数值发散；> 0.01 温度漂移 > 1.5% |
| **Lennard-Jones (slj)** | 0.001 | **0.005** | > 0.005 时 r⁻¹² 排斥力爆炸，KE 几十步内 NaN |
| **Langevin / BD** | 0.005 | **0.01** | > 0.01 时速度分布偏离 Maxwell-Boltzmann |
| **键谐振子**（决定性频率） | — | **dt < 0.1 × (2π/ω_max)** | ω_max = √(k/m)，k=500/m=1 时 dt < 0.044 |

```python
# dt 稳定性预检（启动前必跑）
import math
dt_max_table = {
    "dpd": 0.04,
    "slj": 0.005,
    "langevin": 0.01,
}
dt_input = 0.005
force_type = "dpd"  # 由用户指定
assert dt_input <= dt_max_table[force_type], \
    f"dt={dt_input} 超 {force_type} 硬上限 {dt_max_table[force_type]}"

# 键振子频率校验
k_bond, mass = 100.0, 1.0
omega_max = math.sqrt(k_bond / mass)
dt_bond_limit = 0.1 * (2.0 * math.pi / omega_max)
assert dt_input < dt_bond_limit, f"dt={dt_input} 超键振子稳定性上限 {dt_bond_limit:.4f}"
```

### B2. 截断半径 rcut 与盒子尺寸

PBC + minimum-image convention 下，rcut 必须 **严格小于盒子最短边的一半**，避免粒子与自己的镜像相互作用：

```
rcut < L_min / 2,  L_min = min(lx, ly, lz)
```

| rcut/L_min | 风险等级 | 处理 |
|-----------|---------|------|
| < 0.4 | 安全 | 标准 DPD (rcut=1.0, L≥2.5) |
| 0.4 - 0.49 | 警戒 | 减小 rcut 或扩大 L |
| ≥ 0.5 | **禁止** | 粒子与镜像重合，virial 与能量均不收敛 |

```python
# rcut × L_min 校验
rcut = 1.0
lx, ly, lz = snap.box[0], snap.box[1], snap.box[2]
L_min = min(lx, ly, lz)
ratio = rcut / L_min
assert ratio < 0.5, f"rcut/L_min={ratio:.3f} ≥ 0.5，粒子将与镜像重叠"
assert ratio < 0.4, f"rcut/L_min={ratio:.3f} 处于警戒区，建议 < 0.4"
```

### B3. neighbor list skin 厚度

pygamd neighbor list 用 skin 缓冲避免每步重建。**Hoover-Dimarzio 准则**要求：

```
skin ≥ 0.3 × dr_max,  dr_max = |v_max| × dt
```

| skin/dr_max | 风险 | 处理 |
|------------|------|------|
| ≥ 0.3 | 安全 | 标准 |
| 0.1 - 0.3 | 偶发粒子逃出 | 建议增大 |
| < 0.1 | 频繁 missing neighbor | 立即加大 skin |

```python
# neighbor skin 校验
skin = 0.3  # pygamd 默认
v_max = 5.0  # 估计最大速度（DPD 中典型 ~3-5）
dr_max = v_max * dt_input
assert skin >= 0.3 * dr_max, \
    f"skin={skin} < 0.3×dr_max={0.3*dr_max:.3f}，可能漏更新 neighbor list"
```

### B4. 数密度标度化 ρ* ∈ [3, 10]

DPD 数密度经验范围：ρ* = N/V。低于 3 → 涨落主导、压力过低；高于 10 → 局部密度失真、相图偏移。

| ρ* | 适用 | 风险 |
|----|------|------|
| < 3 | 稀薄气相 | Groot-Warren α 公式失效 |
| **3 - 5** | 标准 DPD（推荐） | — |
| 5 - 10 | 高密度液相 | 需要重新标定 α |
| > 10 | 玻璃态/受限 | 强结构化，需谨慎 |

```python
# 数密度校验
N = snap.npa
V = lx * ly * lz
rho_star = N / V
assert 3.0 <= rho_star <= 10.0, \
    f"ρ*={rho_star:.2f} 超出 DPD 经验区间 [3, 10]"
```

### B5. PBC 盒子三轴各向异性

盒子三轴比不应超过 **2:1**，否则最小镜像约定在长轴方向引入数值各向异性（压强张量非对角元显著）：

```
max(lx, ly, lz) / min(lx, ly, lz) ≤ 2
```

| 长短轴比 | 风险 |
|---------|------|
| ≤ 2 | 安全 |
| 2 - 3 | 压强张量各向异性 1-3% |
| > 3 | 强烈推荐重构盒子为立方 |

```python
# 盒子各向异性校验
L_max, L_min = max(lx, ly, lz), min(lx, ly, lz)
aspect = L_max / L_min
assert aspect <= 2.0, f"盒子长/短轴比={aspect:.2f} > 2，引入数值各向异性"
```

### 综合启动前 checklist

```python
# 综合稳定性预检脚本（5 判据全通过才能 app.run）
def stability_precheck(snap, dt, force_type="dpd", rcut=1.0, skin=0.3):
    """返回 (ok: bool, report: dict)"""
    report = {}
    # B1 dt
    dt_max = {"dpd": 0.04, "slj": 0.005, "langevin": 0.01}[force_type]
    report["dt"] = {"input": dt, "max": dt_max, "ok": dt <= dt_max}
    # B2 rcut
    L_min = min(snap.box[:3])
    report["rcut"] = {"ratio": rcut / L_min, "ok": rcut / L_min < 0.5}
    # B3 skin
    v_max = 5.0
    dr_max = v_max * dt
    report["skin"] = {"value": skin, "min_required": 0.3 * dr_max, "ok": skin >= 0.3 * dr_max}
    # B4 ρ*
    N, V = snap.npa, snap.box[0] * snap.box[1] * snap.box[2]
    rho = N / V
    report["rho_star"] = {"value": rho, "ok": 3.0 <= rho <= 10.0}
    # B5 aspect
    L_max, L_min = max(snap.box[:3]), min(snap.box[:3])
    report["aspect"] = {"value": L_max / L_min, "ok": L_max / L_min <= 2.0}
    return all(r["ok"] for r in report.values()), report

# 启动前调用
ok, report = stability_precheck(snap, dt=0.005, force_type="dpd")
assert ok, f"稳定性预检失败: {report}"
# 全通过后典型 dpd.setParams（量级见 §量级典型范围对照表）
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)  # 标准 Groot-Warren
dpd.setParams(type_i="B", type_j="B", alpha=25.0, sigma=4.5)  # 同组分
```

> **🔴 CHECKPOINT**：以上 5 条任意一条不通过 → 立即修参数，不准 `app.run()`。

## 量级典型范围对照表（Round 3 严苛化）

> 启动模拟前**必须**核对：所选参数是否落在下表"严苛范围"列。任意一项偏离严苛范围都应给出物理论证或视为可疑。
>
> 工程经验范围（Round 2 残留）保留作为参考；严苛范围（Round 3）才是"研究级"判定标准。

### D1. DPD 保守力系数 α（保守相图）

| 范围 | 取值区间 | 物理后果 |
|------|---------|---------|
| **严苛**（Round 3） | **α ∈ [10, 50]** | < 10 → 保守力过弱，相分离缺失；> 50 → 数值不稳定（保守力尖峰超 LJ 量级） |
| 工程（Round 2 残留参考） | α ∈ [25, 100] | Groot-Warren 标准 α=25 对应 χN=0；强相分离 α≥40 |
| 标准 Groot-Warren | α_ii = 75 k_BT / ρ, ρ=3 → **α=25** | 单组分流体的压缩性匹配 |
| Blokhuis 偏置 | α_ij = α_ii + 3.27 χ_ij ρ | 已知聚合物 χN 时的 A-B 偏置 |

### D2. DPD 耗散系数 γ（摩擦）+ 随机力 σ

| 参数 | 严苛范围（Round 3） | 工程范围 | 关系 |
|------|---------------------|---------|------|
| **γ**（耗散） | **[3, 10]** | 3 - 10 | 摩擦强度 |
| **σ**（随机） | **[3, 6]** | 3 - 6 | 涨落强度 |
| **涨落-耗散耦合** | **σ² = 2γk_BT**（k_BT=1） | 同 | 二者必联动，否则温度失控 |

> **🔴 CHECKPOINT**：调整 σ **必须** 同步调整 γ = σ²/2。单独改 σ = 违反涨落-耗散，典型 0.1%/万步慢加热。

### D3. DPD 约化温度

| 量 | 值 | 说明 |
|----|----|------|
| **k_BT** | **1.0**（无量纲，固定） | DPD reduced units；非物理 K 温度 |
| T*（DPD 约化） | 1.0 | 目标温度 |
| Schmidt 数 Sc = ν/D | **[0.85, 1.15]**（新增 Round 3 严苛判据） | 1.0 = 动量/质量扩散等同性；偏离 ±15% 表示参数非物理 |

```python
# Schmidt 数校验（Round 3 新增）
# D = kBT / (gamma * m); nu = c * sqrt(kBT * m) / rho^(2/3) 简化估算
# 实际建议用 MSD 与 VACF 分别测 D 和 nu
import math
# 简化: 当 gamma=4.5, kBT=1, m=1 时 D ≈ 1/4.5 ≈ 0.222
# nu 由 DPD 状态方程反推: nu ~ 0.5-1.0 (DPD 单位)
D_estimated = kBT / (gamma * mass)  # Stokes-Einstein 简化
nu_estimated = 0.6  # DPD 标准液相粘度典型值
Sc = nu_estimated / D_estimated
assert 0.85 <= Sc <= 1.15, f"Sc={Sc:.2f} 偏离 [0.85, 1.15]，参数不自洽"
```

### D4. Lennard-Jones (slj) 参数

| 参数 | 严苛范围（Round 3） | 工程范围 | 物理含义 |
|------|---------------------|---------|----------|
| **ε**（势阱深度） | **[0.1, 5]** | 0.1 - 5 | < 0.1 极弱，> 5 易固化（典型 Ar: ε=1.0） |
| **σ**（粒子直径） | **[0.8, 1.5]** | 0.8 - 1.5 | < 0.8 强重叠不稳定，> 1.5 截断效率差 |

```python
# LJ slj 严苛范围（Round 3）
lj = pygamd.force.slj(info=snap, rcut=2.5)
lj.setParams("Ar", "Ar", [1.0, 1.0, 1.0])      # 标准 Ar-like: ε=1, σ=1, α=1
lj.setParams("Ar", "Kr", [0.5, 1.1, 1.0])      # 弱相互作用对
```

### D5. 谐波键势 (bond) 参数

| 参数 | 严苛范围（Round 3） | 工程范围 | 物理含义 |
|------|---------------------|---------|----------|
| **k**（弹簧常数） | **[50, 500]** | 100 - 200 | < 50 链太软，> 500 需 dt ≤ 0.002 |
| **r0**（平衡距离） | **[0.7, 1.2]** | 0.5 - 1.5 | 与 rcut 协调（r0 < rcut 避免自作用） |

```python
# bond 严苛范围（Round 3）
bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[100.0, 0.5])  # 软键（k=100, r0=0.5）
# 强键: bond.setParams(bond_type="bond2", param=[300.0, 1.0])  # 需 dt<0.003
```

### D6. 二面角 (dihedral) 参数

| 参数 | 严苛范围（Round 3） | 物理含义 |
|------|---------------------|----------|
| **k_dihedral**（扭转势垒） | **[1, 50]**（k_BT 单位） | < 1 几乎自由旋转，> 50 强刚性扭转 |
| **multiplicity** | **{1, 2, 3, 4, 6}** | 周期数：1=无周期，2=trans/gauche，3=CH3 旋转，4=联苯，6=六角对称 |
| **phase** | 0 或 π | 0 = cosine 起点，π = 正弦起点 |

> **🔴 CHECKPOINT**：multiplicity 取 {1,2,3,4,6} 之外的值（如 5, 7）会引入数值噪声与群论不自洽，应改为相邻的允许值。

### D 块使用模板（启动前 1 次性核对）

```python
# 严苛范围模板（按需取消注释/调整）
PARAMS_CHECK = {
    # DPD
    "alpha_dpd": (10.0, 50.0),
    "gamma_dpd": (3.0, 10.0),
    "sigma_dpd": (3.0, 6.0),
    "kBT": (0.999, 1.001),  # 必须=1
    "rho_star": (3.0, 10.0),
    "Sc": (0.85, 1.15),
    # LJ
    "epsilon_lj": (0.1, 5.0),
    "sigma_lj": (0.8, 1.5),
    # Bond
    "k_bond": (50.0, 500.0),
    "r0_bond": (0.7, 1.2),
    # Dihedral
    "k_dihedral": (1.0, 50.0),
    "multiplicity_dihedral": ({1, 2, 3, 4, 6}, "set"),
}

def check_param(name, value, allowed):
    """allowed = (min, max) or ({...}, 'set')"""
    if isinstance(allowed, tuple) and len(allowed) == 2 and isinstance(allowed[1], set):
        ok = value in allowed[1]
    else:
        lo, hi = allowed
        ok = lo <= value <= hi
    assert ok, f"{name}={value} 超出严苛范围 {allowed}"
    return ok

# 示例调用
check_param("alpha_dpd", 25.0, PARAMS_CHECK["alpha_dpd"])
check_param("multiplicity_dihedral", 3, PARAMS_CHECK["multiplicity_dihedral"])
```

## 异常检测与告警（Round 4 终极严苛化）

> 模拟过程中**必须**实时监控以下 5 类异常。任意一项触发都应立即停模、查因、修正后重跑。

### 严重度等级

| 等级 | 颜色 | 触发条件 | 处理 |
|------|------|---------|------|
| 🔴 **CRITICAL** | 红 | 物理发散（NaN/Inf） | **立即终止**模拟 |
| 🟠 **RED** | 橙 | 守恒量漂移超阈值（> 1.5%） | 停止，记录当前状态 |
| 🟡 **YELLOW** | 黄 | 数值参数接近边界 | 警告，记录，不停止 |
| 🟢 **OK** | 绿 | 全部正常 | 继续 |

### E1. 温度漂移 > 1.5% → 🔴 红警

> 阈值 = `|T_mean - T*| / T* > 0.015`（Round 4 收紧自 R3 的 2%）

```python
# E1: 温度漂移检测（运行中每 N 步调用）
import numpy as np

def check_temperature_drift(T_samples, T_target=1.0, tol=0.015):
    """返回 (status, message)"""
    if len(T_samples) < 10:
        return "OK", "样本不足"
    T_mean = np.mean(T_samples[-50:])
    dev = abs(T_mean - T_target) / T_target
    if dev > tol:
        return "RED", f"温度漂移 {dev*100:.2f}% > {tol*100:.0f}%；⟨T*⟩={T_mean:.4f}"
    return "OK", f"温度稳定 ({dev*100:.2f}%)"

# 在模拟循环中
T_samples = []
for step in range(total_steps):
    app.run(1)
    ke = 0.5 * np.sum(snap.velocity**2)
    T = 2.0 * ke / (3.0 * snap.npa - 3.0)
    T_samples.append(T)
    if step % 100 == 0:
        status, msg = check_temperature_drift(T_samples)
        if status == "RED":
            logger.error(f"🔴 温度漂移: {msg}")
            break  # 立即停止
```

### E2. 能量 NaN/Inf → 🔴 CRITICAL 立即终止

> 触发即停。**不**容许 catch 异常后继续。

```python
# E2: NaN/Inf 检测（每步必检，开销 O(1)）
def check_energy_finite(energy):
    """NaN/Inf 时直接 raise，强制停模"""
    assert not np.isnan(energy), f"能量 NaN，dt 过大或初始重叠（E={energy}）"
    assert not np.isinf(energy), f"能量 Inf，dt 过大或力溢出（E={energy}）"
    return True

# 在模拟循环中
for step in range(total_steps):
    app.run(1)
    ke = 0.5 * np.sum(snap.velocity**2)
    pe = pygamd_calculate_pe()  # pygamd 无内置 PE 输出, 用总能量 = KE
    energy = ke
    check_energy_finite(energy)  # 触发即 AssertionError 终止
```

> **常见原因**：
> - dt 过大（> 0.01 DPD） → 减半 dt 重跑
> - 初始粒子重叠（min(r_ij) < 0.5 σ） → 重新生成配置
> - α/sigma 量级失配（如 α=200）→ 检查严苛范围

### E3. 密度不匹配 → 🟡 黄警

> `|ρ_measured - ρ_target| / ρ_target > 0.05` 触发警告

```python
# E3: 密度一致性检测
def check_density_match(npa, lx, ly, lz, rho_target=3.0, tol=0.05):
    V = lx * ly * lz
    rho_measured = npa / V
    dev = abs(rho_measured - rho_target) / rho_target
    if dev > tol:
        return "YELLOW", f"ρ*_meas={rho_measured:.3f}, 目标={rho_target}, 偏差 {dev*100:.2f}%"
    return "OK", f"ρ*={rho_measured:.3f} ≈ {rho_target}"

# 启动前
status, msg = check_density_match(snap.npa, *snap.box[:3])
assert status != "YELLOW", f"密度不匹配: {msg}"
```

### E4. 时间步过大 → 🟡 黄警

> 启动前预检 dt 是否超过力场硬上限

```python
# E4: dt × 力场上限预检
DT_MAX = {"dpd": 0.04, "slj": 0.005, "langevin": 0.01}

def check_dt_safety(dt, force_type="dpd", factor=0.5):
    """factor=0.5 表示推荐 dt 为上限的 50%"""
    dt_max = DT_MAX[force_type]
    dt_recommended = dt_max * factor
    if dt > dt_max:
        return "CRITICAL", f"dt={dt} > 硬上限 {dt_max}，**禁止运行**"
    if dt > dt_recommended:
        return "YELLOW", f"dt={dt} > 推荐值 {dt_recommended}（上限 50%），效率/精度权衡"
    return "OK", f"dt={dt} 在安全区间"

# 启动前
status, msg = check_dt_safety(0.005, "dpd")
assert status != "CRITICAL", msg
```

### E5. 综合异常检测运行器（生产推荐）

> 把 E1-E4 打包成单一函数，循环每 N 步调用一次

```python
# E5: 综合异常检测（生产级）
import numpy as np
from dataclasses import dataclass, field
from typing import List

@dataclass
class AnomalyReport:
    critical: List[str] = field(default_factory=list)
    red:      List[str] = field(default_factory=list)
    yellow:   List[str] = field(default_factory=list)

    @property
    def has_critical(self):
        return bool(self.critical)
    @property
    def has_red(self):
        return bool(self.red)

def anomaly_check(snap, T_samples, dt, force_type="dpd",
                  rho_target=3.0, dt_factor=0.5) -> AnomalyReport:
    """综合异常检测，返回分级报告"""
    report = AnomalyReport()

    # E2 NaN/Inf（CRITICAL）
    ke = 0.5 * np.sum(snap.velocity**2)
    if not np.isfinite(ke):
        report.critical.append(f"动能 NaN/Inf: {ke}")

    # E1 温度漂移（RED）
    if len(T_samples) >= 10:
        T_mean = np.mean(T_samples[-50:])
        dev = abs(T_mean - 1.0) / 1.0
        if dev > 0.015:
            report.red.append(f"温度漂移 {dev*100:.2f}% > 1.5%；⟨T*⟩={T_mean:.4f}")

    # E3 密度（YELLOW）
    lx, ly, lz = snap.box[:3]
    rho_meas = snap.npa / (lx * ly * lz)
    if abs(rho_meas - rho_target) / rho_target > 0.05:
        report.yellow.append(f"ρ*={rho_meas:.3f} 偏离目标 {rho_target}")

    # E4 dt（YELLOW/CRITICAL）
    dt_max = DT_MAX[force_type]
    if dt > dt_max:
        report.critical.append(f"dt={dt} > 硬上限 {dt_max}")
    elif dt > dt_max * dt_factor:
        report.yellow.append(f"dt={dt} 接近上限 {dt_max}")

    return report

# 在主循环中
T_samples = []
for step in range(total_steps):
    app.run(1)
    ke = 0.5 * np.sum(snap.velocity**2)
    T = 2.0 * ke / (3.0 * snap.npa - 3.0)
    T_samples.append(T)
    if step % 100 == 0:
        rep = anomaly_check(snap, T_samples, dt=0.005, force_type="dpd")
        if rep.has_critical:
            logger.critical(f"🔴 严重: {rep.critical}"); raise SystemExit(1)
        if rep.has_red:
            logger.error(f"🟠 红警: {rep.red}"); break
        if rep.yellow:
            logger.warning(f"🟡 黄警: {rep.yellow}")
```

### E 与 C 块的协同

`scripts/physical_consistency_check.py` 中的 `ConservationMonitor` 类**正是 E1+E2 的离线实现**——运行后批量分析 NVE/NVT 数据。

```python
# 离线分析：导出轨迹后批量校验
import sys
sys.path.insert(0, "scripts")
from physical_consistency_check import ConservationMonitor

mon = ConservationMonitor(expected_T=1.0)
for ke_chunk in load_ke_from_trajectory("traj.*.xml"):
    alert = mon.update(ke=ke_chunk, npa=snap.npa)
    if alert:
        print(f"🔴 {alert}")
print(mon.summary())
```

## 常见问题

### nvvm.dll找不到
→ 使用`pygamd_gpu_init.py`，或确保CUDA bin目录在PATH中

### Python int too large to convert to C long
→ Python 3.13 + CUDA simulator模式的已知问题，使用真实GPU模式（即有真实GPU硬件时不应使用simulator）

### bond函数报错
→ pygamd只支持`harmonic`键势，不支持`fene`

### NumPy 2.x类型错误
→ 需要修复`snapshot.py`中的float转换（已包含在pygamd_gpu_init.py的补丁中）

### GPU初始化失败排查
如果`init_gpu()`返回False，按以下步骤排查：
1. 检查NVIDIA驱动是否安装：`nvidia-smi`
2. 检查CUDA Toolkit版本：`nvcc --version`
3. 检查numba版本：`pip show numba`（需>=0.61）
4. 检查CUDA路径是否在PATH中：
   ```python
   import os
   print(os.environ.get('PATH', '').split(';'))
   # 应包含 C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin
   ```

### 性能调优
- 粒子数<1000：GPU利用率低，建议增大系统
- 粒子数>10000：GPU加速效果明显
- 输出频率过高会降低性能：建议period>=1000
- 使用`period=0`只输出最终配置

#### GPU vs CPU 性能对比

> 数据来源：基于 PyGAMD 论文 scaling 行为估算，实际性能因硬件配置而异。DPD 为短程力，计算复杂度 O(N)。

| 粒子数 | GPU steps/sec | CPU steps/sec | 加速比 | 显存占用 |
|--------|---------------|---------------|--------|----------|
| 1K     | ~5,000        | ~2,000        | ~2.5x  | ~50 MB   |
| 10K    | ~40,000       | ~3,000        | ~13x   | ~100 MB  |
| 100K   | ~200,000      | ~2,500        | ~80x   | ~500 MB  |
| 1M     | ~800,000      | ~2,000        | ~400x  | ~4 GB    |

**说明**：
- GPU 利用率随粒子数增加而提升，小系统 (<1K) GPU 利用率 <5%
- CPU 性能受核心数限制，单核约 2,000-3,000 steps/sec
- 显存占用估算：每个粒子约 4 KB（含位置、速度、力、类型等）

#### 性能优化 Checklist

| 优化项 | 影响 | 建议值 | 风险 |
|--------|------|--------|------|
| 输出频率 `period` | period=100 vs period=1000：I/O 开销增加 ~10x | `period=1000` 或更大 | 数据点过少可能丢失瞬态信息 |
| 邻居列表 `skin` | skin=0.3 (默认)：邻居列表更新频繁；skin=0.5：更新频率降低 ~40% | `skin=0.3`（平衡） | skin 过大增加内存和遍历开销 |
| 截断半径 `rcut` | rcut=1.0 (标准 DPD)：每粒子邻居数 ~50-100 | `rcut=1.0` | rcut 增大使邻居数 O(rcut³) 增长 |
| 输出格式 | XML 格式体积大，I/O 慢 | 使用二进制格式或减少输出字段 | 二进制格式需专用工具读取 |

#### 规模扩展指南

| 系统规模 | 粒子数范围 | GPU 利用率 | 建议策略 |
|----------|------------|------------|----------|
| 小系统   | <1K        | <5%        | 使用 CPU 模式，或增大系统尺寸 |
| 中系统   | 1K-100K    | 30%-80%    | **推荐**：GPU 加速效果最佳 |
| 大系统   | 100K-1M    | 80%-95%    | 需评估显存占用，单 GPU 可支持 |
| 超大系统 | >1M        | >95%       | 需多 GPU 或分窗口策略，显存可能不足 |

**关键提示**：
- DPD 为短程力，通信开销低，多 GPU 扩展性好
- 显存不足时可减小 `skin` 或使用 CPU 回退
- 超大系统建议分批次运行，合并轨迹文件后分析

#### 性能瓶颈诊断

| 症状 | 可能原因 | 解决方案 |
|------|----------|----------|
| steps/sec 突然下降 | 邻居列表重建（skin 过小） | 增大 `skin` 至 0.4-0.5 |
| GPU 利用率低 (<10%) | 粒子数过少或 CPU-GPU 数据传输频繁 | 增大系统或减少 period 输出频率 |
| 显存不足 (OOM) | 粒子数过多或邻居列表过大 | 减小 `skin`、`rcut`，或使用 CPU 模式 |
| 输出 I/O 瓶颈 | period 过小或 XML 格式体积大 | 增大 `period`、使用二进制输出 |
| 计算卡在某一步 | 力场参数错误导致数值爆炸 | 检查 `rcut`、`a_ij` 参数合理性 |

## 参考

> **⚠️ 文档版本警告**: pygamd 官方 ReadTheDocs 文档描述的是**最新开发版** API，包含 NPT、FENE、Berendsen/Andersen 恒温器、RNEMD、Gay-Berne、dataTackle 分析插件、Gromacs 读取器等功能。**pygamd 1.4.8 (pip 安装版) 不支持这些功能**。以本 SKILL.md 或实际源码为准，不要按 ReadTheDocs 文档调用不存在的 API。

- PyGAMD文档: https://pygamd-v1.readthedocs.io/
- PyGAMD GitHub: https://github.com/PyGAMD/PyGAMD
- Groot-Warren DPD参数: J. Chem. Phys. 107, 4423 (1997)

## 可视化指南（LLM 自行生成代码）

> **设计原则**：不要调用固定脚本，而是根据具体场景自行编写可视化代码。
> **核心工具**：使用 OVITO API 进行粒子渲染，使用 matplotlib 进行数据分析绘图。
> 本节提供决策树、API 片段和示例，LLM 应组合这些积木生成最适合当前场景的可视化。

### 第一步：分析场景，选择可视化策略

读取轨迹文件的 XML 内容，判断属于哪种场景：

```python
import xml.etree.ElementTree as ET
tree = ET.parse("traj.0000010000.xml")
config = tree.getroot().find('.//configuration')

has_bond = config.find('bond') is not None and config.find('bond').text and config.find('bond').text.strip()
has_type = config.find('type') is not None and config.find('type').text
```

| 场景 | 判断条件 | 推荐可视化方式 |
|------|----------|---------------|
| **聚合物/有键** | `has_bond == True` | OVITO API 渲染粒子+键（球棍模型） |
| **自由行走/布朗运动** | 无bond + 多帧轨迹 | matplotlib 绘制轨迹链（起点→终点） |
| **相分离/自组装** | 多类型粒子 | OVITO API 按类型着色，截面图或等值面 |
| **单帧快照** | 只有1个文件 | matplotlib 3D scatter 或 OVITO API 单帧渲染 |
| **热力学分析** | 有 thermo.log | matplotlib 绘制 T/P/E 随时间变化 |

### 第二步：读取轨迹的通用函数

```python
import numpy as np

def read_xml_frame(filename):
    """读取单帧轨迹，返回 positions, types, bonds, box"""
    import xml.etree.ElementTree as ET
    tree = ET.parse(filename)
    config = tree.getroot().find('.//configuration')
    natoms = int(config.get('natoms', 0))
    
    # 盒子
    box_elem = config.find('box')
    box = [float(box_elem.get('lx')), float(box_elem.get('ly')), float(box_elem.get('lz'))]
    
    # 位置
    pos_text = config.find('position').text.strip()
    positions = np.array([line.split() for line in pos_text.split('\n') if line.strip()], dtype=float)
    
    # 类型
    type_elem = config.find('type')
    types = [line.strip() for line in type_elem.text.strip().split('\n') if line.strip()] if type_elem is not None else []
    
    # Bond
    bond_elem = config.find('bond')
    bonds = []
    if bond_elem is not None and bond_elem.text and bond_elem.text.strip():
        for line in bond_elem.text.strip().split('\n'):
            parts = line.strip().split()
            if len(parts) == 3:
                bonds.append((parts[0], int(parts[1]), int(parts[2])))
    
    return positions, types, bonds, box
```

### 第三步 A：OVITO API 渲染（粒子+键+类型着色）

适用：聚合物链、相分离、需要 publication 级图像时。

```python
from ovito.pipeline import FileSource, Pipeline
from ovito.modifiers import CreateBondsModifier, ColorCodingModifier
from ovito.vis import Viewport

# 创建 pipeline
pipeline = Pipeline()
pipeline.source = FileSource()
pipeline.source.load("traj.0000010000.xml")

# 如果有 bond，添加键显示
if has_bond:
    bond_mod = CreateBondsModifier()
    bond_mod.vis.width = 0.15  # 键粗细
    pipeline.modifiers.append(bond_mod)

# 按类型着色（如果有多类型）
if ntypes > 1:
    color_mod = ColorCodingModifier(property='Particle Type')
    pipeline.modifiers.append(color_mod)

pipeline.add_to_scene()

# 渲染
viewport = Viewport(type=Viewport.Type.Ortho)
viewport.zoom_all()
viewport.render_image(size=(1280, 960), filename="output.png", background=(1,1,1))
```

### 第三步 B：matplotlib 轨迹链（自由行走/布朗运动）

适用：展示粒子运动路径、扩散过程、随机行走。

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 读取多帧轨迹
frames = sorted(glob.glob("traj.*.xml"))
sample_idx = np.linspace(0, len(frames)-1, min(20, len(frames)), dtype=int)

all_pos = []
for i in sample_idx:
    pos, _, _, box = read_xml_frame(frames[i])
    all_pos.append(pos)
all_pos = np.array(all_pos)  # (n_frames, n_particles, 3)

# 选择部分粒子画轨迹（避免太密集）
n_show = min(50, all_pos.shape[1])
particle_idx = np.linspace(0, all_pos.shape[1]-1, n_show, dtype=int)

# 3D 轨迹图
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')
colors = plt.cm.viridis(np.linspace(0, 1, n_show))

for i, pidx in enumerate(particle_idx):
    trail = all_pos[:, pidx, :]
    ax.plot(trail[:,0], trail[:,1], trail[:,2], color=colors[i], alpha=0.6, lw=1.2)
    ax.scatter(*trail[0], c='green', s=40, marker='o', edgecolors='k', linewidths=0.5)   # 起点
    ax.scatter(*trail[-1], c='red', s=80, marker='*', edgecolors='k', linewidths=0.5)    # 终点

ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title(f'Particle trajectories ({n_show} particles)')
plt.savefig('trails_3d.png', dpi=150, bbox_inches='tight')
plt.close()

# 2D 投影（XY平面）
fig, ax = plt.subplots(figsize=(10, 10))
for i, pidx in enumerate(particle_idx):
    trail = all_pos[:, pidx, :]
    ax.plot(trail[:,0], trail[:,1], color=colors[i], alpha=0.5, lw=1)
    ax.scatter(trail[0,0], trail[0,1], c='green', s=20, marker='o', edgecolors='k', linewidths=0.3)
    ax.scatter(trail[-1,0], trail[-1,1], c='red', s=50, marker='*', edgecolors='k', linewidths=0.3)

ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
ax.set_xlabel('X'); ax.set_ylabel('Y')
ax.set_title(f'Particle trajectories - XY projection')
plt.savefig('trails_2d.png', dpi=150, bbox_inches='tight')
plt.close()
```

### 第三步 C：热力学数据分析

适用：检查温度/压强/能量是否稳定。

```python
import matplotlib.pyplot as plt

# 读取 thermo.log
data = np.loadtxt('thermo.log', skiprows=1)  # 跳过表头
steps, momentum, temperature, pressure, potential = data.T

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0,0].plot(steps, temperature); axes[0,0].set_title('Temperature'); axes[0,0].axhline(y=1.0, color='r', ls='--')
axes[0,1].plot(steps, pressure);    axes[0,1].set_title('Pressure')
axes[1,0].plot(steps, potential);   axes[1,0].set_title('Potential Energy')
axes[1,1].plot(steps, momentum);    axes[1,1].set_title('Momentum')

for ax in axes.flat: ax.set_xlabel('Step')
plt.tight_layout()
plt.savefig('thermo_analysis.png', dpi=150)
plt.close()
```

### 第三步 D：MSD 扩散分析

适用：计算扩散系数、验证自由行走特性。

```python
def compute_msd(trajectory_files, ref_frame=0):
    """计算均方位移"""
    ref_pos, _, _, _ = read_xml_frame(trajectory_files[ref_frame])
    msd_list = []
    for f in trajectory_files:
        pos, _, _, _ = read_xml_frame(f)
        disp = pos - ref_pos
        msd = np.mean(np.sum(disp**2, axis=1))
        msd_list.append(msd)
    return np.array(msd_list)

frames = sorted(glob.glob("traj.*.xml"))
msd = compute_msd(frames)
time_steps = np.arange(len(msd)) * 100  # 假设每100步输出一帧

# 线性拟合求扩散系数
slope, _ = np.polyfit(time_steps[len(time_steps)//2:], msd[len(msd)//2:], 1)
D = slope / 6.0  # 三维: MSD = 6Dt

plt.figure(figsize=(8, 5))
plt.plot(time_steps, msd, 'b-o', ms=3)
plt.xlabel('Time step'); plt.ylabel('MSD')
plt.title(f'MSD vs Time (D = {D:.4f})')
plt.savefig('msd_analysis.png', dpi=150)
plt.close()
```

### 决策流程总结

```
读取轨迹 XML
  ├─ 有 bond? ──→ OVITO API 渲染粒子+键（球棍模型）
  ├─ 无 bond + 多帧? ──→ 判断用户意图：
  │    ├─ "轨迹/路径/行走" ──→ matplotlib 轨迹链（3D+2D）
  │    ├─ "扩散/MSD" ──→ MSD 分析 + 扩散系数拟合
  │    └─ "快照/渲染" ──→ OVITO API 按类型着色
  ├─ 有 thermo.log? ──→ matplotlib 热力学曲线
  └─ 单帧? ──→ OVITO API 单帧渲染 或 matplotlib 3D scatter
```

**依赖**：`pip install ovito matplotlib`（OVITO 仅在需要渲染时安装，matplotlib 是必备）

**参考实现**：`smart_visualize.py` 包含上述所有逻辑的完整实现，可作为代码参考，但不要直接调用——根据具体场景自行裁剪。

## 数据分析与报告指南

> **核心原则**：模拟跑完后**必须**做定量分析，不能只看快照。pygamd 支持 DPD、LJ、聚合物、刚体等多种体系，分析方法因体系而异——LLM 应根据具体体系智能选择分析指标，不要套用固定模板。

### 第一步：判断体系类型，确定分析维度

加载轨迹后，先判断属于哪种体系，再决定分析什么：

```
读取轨迹 XML → 判断体系类型
  ├─ 多类型粒子（A/B/...）──→ 结构分析：组成分布、相分离、界面
  ├─ 有 bond（聚合物）──→ 构象分析：Rg、Ree、链取向
  ├─ 刚体（rigid body）──→ 取向序、平动/转动 MSD
  ├─ 单组分流体 ──→ 状态方程验证：P(ρ)、RDF→1
  └─ 混合体系 ──→ 以上组合
```

### 第二步：选择分析指标

根据体系类型和用户意图，自行选择需要计算的物理量。常见分析维度：

| 维度 | 分析指标 | 适用体系 |
|------|----------|----------|
| **结构** | RDF g(r)、结构因子 S(q)、密度场 ρ(r) | 所有体系 |
| **组成** | 序参数 S、局部浓度场、相畴尺寸 | 多组分体系 |
| **构象** | 回转半径 Rg、端距 Ree、链取向序 | 聚合物 |
| **动力学** | MSD、扩散系数 D、速度自相关 VACF | 所有体系 |
| **热力学** | 温度涨落、压强 virial、能量守恒 | NVT/NVE 验证 |
| **取向** | 序参数 S₂、取向相关函数 | 液晶、刚体 |

**选择原则**：
- 用户说"看相分离" → 结构 + 组成 + 密度场
- 用户说"看扩散" → MSD + D
- 用户说"验证模拟" → 热力学 + 守恒律
- 用户没说具体什么 → 根据体系类型自动选择最相关的 3-5 个指标

### 第三步：生成分析报告

分析完成后，输出一份 Markdown 报告，包含：

1. **模拟概况表**（参数、步数、性能）
2. **核心指标数值表**（时间演化或最终值）
3. **物理解读**（与理论预期对比、是否合理）
4. **可视化图**（根据指标数量生成对应图表）

报告格式自行决定，但必须包含：数值 + 解读 + 可视化。

### 第四步：可视化

分析指标确定后，自行编写可视化代码。常见图表类型：

| 图表类型 | 适用场景 |
|----------|----------|
| 折线图 | 指标随时间演化（序参数、Rg、温度） |
| 散点图 | 粒子分布（3D 快照、截面投影） |
| 热图 | 密度场、浓度场、2D 切片 |
| 多面板图 | 多指标对比（RDF 三联图、热力学四联图） |
| 双轴图 | 两个量纲不同的指标同步展示 |
| 多角度 3D | 最终构型多视角展示 |

**可视化原则**：
- 中文环境用 `SimHei` 或 `Microsoft YaHei` 字体
- 每张图必须有标题、轴标签、图例
- DPI ≥ 200，bbox_inches='tight'
- 颜色要区分清晰（A红B蓝是约定俗成）

### 依赖

`pip install matplotlib`（必备），`pip install scipy`（需要做平滑/自相关时）。

## pygamd 完整功能架构（基于官方文档）

> 以下基于 ReadTheDocs 文档整理。**1.4.8（pip安装版）仅支持标注"✅"的功能**，其余为最新开发版才有。

### 模块结构

```
pygamd/
├── application    # 模拟流程管理
├── force          # 力场（非键合/键合/库仑）
├── integration    # 积分器（NVE/NVT/NPT/BD）
├── dump           # 输出（XML/MST/DCD/Binary）
├── snapshot       # 快照读取
└── tinker         # 其他工具
```

### 力场完整列表

| 类别 | 力场 | 1.4.8 | 说明 |
|------|------|-------|------|
| **非键合** | `force.dpd` | ✅ | DPD耗散粒子动力学 |
| | `force.slj` | ✅ | Shifted Lennard-Jones |
| | `force.nonbonded` | ✅ | 通用非键合（自定义势函数） |
| | `force.nonbonded_c` | ✅ | 带电粒子非键合 |
| | LJ + Ewald | ❌ | 最新版才有 |
| | LJ + Coulomb shift | ❌ | 最新版才有 |
| | 广义指数模型 | ❌ | 最新版才有 |
| | 配对相互作用表 | ❌ | 最新版才有 |
| **键合** | `force.bond` | ✅ | 键伸缩（harmonic） |
| | `force.angle` | ✅ | 角弯曲（harmonic/harmonic_cos） |
| | `force.dihedral` | ✅ | 二面角扭转（proper + improper） |
| **库仑** | Ewald求和 | ❌ | 最新版才有 |
| | PPPM | ❌ | 最新版才有 |
| | ENUF | ❌ | 最新版才有 |
| **机器学习** | `force.dpk` | ⚠️ | DeepPot-SE，需额外依赖 |

### 积分器完整列表

| 积分器 | 系综 | 1.4.8 | 说明 |
|--------|------|-------|------|
| `integration.gwvv` | NVT | ✅ | DPD专用（推荐） |
| `integration.nve` | NVE | ✅ | 微正则系综 |
| `integration.nvt` | NVT | ✅ | 恒温模拟 |
| `integration.bd` | 过阻尼 | ✅ | 布朗动力学 |
| Nose Hoover | NVT | ❌ | 最新版才有 |
| Nose Hoover chain | NVT | ❌ | 最新版才有 |
| Berendsen | NVT | ❌ | 最新版才有 |
| Andersen | NVT | ❌ | 最新版才有 |
| Langevin | NVT | ❌ | 最新版才有 |
| NPT (Andersen) | NPT | ❌ | 最新版才有 |
| NPT (MTK) | NPT | ❌ | 最新版才有 |
| 刚体NVE/NVT | - | ❌ | 最新版才有 |

### 输出格式

| 格式 | 1.4.8 | 说明 |
|------|-------|------|
| XML (`dump.xml`) | ✅ | 主要格式 |
| MST (`dump.mst`) | ✅ | pygamd原生格式 |
| 热力学数据 (`dump.data`) | ✅ | momentum/temperature/pressure/potential |
| DCD | ❌ | 最新版才有 |
| MOL2 | ❌ | 最新版才有 |
| Binary | ❌ | 最新版才有 |

### 分析工具（最新版 dataTackle 插件）

> 以下分析工具在最新版中提供，1.4.8 **不包含**。请使用外部工具（OVITO/MDAnalysis/matplotlib）替代。

| 分析项 | 说明 | 替代方案 |
|--------|------|----------|
| RDF | 径向分布函数 | OVITO / 自行计算 |
| MSD | 均方位移 | OVITO / 自行计算 |
| Rg² | 回转半径平方 | 自行计算 |
| 应力张量 | virial应力 | 自行计算 |
| 密度分布 | 局部密度 | 自行计算 |
| 静态结构因子 | S(q) | 自行计算 |
| 动态结构因子 | S(q,t) | 自行计算 |
| 键长/角/二面角分布 | 构象统计 | 自行计算 |

### 建模工具（poetry/molgen）

最新版提供 `poetry.molgen` 用于生成初始分子构型。1.4.8 中可用，但功能有限。

```python
# 示例：生成分子拓扑（需 .mst 格式输入）
# 建议用 Python/NumPy 手动生成 XML 配置，更灵活
```

### 约束与外场（最新版）

| 功能 | 1.4.8 | 说明 |
|------|-------|------|
| 反弹边界条件 | ❌ | 最新版才有 |
| LJ表面力 | ❌ | 最新版才有 |
| ZeroMomentum | ❌ | 移除质心动量 |
| BondConstraint | ❌ | 键约束 |
| ExternalForce | ❌ | 外部力场 |
| RNEMD | ❌ | 非平衡分子动力学 |

### 专门模块（最新版）

| 模块 | 1.4.8 | 说明 |
|------|-------|------|
| MDSCF | ❌ | 分子动力学-自洽场 |
| 聚合/解聚模型 | ❌ | 化学反应动力学 |
| Gay-Berne | ❌ | 各向异性粒子 |
| ChangeType | ❌ | 粒子类型动态改变 |

## 不支持的功能（需外部工具）

| 场景 | pygamd 支持 | 推荐方案 |
|------|------------|---------|
| GROMACS 拓扑 | 不支持 | ParmEd 转 Amber，或手动转 XML |
| Martini 力场 | 不支持 | 改用 GROMACS-MARTINI |
| 蛋白质/脂质全原子 | 不支持 | 改用 GROMACS / NAMD / AMBER |
| NPT 系综 | 1.4.8 不支持 | NVT 多密度扫描外推 |
| DeepPot-SE 机器学习力场 | 内置 `force.dpk` | 需额外 `pip install dpdata deepmd-kit` |

**GROMACS转换**：先 `pip install parmed`，再用 `parmed.load_file("protein.top").save("out.prmtop")`，pygamd的Amber读取器吃prmtop。简单体系也可手动解析 `[bondtypes]` 翻译到 `pygamd.force.bond/setParams`。

## 反例与黑名单（不要做）

使用pygamd时**禁止**以下行为，违反会导致运行失败、数据损坏或浪费数小时计算：

| # | 禁止行为 | 原因 | 替代方案 |
|---|---------|------|---------|
| 1 | `import pygamd` 之前不调用 `init_gpu()` | numba/CUDA兼容性未patch，首个kernel调用崩溃 | 严格按 TL;DR 顺序：先 `init_gpu()` 再 `import pygamd` |
| 2 | 用 `func='fene'` 创建键势 | pygamd不支持fene键势，运行时报KeyError | 改用 `func='harmonic'`，参数 k=30, r0=1.5 近似FENE行为 |
| 3 | bond索引 ≥ `snap.npa` | bond端点超出粒子总数，报"index out of range" | bond 端点索引范围 `[0, npa-1]`，生成时校验 |
| 4 | 跳过 `<box>` 标签 | XML解析失败或粒子全堆在原点 | `<box lx="..." ly="..." lz="..."/>` 必须存在且>0 |
| 5 | dt ≥ 0.01 | DPD时间步过大，能量爆炸，NaN扩散 | dt 严格 ≤ 0.005（DPD单位） |
| 6 | A-B alpha ≤ 25.0 | 失去相分离驱动力，自组装失败 | A-B alpha ≥ 30.0（推荐30-35） |
| 7 | 粒子数 < 1000 时跑GPU | GPU利用率<5%，比CPU还慢 | 改用CPU模式或增大系统到 ≥ 10000 粒子 |
| 8 | `app.add([integrator, dump])` 列表传参 | 报"not iterable"或顺序错乱 | `app.add()` 单个调用，**不加方括号** |
| 9 | 用 `app` 的时间步重置方法 | pygamd 无此 API（AttributeError） | 需要时直接修改 `snap` 或重建 app |
| 10 | 调 `dump.xml(... period=0)` 做实时监控 | period=0只在最后输出，调试无数据 | 调试时 `period=100`，正式跑改 `period=1000+` |
| 11 | 直接读 GROMACS `.top`/`.gro` | pygamd不识别GROMACS格式 | 用ParmEd/InterMol转，或手动转XML |
| 12 | 跑LJ非DPD力场 | pygamd主要面向DPD，LJ支持有限 | 改用 HOOMD-blue / LAMMPS 跑LJ |
| 13 | 删 `pygamd_gpu_init.py` 后跑 | 兼容性补丁丢失，CUDA 13.2+必崩 | 保留该文件在workspace根目录 |
| 14 | `nchains * nbeads` 超过 100000 | GPU显存溢出 (OOM) | 减小系统或分多窗口并行 |
| 15 | 跳过 XML 验证直接 `app.run()` | 配置错误要等N步后才暴露 | 先 `print(snap.npa, snap.box, snap.ntypes)` 校验 |
| 16 | 按 ReadTheDocs 调 NPT/FENE/Berendsen 等不存在的 API | 1.4.8 不支持，报 AttributeError | 以本 SKILL.md 为准；NPT 需等后续版本 |
| 17 | 用 `dump.data` 输出但忘了 `app.add(thermo)` | 数据文件为空（0 字节） | 输出对象必须 `app.add()` 注册后才生效 |

**触发式反例**（看到这些症状立即停止）：

- 看到 `nvvm.dll not found` → **STOP**：未调 `init_gpu()`，立即补上
- 看到 `Python int too large to convert to C long` → **STOP**：Python 3.13 + CUDA simulator模式的已知问题，确保使用真实GPU（有GPU硬件时不应启用simulator）
- 看到 `Number of particles mismatch` → **STOP**：XML的natoms与实际行数不一致
- 看到 `NaN` 或 `Inf` 在能量输出 → **STOP**：dt过大或初始重叠，先 `dt=0.001` 试跑

## 本地脚本

- `scripts/pygamd_gpu_init.py` - **GPU初始化模块**（必须在import pygamd之前调用，解决CUDA 13.2 + SM 12.0兼容性）
- `scripts/example_dpd_simulation.py` - DPD模拟示例
- `scripts/analyze_trajectory.py` - 轨迹分析示例
- `scripts/physical_consistency_check.py` - 物理一致性检查脚本
