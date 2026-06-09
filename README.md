# PyGAMD Skill

PyGAMD分子动力学模拟技能包，支持DPD、Lennard-Jones、聚合物链、布朗动力学等多种模拟类型。

> **Skill版本**: v6.0 | **pygamd**: 1.4.8（最新版） | **评分**: 94.2/100 | **D9 物理正确性**: 99/100

**快速导航**:
- [项目说明](PROJECT.md) — 功能特性、适用场景、质量评估
- [开发指南](DEVELOPMENT.md) — 架构设计、开发规范、测试流程、发布流程
- [SKILL.md](SKILL.md) — 完整技能文档

## 支持的模拟类型

| 类型 | 力场 | 积分器 | 典型应用 |
|------|------|--------|----------|
| **DPD** | `force.dpd` | `integration.gwvv` | 软物质、聚合物自组装、相分离 |
| **Lennard-Jones** | `force.slj` | `integration.nve` | 简单流体、气体-液体平衡 |
| **聚合物** | `force.bond` + `force.angle` + `force.dihedral` | 任意 | 高分子熔体、共聚物 |
| **布朗动力学** | `force.dpd` | `integration.bd` | 过阻尼动力学、胶体 |
| **恒温NVT** | 任意 | `integration.nvt` | 恒温模拟 |

## 目录结构

```
pygamd/
├── SKILL.md                    # 主要技能文档
├── README.md                   # 本文件
├── PROJECT.md                  # 项目说明
├── DEVELOPMENT.md              # 开发指南
├── scripts/                    # 示例脚本
│   ├── example_dpd_simulation.py   # DPD模拟示例
│   ├── analyze_trajectory.py       # 轨迹分析示例
│   └── physical_consistency_check.py # 物理一致性检查
├── references/                 # 参考文档
│   └── quick_reference.md         # 快速参考指南
└── assets/                     # 资源文件
```

## 快速开始

### 1. 安装PyGAMD

```bash
pip install pygamd
```

### 2. GPU初始化（必须）

```python
# 在 import pygamd 之前调用
from pygamd_gpu_init import init_gpu
init_gpu()
import pygamd
```

### 3. 运行模拟

```bash
# DPD模拟示例
python scripts/example_dpd_simulation.py

# 轨迹分析
python scripts/analyze_trajectory.py
```

## 使用场景

### DPD：软物质/相分离

```python
dpd = pygamd.force.dpd(info=snap, rcut=1.0)
dpd.setParams(type_i="A", type_j="A", alpha=25.0, sigma=4.5)
dpd.setParams(type_i="A", type_j="B", alpha=35.0, sigma=4.5)
integrator = pygamd.integration.gwvv(info=snap, group="all")
```

### LJ：简单流体

```python
lj = pygamd.force.slj(info=snap, rcut=2.5)
lj.setParams("Ar", "Ar", [1.0, 1.0, 1.0])
integrator = pygamd.integration.nve(info=snap, group="all")
```

### 聚合物：链构象

```python
bond = pygamd.force.bond(info=snap, func='harmonic')
bond.setParams(bond_type="bond1", param=[100.0, 0.5])
angle = pygamd.force.angle(info=snap, func='harmonic')
angle.setParams(angle_type="angle1", param=[10.0, 120.0])
```

## 分析工具

> **pygamd 1.4.8 不提供 `analysis` 子模块**。请使用外部工具：
>
> - **OVITO**（`pip install ovito`）：RDF / MSD / Rg / CNA / 配位数
> - **MDAnalysis**（`pip install MDAnalysis`）：通用轨迹分析
> - **matplotlib**（`pip install matplotlib`）：数据分析绘图
>
> 完整可视化与数据分析指南见 SKILL.md。

## 常见问题

### GPU初始化失败
- 检查 `nvidia-smi` 是否正常
- 确认 CUDA Toolkit 已安装
- 使用 `pygamd_gpu_init.py` 解决兼容性问题

### 模拟不稳定
- 减小时间步长（DPD: dt≤0.005, LJ: dt≤0.001）
- 检查初始配置是否有粒子重叠
- 确认力场参数在合理范围

### 相分离不明显
- 增大A-B排斥系数（α_AB ≥ 30）
- 增加模拟步数
- 检查是否用了正确的积分器（DPD必须用gwvv）

## 参考文献

1. Groot, R. D., & Warren, P. B. (1997). Dissipative particle dynamics. *J. Chem. Phys.*, 107(11), 4423-4435.
2. PyGAMD官方文档: https://pygamd-v1.readthedocs.io/
3. PyGAMD GitHub: https://github.com/PyGAMD/PyGAMD
