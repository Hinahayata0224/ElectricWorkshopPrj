# Electric Workshop 电气工作坊

分布式电源（DG）接入配电网影响分析及其选址定容规划（IEEE 14 节点）。

## 任务书（人话版）

- **环境**：Python, numpy, pandapower, scipy, matplotlib, seaborn, pandas, numba
- **目标**：在树干式配电网进行仿真，分析分布式电源接入对运行特性的影响；针对 IEEE 标准参考系统调用 Pandapower 潮流计算，并用（改进）粒子群算法进行 DG 选址定容规划。

### 内容
- **2.1** 阅读文献，了解分布式电源结构、应用场景与发展现状
- **2.2** 分析 DG 接入配电网的影响
  - 2.2.1 IEEE 标准参考系统 Pandapower 潮流计算
  - 2.2.2 树干式配电网模型：不同接入容量/位置对电压、网损的影响
- **2.3** DG 选址定容规划仿真
  - 2.3.1 有功损耗、电压质量、DG 总容量为目标，模糊综合评价归一化
  - 2.3.2 负荷增长率 10%，Pandapower 潮流 + 粒子群算法求最优位置/容量
  - 2.3.3 运行程序得到仿真结果
- **2.4** 不同场景结果比对分析（损耗/电压提升、容量位置影响）
- **2.5** 加分项：更多目标（投资成本）、其他 IEEE 测试系统、算法改进、分布式储能规划
- **2.6** 编制课程设计报告

## 目录结构

```
ElectricWorkshop/
├── src/       # Python 源码（潮流计算、PSO 优化、场景生成、鲁棒分析）
├── results/   # 运行结果：分析图（png）、数据（csv）、配置（json）
├── docs/      # 任务书、设计报告、汇报 PPT
└── archive/   # 过程归档：旧代码（robust_old/）、AI 生成脚本、打包 zip
```

## 运行

```bash
# 潮流计算（2.2.1）
python src/main_part_ieee14_powerflow_2.2.1.py
# 场景生成
python src/new_energy_scenario_generator.py
# 选址定容优化（2.3）
python src/main_part_2.3.py
```
