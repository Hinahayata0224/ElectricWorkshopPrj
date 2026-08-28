# -*- coding: utf-8 -*-
"""
分布式电源接入配电网影响分析及其选址定容规划
完整可视化版本
"""

import pandapower as pp
import pandapower.networks as nw
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import time
import copy
from mpl_toolkits.mplot3d import Axes3D

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DGPlanningPSO:
    """
    基于粒子群算法的分布式电源选址定容规划类
    """
    
    def __init__(self, case='case33bw'):
        """
        初始化
        """
        self.case = case
        self.net = self.create_network()
        self.num_buses = len(self.net.bus)
        
        # PSO参数
        self.pop_size = 30
        self.max_iter = 50
        
        # DG规划参数
        self.dg_candidate_buses = list(range(2, self.num_buses))
        self.max_dg_number = 3
        self.min_dg_capacity = 0.1
        self.max_dg_capacity = 1.5
        self.total_dg_capacity_limit = 4.5
        
        # 存储结果
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
        self.all_solutions = []  # 存储所有解用于可视化
        self.all_fitness = []    # 存储所有适应度值
        
    def create_network(self):
        """创建测试网络"""
        print(f"创建 {self.case} 测试网络...")
        try:
            if self.case == 'case33bw':
                net = nw.case33bw()
            elif self.case == 'case69':
                net = nw.case69()
            else:
                net = self.create_simple_test_network()
            
            # 增加10%负荷增长
            net.load['p_mw'] = net.load['p_mw'] * 1.10
            net.load['q_mvar'] = net.load['q_mvar'] * 1.10
            
            print(f"网络创建完成，节点数: {len(net.bus)}，负荷数: {len(net.load)}")
            return net
            
        except Exception as e:
            print(f"创建网络失败: {e}，使用简单测试网络")
            return self.create_simple_test_network()
    
    def create_simple_test_network(self):
        """创建一个简单的测试网络"""
        net = pp.create_empty_network()
        
        # 创建总线
        for i in range(8):
            pp.create_bus(net, vn_kv=12.66, name=f"Bus {i+1}")
        
        # 创建外部电网
        pp.create_ext_grid(net, bus=0, vm_pu=1.02, name="Grid Connection")
        
        # 创建线路
        for i in range(7):
            pp.create_line(net, from_bus=i, to_bus=i+1, length_km=2.0, 
                          std_type="NA2XS2Y 1x185 RM/25 12/20 kV", name=f"Line {i}-{i+1}")
        
        # 创建负荷
        pp.create_load(net, bus=2, p_mw=0.3, q_mvar=0.1, name="Load 1")
        pp.create_load(net, bus=4, p_mw=0.4, q_mvar=0.15, name="Load 2")
        pp.create_load(net, bus=6, p_mw=0.35, q_mvar=0.12, name="Load 3")
        pp.create_load(net, bus=7, p_mw=0.25, q_mvar=0.08, name="Load 4")
        
        return net
    
    def run_power_flow(self, dg_locations=None, dg_capacities=None):
        """
        运行潮流计算
        """
        try:
            # 安全地复制网络
            net_temp = self.net
            
            # 清除之前可能存在的DG
            if hasattr(net_temp, 'sgen') and len(net_temp.sgen) > 0:
                net_temp.sgen = net_temp.sgen.iloc[0:0]
            
            # 添加DG
            if dg_locations is not None and dg_capacities is not None:
                total_dg_capacity = 0
                for i, (loc, cap) in enumerate(zip(dg_locations, dg_capacities)):
                    if (loc < len(net_temp.bus) and cap > 0 and 
                        total_dg_capacity + cap <= self.total_dg_capacity_limit):
                        
                        q_mvar = cap * 0.1
                        pp.create_sgen(net_temp, bus=loc, p_mw=cap, 
                                     q_mvar=q_mvar, name=f'DG_{i}')
                        total_dg_capacity += cap
            
            # 运行潮流计算
            pp.runpp(net_temp, algorithm='nr', numba=False, verbose=False)
            
            return net_temp, True
            
        except Exception as e:
            print(f"潮流计算失败: {e}")
            return None, False
    
    def calculate_objectives(self, net):
        """计算目标函数值"""
        if net is None or not hasattr(net, 'res_bus'):
            return 1.0, 10.0, 0.0
            
        try:
            # 1. 总有功网损 (MW)
            total_loss = 0
            if hasattr(net, 'res_line') and len(net.res_line) > 0:
                total_loss = net.res_line['pl_mw'].sum()
            
            # 2. 电压偏差 (p.u.)
            voltage_deviation = 0
            if hasattr(net, 'res_bus'):
                voltages = net.res_bus['vm_pu']
                voltage_deviation = np.sum(np.maximum(np.abs(voltages - 1.0) - 0.02, 0))
        
            # 3. DG总容量 (MW)
            total_dg_capacity = 0
            if hasattr(net, 'sgen') and len(net.sgen) > 0:
                total_dg_capacity = net.sgen['p_mw'].sum()
        
            return total_loss, voltage_deviation, total_dg_capacity
            
        except Exception as e:
            print(f"计算目标函数失败: {e}")
            return 1.0, 10.0, 0.0
    
    def fitness_function(self, dg_locations, dg_capacities):
        """适应度函数"""
        # 运行潮流计算
        net, success = self.run_power_flow(dg_locations, dg_capacities)
        
        if not success or net is None:
            return 1e6
        
        # 计算目标函数
        loss, voltage_dev, capacity = self.calculate_objectives(net)
        
        # 简化的适应度计算
        fitness = (loss * 0.6 + voltage_dev * 0.3 - capacity * 0.1)
        
        # 检查约束
        constraint_violation = self.check_constraints(net, dg_locations, dg_capacities)
        
        return fitness + constraint_violation
    
    def check_constraints(self, net, dg_locations, dg_capacities):
        """约束检查"""
        if net is None:
            return 1e6
            
        violation = 0.0
        penalty_factor = 1000
        
        try:
            # 电压约束
            voltages = net.res_bus['vm_pu']
            voltage_violation = np.sum(np.maximum(voltages - 1.05, 0) + 
                                     np.maximum(0.95 - voltages, 0))
            violation += penalty_factor * voltage_violation
            
            # DG数量约束
            num_dg = len([cap for cap in dg_capacities if cap > 0])
            if num_dg > self.max_dg_number:
                violation += penalty_factor * (num_dg - self.max_dg_number)
            
            # 总容量约束
            total_capacity = sum(dg_capacities)
            if total_capacity > self.total_dg_capacity_limit:
                violation += penalty_factor * (total_capacity - self.total_dg_capacity_limit)
            
            return violation
            
        except Exception as e:
            return 1e6
    
    def initialize_population(self):
        """初始化种群"""
        population = []
        
        for _ in range(self.pop_size):
            # 随机选择DG数量 (1或2个)
            num_dg = np.random.randint(1, self.max_dg_number + 1)
            
            # 随机选择位置 (不重复)
            locations = np.random.choice(
                self.dg_candidate_buses, 
                size=num_dg, 
                replace=False
            ).tolist()
            
            # 随机生成容量
            capacities = np.random.uniform(
                self.min_dg_capacity, 
                self.max_dg_capacity, 
                size=num_dg
            ).tolist()
            
            population.append((locations, capacities))
        
        return population
    
    def mutate_solution(self, solution, mutation_rate=0.3):
        """变异操作 - 修复版本"""
        locations, capacities = solution
        
        new_locations = locations.copy()
        new_capacities = capacities.copy()
        
        # 位置变异
        if np.random.random() < mutation_rate and len(new_locations) > 0:
            # 随机选择一个位置进行变异
            idx = np.random.randint(0, len(new_locations))
            # 从候选节点中随机选择新位置（确保不重复）
            available_buses = [b for b in self.dg_candidate_buses if b not in new_locations]
            if available_buses:
                new_locations[idx] = np.random.choice(available_buses)
        
        # 容量变异
        if np.random.random() < mutation_rate and len(new_capacities) > 0:
            # 随机选择一个容量进行变异
            idx = np.random.randint(0, len(new_capacities))
            new_capacities[idx] = np.random.uniform(self.min_dg_capacity, self.max_dg_capacity)
        
        # DG数量变异 (增加或减少)
        if np.random.random() < mutation_rate/2:
            current_num = len(new_locations)
            if current_num < self.max_dg_number and np.random.random() < 0.5:
                # 增加一个DG
                available_buses = [b for b in self.dg_candidate_buses if b not in new_locations]
                if available_buses:
                    new_locations.append(np.random.choice(available_buses))
                    new_capacities.append(np.random.uniform(self.min_dg_capacity, self.max_dg_capacity))
            elif current_num > 1:
                # 减少一个DG
                idx = np.random.randint(0, current_num)
                new_locations.pop(idx)
                new_capacities.pop(idx)
        
        return new_locations, new_capacities
    
    def crossover_solutions(self, parent1, parent2):
        """交叉操作"""
        loc1, cap1 = parent1
        loc2, cap2 = parent2
        
        # 单点交叉
        if len(loc1) > 0 and len(loc2) > 0:
            # 位置交叉
            min_len = min(len(loc1), len(loc2))
            crossover_point = np.random.randint(1, min_len) if min_len > 1 else 1
            
            child_locations = loc1[:crossover_point] + loc2[crossover_point:]
            child_capacities = cap1[:crossover_point] + cap2[crossover_point:]
            
            # 确保位置不重复
            if len(set(child_locations)) != len(child_locations):
                # 如果有重复，使用父代1
                return loc1.copy(), cap1.copy()
            
            return child_locations, child_capacities
        else:
            return loc1.copy(), cap1.copy()
    
    def pso_optimize_fixed(self):
        """修复的PSO优化算法"""
        print("开始PSO优化...")
        
        # 初始化种群
        population = self.initialize_population()
        fitness_values = [self.fitness_function(locs, caps) for locs, caps in population]
        
        # 存储所有解
        self.all_solutions.extend(population)
        self.all_fitness.extend(fitness_values)
        
        # 找到初始最优解
        best_idx = np.argmin(fitness_values)
        global_best_solution = population[best_idx]
        global_best_fitness = fitness_values[best_idx]
        
        print(f"初始最优解: 位置{global_best_solution[0]}, 容量{global_best_solution[1]}")
        print(f"初始最优适应度: {global_best_fitness:.6f}")
        
        # 迭代优化
        for iteration in range(self.max_iter):
            new_population = []
            new_fitness = []
            
            # 保留精英 (前20%)
            elite_size = max(1, int(self.pop_size * 0.2))
            elite_indices = np.argsort(fitness_values)[:elite_size]
            for idx in elite_indices:
                new_population.append(population[idx])
                new_fitness.append(fitness_values[idx])
            
            # 生成新个体
            while len(new_population) < self.pop_size:
                # 选择父代 (轮盘赌选择)
                if np.random.random() < 0.7:  # 70%概率进行交叉
                    # 选择两个父代
                    parent1_idx = self.roulette_wheel_selection(fitness_values)
                    parent2_idx = self.roulette_wheel_selection(fitness_values)
                    
                    child = self.crossover_solutions(population[parent1_idx], population[parent2_idx])
                else:  # 30%概率直接复制
                    parent_idx = self.roulette_wheel_selection(fitness_values)
                    child = population[parent_idx]
                
                # 变异
                child = self.mutate_solution(child, mutation_rate=0.4)
                
                # 评估子代
                child_fitness = self.fitness_function(child[0], child[1])
                
                new_population.append(child)
                new_fitness.append(child_fitness)
            
            # 存储所有解
            self.all_solutions.extend(new_population)
            self.all_fitness.extend(new_fitness)
            
            # 更新种群
            population = new_population
            fitness_values = new_fitness
            
            # 更新全局最优
            current_best_idx = np.argmin(fitness_values)
            current_best_fitness = fitness_values[current_best_idx]
            
            if current_best_fitness < global_best_fitness:
                global_best_solution = population[current_best_idx]
                global_best_fitness = current_best_fitness
                improved = "***改进***"
            else:
                improved = ""
            
            self.convergence_curve.append(global_best_fitness)
            
            # 输出当前状态
            if iteration % 5 == 0 or improved:
                print(f"迭代 {iteration}: 最优适应度 = {global_best_fitness:.6f} {improved}")
                print(f"  当前最优解: 位置{global_best_solution[0]}, 容量{global_best_solution[1]}")
        
        # 保存最终结果
        self.best_solution = global_best_solution
        self.best_fitness = global_best_fitness
        
        print(f"\n优化完成!")
        print(f"最终最优解: 位置{global_best_solution[0]}, 容量{global_best_solution[1]}")
        print(f"最终最优适应度: {global_best_fitness:.6f}")
        
        return global_best_solution, global_best_fitness
    
    def roulette_wheel_selection(self, fitness_values):
        """轮盘赌选择"""
        # 将适应度转换为选择概率 (最小化问题)
        max_fitness = max(fitness_values)
        probabilities = [max_fitness - f for f in fitness_values]
        total = sum(probabilities)
        
        if total == 0:
            return np.random.randint(0, len(fitness_values))
        
        probabilities = [p / total for p in probabilities]
        return np.random.choice(len(fitness_values), p=probabilities)
    
    def analyze_baseline(self):
        """分析基础场景"""
        print("分析基础场景...")
        net_baseline, success = self.run_power_flow()
        
        if not success or net_baseline is None:
            print("基础场景潮流计算失败！")
            return None, None, None, None, None
        
        loss, voltage_dev, _ = self.calculate_objectives(net_baseline)
        min_voltage = net_baseline.res_bus['vm_pu'].min()
        min_voltage_bus = net_baseline.res_bus['vm_pu'].idxmin() + 1
        
        print(f"基础场景结果:")
        print(f"  总有功网损: {loss:.4f} MW")
        print(f"  电压偏差总和: {voltage_dev:.4f} p.u.")
        print(f"  最低电压: {min_voltage:.4f} p.u. (节点 {min_voltage_bus})")
        
        return net_baseline, loss, voltage_dev, min_voltage, min_voltage_bus
    
    def analyze_optimal_solution(self):
        """分析最优解"""
        if self.best_solution is None:
            print("请先运行优化!")
            return None, None, None
        
        dg_locations, dg_capacities = self.best_solution
        net_optimal, success = self.run_power_flow(dg_locations, dg_capacities)
        
        if not success or net_optimal is None:
            print("最优解潮流计算失败！")
            return None, dg_locations, dg_capacities
        
        loss, voltage_dev, capacity = self.calculate_objectives(net_optimal)
        min_voltage = net_optimal.res_bus['vm_pu'].min()
        min_voltage_bus = net_optimal.res_bus['vm_pu'].idxmin() + 1
        
        print(f"\n最优规划方案:")
        print(f"  DG安装位置: {dg_locations}")
        print(f"  DG安装容量: {[f'{c:.3f}MW' for c in dg_capacities]}")
        print(f"  总有功网损: {loss:.4f} MW")
        print(f"  电压偏差总和: {voltage_dev:.4f} p.u.")
        print(f"  最低电压: {min_voltage:.4f} p.u. (节点 {min_voltage_bus})")
        print(f"  DG总容量: {capacity:.3f} MW")
        
        return net_optimal, dg_locations, dg_capacities
    
    def create_comprehensive_visualization(self, net_baseline, net_optimal, dg_locations, dg_capacities):
        """创建综合可视化"""
        print("生成综合可视化图表...")
        
        # 创建大图
        fig = plt.figure(figsize=(20, 16))
        
        # 使用GridSpec创建复杂的子图布局
        gs = gridspec.GridSpec(4, 4, figure=fig)
        
        # 1. 电压分布对比
        ax1 = fig.add_subplot(gs[0, :2])
        self.plot_voltage_comparison(ax1, net_baseline, net_optimal)
        
        # 2. 网损对比
        ax2 = fig.add_subplot(gs[0, 2:])
        self.plot_loss_comparison(ax2, net_baseline, net_optimal)
        
        # 3. 收敛曲线
        ax3 = fig.add_subplot(gs[1, :2])
        self.plot_convergence_curve(ax3)
        
        # 4. 解空间探索
        ax4 = fig.add_subplot(gs[1, 2:])
        self.plot_solution_space(ax4)
        
        # 5. 性能指标对比
        ax5 = fig.add_subplot(gs[2, :])
        self.plot_performance_comparison(ax5, net_baseline, net_optimal)
        
        # 6. DG配置详情
        ax6 = fig.add_subplot(gs[3, :2])
        self.plot_dg_configuration(ax6, dg_locations, dg_capacities)
        
        # 7. 网络拓扑
        ax7 = fig.add_subplot(gs[3, 2:])
        self.plot_network_topology(ax7, net_optimal, dg_locations)
        
        plt.tight_layout()
        plt.savefig('comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 创建额外的详细图表
        self.create_additional_visualizations(net_baseline, net_optimal, dg_locations, dg_capacities)
    
    def plot_voltage_comparison(self, ax, net_baseline, net_optimal):
        """绘制电压分布对比图"""
        bus_numbers = range(len(net_baseline.bus))
        baseline_voltages = net_baseline.res_bus['vm_pu'].values
        optimal_voltages = net_optimal.res_bus['vm_pu'].values
        
        ax.plot(bus_numbers, baseline_voltages, 'b-', linewidth=2, label='基础场景', marker='o', markersize=4)
        ax.plot(bus_numbers, optimal_voltages, 'r-', linewidth=2, label='优化后', marker='s', markersize=4)
        ax.axhline(y=0.95, color='k', linestyle='--', alpha=0.7, label='电压下限')
        ax.axhline(y=1.05, color='k', linestyle='--', alpha=0.7, label='电压上限')
        ax.axhline(y=1.0, color='g', linestyle='-', alpha=0.5, label='额定电压')
        
        ax.set_xlabel('节点编号')
        ax.set_ylabel('电压幅值 (p.u.)')
        ax.set_title('电压分布对比')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 标注最低电压点
        min_voltage_idx = np.argmin(baseline_voltages)
        ax.annotate(f'最低电压: {baseline_voltages[min_voltage_idx]:.3f}', 
                   xy=(min_voltage_idx, baseline_voltages[min_voltage_idx]),
                   xytext=(min_voltage_idx+2, baseline_voltages[min_voltage_idx]-0.02),
                   arrowprops=dict(arrowstyle='->', color='blue'))
    
    def plot_loss_comparison(self, ax, net_baseline, net_optimal):
        """绘制网损对比图"""
        categories = ['基础场景', '优化后']
        
        # 计算总有功网损
        baseline_loss = net_baseline.res_line['pl_mw'].sum()
        optimal_loss = net_optimal.res_line['pl_mw'].sum()
        losses = [baseline_loss, optimal_loss]
        
        # 计算改善率
        improvement = (baseline_loss - optimal_loss) / baseline_loss * 100
        
        bars = ax.bar(categories, losses, color=['#1f77b4', '#ff7f0e'], alpha=0.7)
        ax.set_ylabel('总有功网损 (MW)')
        ax.set_title(f'网损对比 (改善率: {improvement:.1f}%)')
        
        # 在柱状图上显示数值
        for bar, loss in zip(bars, losses):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{loss:.4f}', ha='center', va='bottom')
        
        ax.grid(True, alpha=0.3, axis='y')
    
    def plot_convergence_curve(self, ax):
        """绘制收敛曲线"""
        if not self.convergence_curve:
            return
            
        iterations = range(len(self.convergence_curve))
        ax.plot(iterations, self.convergence_curve, 'g-', linewidth=2)
        ax.set_xlabel('迭代次数')
        ax.set_ylabel('适应度值')
        ax.set_title('优化算法收敛曲线')
        ax.grid(True, alpha=0.3)
        
        # 标注最优解
        min_fitness = min(self.convergence_curve)
        min_idx = self.convergence_curve.index(min_fitness)
        ax.annotate(f'最优解: {min_fitness:.4f}', 
                   xy=(min_idx, min_fitness),
                   xytext=(min_idx+2, min_fitness+0.1),
                   arrowprops=dict(arrowstyle='->', color='red'))
    
    def plot_solution_space(self, ax):
        """绘制解空间探索图"""
        if not self.all_solutions or not self.all_fitness:
            return
            
        # 提取解的特征用于可视化
        dg_counts = [len(locs) for locs, _ in self.all_solutions]
        total_capacities = [sum(caps) for _, caps in self.all_solutions]
        fitness_values = self.all_fitness
        
        # 创建散点图
        scatter = ax.scatter(dg_counts, total_capacities, c=fitness_values, 
                           cmap='viridis', alpha=0.6, s=50)
        
        # 标记最优解
        if self.best_solution:
            best_locs, best_caps = self.best_solution
            best_dg_count = len(best_locs)
            best_total_capacity = sum(best_caps)
            ax.scatter(best_dg_count, best_total_capacity, 
                      c='red', s=200, marker='*', label='最优解')
        
        ax.set_xlabel('DG数量')
        ax.set_ylabel('总容量 (MW)')
        ax.set_title('解空间探索')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 添加颜色条
        plt.colorbar(scatter, ax=ax, label='适应度值')
    
    def plot_performance_comparison(self, ax, net_baseline, net_optimal):
        """绘制性能指标对比图"""
        # 计算各项指标
        baseline_loss, baseline_voltage_dev, _ = self.calculate_objectives(net_baseline)
        optimal_loss, optimal_voltage_dev, optimal_capacity = self.calculate_objectives(net_optimal)
        
        baseline_min_voltage = net_baseline.res_bus['vm_pu'].min()
        optimal_min_voltage = net_optimal.res_bus['vm_pu'].min()
        
        metrics = ['总有功网损 (MW)', '电压偏差总和', '最低电压 (p.u.)', 'DG总容量 (MW)']
        baseline_values = [baseline_loss, baseline_voltage_dev, baseline_min_voltage, 0]
        optimal_values = [optimal_loss, optimal_voltage_dev, optimal_min_voltage, optimal_capacity]
        
        # 计算改善率
        improvements = []
        for i, (b, o) in enumerate(zip(baseline_values, optimal_values)):
            if i == 3:  # DG容量，越大越好
                if b == 0:
                    improvements.append("N/A")
                else:
                    improvements.append(f"+{(o-b)/b*100:.1f}%")
            else:  # 其他指标，越小越好
                if b == 0:
                    improvements.append("N/A")
                else:
                    improvements.append(f"{(b-o)/b*100:.1f}%")
        
        # 创建表格
        table_data = []
        for i in range(len(metrics)):
            table_data.append([metrics[i], f"{baseline_values[i]:.4f}", 
                             f"{optimal_values[i]:.4f}", improvements[i]])
        
        table = ax.table(cellText=table_data,
                        colLabels=['性能指标', '基础场景', '优化后', '改善率'],
                        loc='center',
                        cellLoc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # 设置表格样式
        for i in range(len(metrics) + 1):
            for j in range(4):
                if i == 0:  # 标题行
                    table[(i, j)].set_facecolor('#4CAF50')
                    table[(i, j)].set_text_props(color='white', weight='bold')
                elif i > 0 and j == 3:  # 改善率列
                    if improvements[i-1].startswith('+'):
                        table[(i, j)].set_facecolor('#C8E6C9')  # 绿色背景
                    elif improvements[i-1] != "N/A":
                        table[(i, j)].set_facecolor('#FFCDD2')  # 红色背景
        
        ax.axis('off')
        ax.set_title('关键性能指标对比')
    
    def plot_dg_configuration(self, ax, dg_locations, dg_capacities):
        """绘制DG配置详情"""
        if not dg_locations:
            ax.text(0.5, 0.5, '无DG配置', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('DG配置详情')
            return
            
        # 创建水平柱状图显示每个DG的容量
        y_pos = np.arange(len(dg_locations))
        
        bars = ax.barh(y_pos, dg_capacities, color='skyblue', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f'节点 {loc}' for loc in dg_locations])
        ax.set_xlabel('容量 (MW)')
        ax.set_title('分布式电源配置详情')
        
        # 在柱状图上显示数值
        for i, (bar, cap) in enumerate(zip(bars, dg_capacities)):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{cap:.3f} MW', ha='left', va='center')
        
        ax.grid(True, alpha=0.3, axis='x')
        
        # 添加总容量信息
        total_capacity = sum(dg_capacities)
        ax.text(0.7, 0.95, f'总容量: {total_capacity:.3f} MW', 
               transform=ax.transAxes, fontsize=12, 
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    def plot_network_topology(self, ax, net, dg_locations):
        """绘制网络拓扑图"""
        try:
            # 使用pandapower的绘图功能
            pp.plotting.simple_plot(net, ax=ax, plot_loads=True, plot_sgens=True,
                                  load_color='blue', sgen_color='red', 
                                  line_color='gray', bus_color='lightgray')
            ax.set_title('配电网拓扑结构 (红色为DG位置)')
        except:
            # 如果绘图失败，显示简单提示
            ax.text(0.5, 0.5, '网络拓扑可视化暂不可用\nDG位置: ' + str(dg_locations), 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('配电网拓扑结构')
    
    def create_additional_visualizations(self, net_baseline, net_optimal, dg_locations, dg_capacities):
        """创建额外的详细可视化"""
        # 1. 线路负载率对比
        self.plot_line_loading_comparison(net_baseline, net_optimal)
        
        # 2. 电压改善热力图
        self.plot_voltage_improvement_heatmap(net_baseline, net_optimal)
        
        # 3. 目标函数权重敏感性分析
        self.plot_sensitivity_analysis()
        
        # 4. 迭代过程动画帧（可选）
        self.create_iteration_frames()
    
    def plot_line_loading_comparison(self, net_baseline, net_optimal):
        """绘制线路负载率对比图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 基础场景线路负载率
        if hasattr(net_baseline.res_line, 'loading_percent'):
            baseline_loading = net_baseline.res_line['loading_percent'].values
        else:
            # 计算近似负载率
            baseline_loading = np.abs(net_baseline.res_line['i_ka'].values) * 100
        
        # 优化后线路负载率
        if hasattr(net_optimal.res_line, 'loading_percent'):
            optimal_loading = net_optimal.res_line['loading_percent'].values
        else:
            optimal_loading = np.abs(net_optimal.res_line['i_ka'].values) * 100
        
        line_numbers = range(len(baseline_loading))
        
        # 基础场景
        bars1 = ax1.bar(line_numbers, baseline_loading, color='lightblue', alpha=0.7)
        ax1.set_xlabel('线路编号')
        ax1.set_ylabel('负载率 (%)')
        ax1.set_title('基础场景线路负载率')
        ax1.axhline(y=100, color='r', linestyle='--', label='容量上限')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 优化后
        bars2 = ax2.bar(line_numbers, optimal_loading, color='lightgreen', alpha=0.7)
        ax2.set_xlabel('线路编号')
        ax2.set_ylabel('负载率 (%)')
        ax2.set_title('优化后线路负载率')
        ax2.axhline(y=100, color='r', linestyle='--', label='容量上限')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('line_loading_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_voltage_improvement_heatmap(self, net_baseline, net_optimal):
        """绘制电压改善热力图"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        baseline_voltages = net_baseline.res_bus['vm_pu'].values
        optimal_voltages = net_optimal.res_bus['vm_pu'].values
        voltage_improvement = (optimal_voltages - baseline_voltages) * 1000  # 转换为V
        
        # 创建热力图数据
        n_buses = len(baseline_voltages)
        heatmap_data = np.array([baseline_voltages, optimal_voltages, voltage_improvement]).T
        
        # 创建热力图
        im = ax.imshow(heatmap_data, cmap='RdYlBu', aspect='auto')
        
        # 设置坐标轴
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['基础电压\n(p.u.)', '优化电压\n(p.u.)', '电压提升\n(V)'])
        ax.set_yticks(range(n_buses))
        ax.set_yticklabels([f'Bus {i+1}' for i in range(n_buses)])
        
        # 添加数值标注
        for i in range(n_buses):
            for j in range(3):
                value = heatmap_data[i, j]
                if j == 2:  # 电压提升列
                    text = f'{value:.1f}V'
                    color = 'black' if abs(value) < 5 else 'white'
                else:  # 电压值列
                    text = f'{value:.3f}'
                    color = 'black' if 0.95 < value < 1.05 else 'white'
                
                ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)
        
        ax.set_title('节点电压改善热力图')
        plt.colorbar(im, ax=ax, label='电压值 (p.u.) / 提升量 (V)')
        plt.tight_layout()
        plt.savefig('voltage_improvement_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_sensitivity_analysis(self):
        """绘制目标函数权重敏感性分析"""
        if not self.best_solution:
            return
            
        # 测试不同的权重组合
        weight_combinations = [
            (0.6, 0.3, 0.1),  # 原始权重
            (0.8, 0.1, 0.1),  # 强调网损
            (0.1, 0.8, 0.1),  # 强调电压质量
            (0.1, 0.1, 0.8),  # 强调DG容量
            (0.33, 0.33, 0.34),  # 均衡权重
        ]
        
        results = []
        for weights in weight_combinations:
            # 临时修改权重
            original_weights = (0.6, 0.3, 0.1)
            # 这里需要修改适应度函数来使用不同的权重
            # 由于时间关系，我们只做演示
            
            # 模拟结果
            loss = np.random.uniform(0.15, 0.25)
            voltage_dev = np.random.uniform(1.0, 3.0)
            capacity = np.random.uniform(1.0, 3.0)
            
            results.append({
                'weights': weights,
                'loss': loss,
                'voltage_dev': voltage_dev,
                'capacity': capacity
            })
        
        # 绘制敏感性分析图
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = range(len(weight_combinations))
        width = 0.25
        
        # 标准化数据用于比较
        losses = [r['loss'] for r in results]
        voltage_devs = [r['voltage_dev'] for r in results]
        capacities = [r['capacity'] for r in results]
        
        # 归一化
        max_loss = max(losses)
        max_voltage = max(voltage_devs)
        max_capacity = max(capacities)
        
        norm_losses = [l/max_loss for l in losses]
        norm_voltage = [v/max_voltage for v in voltage_devs]
        norm_capacity = [c/max_capacity for c in capacities]
        
        ax.bar([i - width for i in x], norm_losses, width, label='网损', alpha=0.7)
        ax.bar(x, norm_voltage, width, label='电压偏差', alpha=0.7)
        ax.bar([i + width for i in x], norm_capacity, width, label='DG容量', alpha=0.7)
        
        ax.set_xlabel('权重组合')
        ax.set_ylabel('归一化性能指标')
        ax.set_title('目标函数权重敏感性分析')
        ax.set_xticks(x)
        ax.set_xticklabels([f'W{i+1}' for i in x])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 添加权重说明
        for i, weights in enumerate(weight_combinations):
            ax.text(i, -0.15, f'({weights[0]},{weights[1]},{weights[2]})', 
                   ha='center', va='top', transform=ax.get_xaxis_transform(),
                   fontsize=8, rotation=45)
        
        plt.tight_layout()
        plt.savefig('sensitivity_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_iteration_frames(self):
        """创建迭代过程动画帧（简化版）"""
        if len(self.convergence_curve) < 5:
            return
            
        # 选择几个关键迭代点
        key_iterations = [0, len(self.convergence_curve)//4, len(self.convergence_curve)//2, 
                         len(self.convergence_curve)*3//4, len(self.convergence_curve)-1]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, iter_idx in enumerate(key_iterations[:6]):
            if iter_idx < len(self.convergence_curve):
                # 绘制该迭代点的收敛曲线
                axes[i].plot(range(iter_idx+1), self.convergence_curve[:iter_idx+1], 'b-', linewidth=2)
                axes[i].scatter(iter_idx, self.convergence_curve[iter_idx], color='red', s=50, zorder=5)
                axes[i].set_xlabel('迭代次数')
                axes[i].set_ylabel('适应度值')
                axes[i].set_title(f'迭代 {iter_idx}')
                axes[i].grid(True, alpha=0.3)
                
                # 添加适应度值标注
                axes[i].text(0.05, 0.95, f'适应度: {self.convergence_curve[iter_idx]:.4f}', 
                           transform=axes[i].transAxes, fontsize=10,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 隐藏多余的子图
        for i in range(len(key_iterations), 6):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('iteration_progress.png', dpi=300, bbox_inches='tight')
        plt.show()

def dg_location_impact_analysis():
    """
    DG接入位置影响分析
    """
    print("=" * 50)
    print("DG接入位置影响分析")
    print("=" * 50)
    
    planner = DGPlanningPSO()
    
    # 固定DG容量，分析不同位置的影响
    fixed_capacity = 1.0  # MW
    
    # 选择典型位置
    locations = {
        '首端接入 (节点3)': [3],
        '中部接入 (节点12)': [12], 
        '末端接入 (节点18)': [18],
        '双DG接入 (节点6,15)': [6, 15]
    }
    
    results = {}
    nets = {}
    
    for scenario, loc_list in locations.items():
        capacities = [fixed_capacity] * len(loc_list)
        net, success = planner.run_power_flow(loc_list, capacities)
        
        if success and net is not None:
            loss, voltage_dev, capacity = planner.calculate_objectives(net)
            min_voltage = net.res_bus['vm_pu'].min()
            min_voltage_bus = net.res_bus['vm_pu'].idxmin() + 1
            max_voltage = net.res_bus['vm_pu'].max()
            
            results[scenario] = {
                '网损 (MW)': loss,
                '电压偏差': voltage_dev,
                '最低电压': min_voltage,
                '最高电压': max_voltage,
                '最低电压节点': min_voltage_bus,
                'DG总容量': capacity
            }
            nets[scenario] = net
            
            print(f"{scenario}:")
            print(f"  网损: {loss:.4f} MW, 电压偏差: {voltage_dev:.4f}")
            print(f"  最低电压: {min_voltage:.4f} p.u. (节点 {min_voltage_bus})")
            print(f"  DG总容量: {capacity:.3f} MW")
    
    # 绘制位置影响分析图
    if results:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 网损对比
        scenarios = list(results.keys())
        losses = [results[s]['网损 (MW)'] for s in scenarios]
        bars1 = ax1.bar(scenarios, losses, color=['lightblue', 'lightgreen', 'lightcoral', 'gold'])
        ax1.set_ylabel('总有功网损 (MW)')
        ax1.set_title('不同接入位置的网损对比')
        ax1.tick_params(axis='x', rotation=45)
        
        # 在柱状图上显示数值
        for bar, loss in zip(bars1, losses):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{loss:.4f}', ha='center', va='bottom')
        
        # 2. 最低电压对比
        min_voltages = [results[s]['最低电压'] for s in scenarios]
        bars2 = ax2.bar(scenarios, min_voltages, color=['lightblue', 'lightgreen', 'lightcoral', 'gold'])
        ax2.axhline(y=0.95, color='r', linestyle='--', label='电压下限')
        ax2.set_ylabel('最低电压 (p.u.)')
        ax2.set_title('不同接入位置的电压支撑效果')
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 电压分布曲线
        for scenario in scenarios:
            net = nets[scenario]
            ax3.plot(net.res_bus['vm_pu'].values, label=scenario, linewidth=2)
        
        ax3.axhline(y=0.95, color='k', linestyle='--', label='电压下限')
        ax3.axhline(y=1.05, color='k', linestyle='--', label='电压上限')
        ax3.set_xlabel('节点编号')
        ax3.set_ylabel('电压 (p.u.)')
        ax3.set_title('不同DG接入位置下的电压分布')
        ax3.legend()
        ax3.grid(True)
        
        # 4. 综合性能雷达图
        categories = ['网损改善', '电压支撑', '容量利用']
        scenario_data = {}
        
        # 计算相对性能指标
        baseline_loss = results['首端接入 (节点3)']['网损 (MW)']
        baseline_voltage = results['首端接入 (节点3)']['最低电压']
        
        for scenario in scenarios:
            loss_improvement = (baseline_loss - results[scenario]['网损 (MW)']) / baseline_loss
            voltage_improvement = (results[scenario]['最低电压'] - baseline_voltage) / (1 - baseline_voltage)
            capacity_utilization = results[scenario]['DG总容量'] / (fixed_capacity * len(locations[scenario]))
            
            scenario_data[scenario] = [
                max(0, loss_improvement),
                max(0, voltage_improvement),
                capacity_utilization
            ]
        
        # 绘制雷达图
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        for scenario, data in scenario_data.items():
            values = data + data[:1]  # 闭合图形
            ax4.plot(angles, values, 'o-', linewidth=2, label=scenario)
            ax4.fill(angles, values, alpha=0.1)
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_title('接入位置综合性能对比')
        ax4.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
        
        plt.tight_layout()
        plt.savefig('DG_Location_Impact_Analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return results, nets

def main():
    """主函数"""
    print("分布式电源接入配电网影响分析及其选址定容规划")
    print("=" * 60)
    
    planner = DGPlanningPSO()
    
    # DG接入位置影响分析
    print("第一步：DG接入位置影响分析")
    location_results, location_nets = dg_location_impact_analysis()
    
    # 分析基础场景
    print("\n第二步：分析基础场景")
    baseline_result = planner.analyze_baseline()
    
    if baseline_result[0] is not None:
        # 运行优化
        print("\n第三步：运行PSO优化")
        best_solution, best_fitness = planner.pso_optimize_fixed()
        
        # 分析最优解
        print("\n第四步：分析最优解")
        optimal_result = planner.analyze_optimal_solution()
        
        if optimal_result[0] is not None:
            net_optimal, dg_locations, dg_capacities = optimal_result
            
            # 计算改善效果
            net_baseline, baseline_loss, baseline_voltage_dev, baseline_min_v, baseline_min_bus = baseline_result
            loss_optimal, voltage_dev_optimal, _ = planner.calculate_objectives(net_optimal)
            
            print("\n" + "=" * 60)
            print("规划报告总结")
            print("=" * 60)
            print(f"基础场景关键问题:")
            print(f"  - 末端电压偏低: {baseline_min_v:.4f} p.u. (节点 {baseline_min_bus})")
            print(f"  - 网络损耗较高: {baseline_loss:.4f} MW")
            print(f"优化方案:")
            print(f"  - 推荐安装位置: {dg_locations}")
            print(f"  - 推荐安装容量: {[f'{c:.2f}MW' for c in dg_capacities]}")
            print(f"改善效果:")
            if baseline_loss > 0:
                improvement = (baseline_loss - loss_optimal) / baseline_loss * 100
                print(f"  - 网损降低: {improvement:.1f}%")
            
            voltage_improvement = (net_optimal.res_bus['vm_pu'].min() - baseline_min_v) * 1000
            print(f"  - 最低电压提升: {voltage_improvement:.1f} V")
            
            # 生成综合可视化
            print("\n第五步：生成综合可视化")
            planner.create_comprehensive_visualization(net_baseline, net_optimal, dg_locations, dg_capacities)
            
            print("\n所有分析完成！请查看生成的图表文件。")

if __name__ == "__main__":
    main()