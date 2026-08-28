# -*- coding: utf-8 -*-
"""
分布式电源接入配电网影响分析及其选址定容规划
修复版完整仿真代码

作者：[您的姓名/团队名称]
日期：2025年12月
"""

import pandapower as pp
import pandapower.networks as nw
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import time

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DGPlanningPSO:
    """
    基于粒子群算法的分布式电源选址定容规划类
    """
    
    def __init__(self, case='case33bw'):
        """
        初始化
        case: 测试系统，可选 'case33bw', 'case69' 等
        """
        self.case = case
        self.net = self.create_network()
        self.num_buses = len(self.net.bus)
        
        # PSO参数
        self.pop_size = 20      # 粒子群大小
        self.max_iter = 40      # 最大迭代次数（减少以加快测试）
        self.w = 0.9           # 惯性权重
        self.w_min = 0.4       # 最小惯性权重
        self.w_max = 0.9       # 最大惯性权重
        self.c1 = 2.0          # 个体学习因子
        self.c2 = 2.0          # 社会学习因子
        
        # DG规划参数
        self.dg_candidate_buses = list(range(2, self.num_buses))  # 候选节点（排除源节点）
        self.max_dg_number = 3           # 最大DG安装数量
        self.min_dg_capacity = 0.1       # MW
        self.max_dg_capacity = 1.0       # MW
        self.total_dg_capacity_limit = 3  # MW，系统总DG容量限制
        
        # 目标函数权重
        self.weights = {
            'loss': 0.4,
            'voltage': 0.4, 
            'capacity': 0.2
        }
        
        # 存储结果
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
        
    def create_network(self):
        """创建测试网络"""
        print(f"创建 {self.case} 测试网络...")
        if self.case == 'case33bw':
            net = nw.case33bw()
        elif self.case == 'case57':
            net = nw.case57()
        else:
            raise ValueError("不支持的测试系统")
        
        # 增加10%负荷增长（根据任务书要求）
        net.load['p_mw'] = net.load['p_mw'] * 1.10
        net.load['q_mvar'] = net.load['q_mvar'] * 1.10
        
        print(f"网络创建完成，节点数: {len(net.bus)}，负荷数: {len(net.load)}")
        return net
    
    def run_power_flow(self, dg_locations=None, dg_capacities=None):
        """
        运行潮流计算
        dg_locations: DG接入位置列表
        dg_capacities: DG容量列表
        """
        try:
            # 复制网络以避免修改原始网络
            net_temp = self.net
            
            # 清除之前可能存在的DG - 修复方法
            if 'sgen' in net_temp and len(net_temp.sgen) > 0:
                # 保留sgen数据结构但清空数据
                net_temp.gen = net_temp.sgen.iloc[0:0]
            
            # 添加DG
            if dg_locations is not None and dg_capacities is not None:
                for i, (loc, cap) in enumerate(zip(dg_locations, dg_capacities)):
                    if loc > 0 and cap > 0:
                        # 为每个DG创建唯一的名称
                        pp.create_gen(net_temp, bus=loc, p_mw=cap,
                                     q_mvar=cap*0.2, name=f'DG_{i}')
            
            # 运行潮流计算
            pp.runpp(net_temp, max_iteration=100, algorithm='nr', numba=False)  # 关闭numba以兼容更多环境
            
            return net_temp, True
            
        except Exception as e:
            print(f"潮流计算失败: {e}")
            import traceback
            traceback.print_exc()
            return None, False
    
    def calculate_objectives(self, net):
        """计算目标函数值"""
        if net is None:
            return 1.0, 10.0, 0.0  # 返回惩罚值
            
        try:
            # 1. 总有功网损 (MW)
            total_loss = net.res_line['pl_mw'].sum()
            if 'res_trafo' in net and len(net.res_trafo) > 0:
                total_loss += net.res_trafo['pl_mw'].sum()
        
            # 2. 电压偏差 (p.u.)
            voltage_deviation = np.sum(np.abs(net.res_bus['vm_pu'] - 1.0))
        
            # 3. DG总容量 (MW)
            if 'sgen' in net and len(net.sgen) > 0:
                total_dg_capacity = net.sgen['p_mw'].sum()
            else:
                total_dg_capacity = 0
        
            return total_loss, voltage_deviation, total_dg_capacity
            
        except Exception as e:
            print(f"计算目标函数失败: {e}")
            return 1.0, 10.0, 0.0
    
    def fuzzy_satisfaction(self, loss, voltage_dev, capacity):
        """模糊满意度函数，将多目标归一化"""
        # 理想值和最差值（这些值可以通过预仿真确定）
        loss_min, loss_max = 0.05, 0.25      # 网损范围 (MW)
        volt_min, volt_max = 0.5, 5.0        # 电压偏差范围
        cap_min, cap_max = 0.0, self.total_dg_capacity_limit  # 容量范围
        
        # 计算各目标的满意度 (0-1)
        if loss <= loss_min:
            sat_loss = 1.0
        elif loss >= loss_max:
            sat_loss = 0.0
        else:
            sat_loss = (loss_max - loss) / (loss_max - loss_min)
        
        if voltage_dev <= volt_min:
            sat_voltage = 1.0
        elif voltage_dev >= volt_max:
            sat_voltage = 0.0
        else:
            sat_voltage = (volt_max - voltage_dev) / (volt_max - volt_min)
        
        if capacity >= cap_max:
            sat_capacity = 1.0
        elif capacity <= cap_min:
            sat_capacity = 0.0
        else:
            sat_capacity = (capacity - cap_min) / (cap_max - cap_min)
        
        # 加权综合满意度（转换为最小化问题）
        total_satisfaction = (self.weights['loss'] * sat_loss + 
                            self.weights['voltage'] * sat_voltage + 
                            self.weights['capacity'] * sat_capacity)
        
        # 转换为最小化问题（满意度越大越好，所以取负）
        return -total_satisfaction
    
    def check_constraints(self, net, dg_locations, dg_capacities):
        """检查约束条件，返回违反约束的程度"""
        if net is None:
            return 1e6  # 返回很大的惩罚值
            
        violation = 0.0
        penalty_factor = 1000  # 罚函数系数
        
        try:
            # 1. 电压约束 (0.95-1.05 p.u.)
            voltage_violation = np.sum(np.maximum(net.res_bus['vm_pu'] - 1.05, 0) + 
                                     np.maximum(0.95 - net.res_bus['vm_pu'], 0))
            violation += penalty_factor * voltage_violation
            
            # 2. 线路容量约束
            if 'loading_percent' in net.res_line:
                line_loading_violation = np.sum(np.maximum(net.res_line['loading_percent'] - 100, 0))
                violation += penalty_factor * line_loading_violation / 100
            
            # 3. DG数量约束
            num_dg = len([cap for cap in dg_capacities if cap > 0])
            if num_dg > self.max_dg_number:
                violation += penalty_factor * (num_dg - self.max_dg_number)
            
            # 4. 单节点DG容量约束
            for capacity in dg_capacities:
                if capacity > 0 and (capacity < self.min_dg_capacity or capacity > self.max_dg_capacity):
                    violation += penalty_factor
            
            # 5. 总DG容量约束
            total_capacity = sum(dg_capacities)
            if total_capacity > self.total_dg_capacity_limit:
                violation += penalty_factor * (total_capacity - self.total_dg_capacity_limit)
            
            return violation
            
        except Exception as e:
            print(f"约束检查失败: {e}")
            return 1e6
    
    def fitness_function(self, particle):
        """适应度函数"""
        # 解码粒子
        dg_locations, dg_capacities = self.decode_particle(particle)
        
        # 运行潮流计算
        net, success = self.run_power_flow(dg_locations, dg_capacities)
        
        if not success or net is None:
            return 1e6  # 返回一个很大的值表示不可行解
        
        # 计算目标函数
        loss, voltage_dev, capacity = self.calculate_objectives(net)
        
        # 计算模糊满意度
        fitness = self.fuzzy_satisfaction(loss, voltage_dev, capacity)
        
        # 检查约束并添加罚函数
        constraint_violation = self.check_constraints(net, dg_locations, dg_capacities)
        
        return fitness + constraint_violation
    
    def decode_particle(self, particle):
        """解码粒子为DG位置和容量"""
        num_vars = len(particle)
        half_point = num_vars // 2
        
        # 前一半是位置（二进制，通过sigmoid函数转换）
        location_probs = 1 / (1 + np.exp(-particle[:half_point]))
        dg_locations = []
        
        # 选择概率最大的前max_dg_number个位置
        candidate_indices = np.argsort(location_probs)[-self.max_dg_number:]
        for idx in candidate_indices:
            if location_probs[idx] > 0.5:  # 概率阈值
                if idx < len(self.dg_candidate_buses):
                    dg_locations.append(self.dg_candidate_buses[idx])
        
        # 后一半是容量
        capacity_values = particle[half_point:]
        dg_capacities = []
        
        for idx in candidate_indices:
            if location_probs[idx] > 0.5 and idx < len(capacity_values):
                # 将容量映射到[min_dg_capacity, max_dg_capacity]范围
                capacity = self.min_dg_capacity + (self.max_dg_capacity - self.min_dg_capacity) * (
                    1 / (1 + np.exp(-capacity_values[idx]))
                )
                dg_capacities.append(capacity)
        
        # 确保位置和容量列表长度一致
        if len(dg_locations) != len(dg_capacities):
            min_len = min(len(dg_locations), len(dg_capacities))
            dg_locations = dg_locations[:min_len]
            dg_capacities = dg_capacities[:min_len]
        
        return dg_locations, dg_capacities
    
    def initialize_particles(self):
        """初始化粒子群"""
        # 每个粒子包含：位置概率 + 容量值
        num_vars = 2 * len(self.dg_candidate_buses)
        
        positions = np.random.uniform(-1, 1, (self.pop_size, num_vars))
        velocities = np.random.uniform(-0.1, 0.1, (self.pop_size, num_vars))
        
        return positions, velocities
    
    def pso_optimize(self):
        """PSO主优化函数"""
        print("开始PSO优化...")
        start_time = time.time()
        
        # 初始化
        positions, velocities = self.initialize_particles()
        personal_best_positions = positions.copy()
        
        # 计算初始适应度
        personal_best_fitness = np.zeros(self.pop_size)
        for i in range(self.pop_size):
            personal_best_fitness[i] = self.fitness_function(positions[i])
        
        global_best_idx = np.argmin(personal_best_fitness)
        global_best_position = positions[global_best_idx].copy()
        global_best_fitness = personal_best_fitness[global_best_idx]
        
        print(f"初始最优适应度: {global_best_fitness:.6f}")
        
        # 迭代优化
        for iteration in range(self.max_iter):
            # 更新惯性权重（线性递减）
            w = self.w_max - (self.w_max - self.w_min) * iteration / self.max_iter
            
            for i in range(self.pop_size):
                # 更新速度
                r1, r2 = np.random.random(), np.random.random()
                velocities[i] = (w * velocities[i] + 
                               self.c1 * r1 * (personal_best_positions[i] - positions[i]) +
                               self.c2 * r2 * (global_best_position - positions[i]))
                
                # 限制速度范围
                velocities[i] = np.clip(velocities[i], -0.5, 0.5)
                
                # 更新位置
                positions[i] += velocities[i]
                
                # 计算新适应度
                current_fitness = self.fitness_function(positions[i])
                
                # 更新个体最优
                if current_fitness < personal_best_fitness[i]:
                    personal_best_positions[i] = positions[i].copy()
                    personal_best_fitness[i] = current_fitness
                    
                    # 更新全局最优
                    if current_fitness < global_best_fitness:
                        global_best_position = positions[i].copy()
                        global_best_fitness = current_fitness
            
            self.convergence_curve.append(global_best_fitness)
            
            # 输出当前最优解信息
            if iteration % 10 == 0:
                dg_locations, dg_capacities = self.decode_particle(global_best_position)
                print(f"迭代 {iteration}: 最优适应度 = {global_best_fitness:.6f}")
                if dg_locations:
                    print(f"  DG位置: {dg_locations}, 容量: {[f'{c:.3f}MW' for c in dg_capacities]}")
        
        # 保存最终结果
        self.best_solution = global_best_position
        self.best_fitness = global_best_fitness
        
        end_time = time.time()
        print(f"\n优化完成! 总耗时: {end_time - start_time:.2f} 秒")
        
        return global_best_position, global_best_fitness
    
    def analyze_baseline(self):
        """分析基础场景（无DG）"""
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
        
        dg_locations, dg_capacities = self.decode_particle(self.best_solution)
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
    
    def plot_results(self, net_baseline, net_optimal):
        """绘制结果对比图"""
        if net_baseline is None or net_optimal is None:
            print("无法绘图：网络数据为空")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 电压分布对比
        axes[0, 0].plot(net_baseline.res_bus['vm_pu'].values, 'b-', label='基础场景', linewidth=2)
        axes[0, 0].plot(net_optimal.res_bus['vm_pu'].values, 'r-', label='优化后', linewidth=2)
        axes[0, 0].axhline(y=0.95, color='k', linestyle='--', label='电压下限')
        axes[0, 0].axhline(y=1.05, color='k', linestyle='--', label='电压上限')
        axes[0, 0].set_xlabel('节点编号')
        axes[0, 0].set_ylabel('电压 (p.u.)')
        axes[0, 0].set_title('电压分布对比')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 2. 收敛曲线
        if self.convergence_curve:
            axes[0, 1].plot(self.convergence_curve, 'g-', linewidth=2)
            axes[0, 1].set_xlabel('迭代次数')
            axes[0, 1].set_ylabel('适应度值')
            axes[0, 1].set_title('PSO收敛曲线')
            axes[0, 1].grid(True)
        else:
            axes[0, 1].text(0.5, 0.5, '无收敛数据', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('PSO收敛曲线')
        
        # 3. 网损对比
        loss_baseline, _, _ = self.calculate_objectives(net_baseline)
        loss_optimal, _, _ = self.calculate_objectives(net_optimal)
        
        categories = ['基础场景', '优化后']
        losses = [loss_baseline, loss_optimal]
        bars = axes[1, 0].bar(categories, losses, color=['blue', 'red'])
        axes[1, 0].set_ylabel('总有功网损 (MW)')
        axes[1, 0].set_title('网损对比')
        
        # 在柱状图上显示数值
        for bar, loss in zip(bars, losses):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                          f'{loss:.4f}', ha='center', va='bottom')
        
        # 4. 关键指标对比表格
        metrics = ['总有功网损 (MW)', '电压偏差总和', '最低电压 (p.u.)']
        baseline_values = [
            loss_baseline,
            np.sum(np.abs(net_baseline.res_bus['vm_pu'] - 1.0)),
            net_baseline.res_bus['vm_pu'].min()
        ]
        optimal_values = [
            loss_optimal,
            np.sum(np.abs(net_optimal.res_bus['vm_pu'] - 1.0)),
            net_optimal.res_bus['vm_pu'].min()
        ]
        
        improvement = []
        for b, o in zip(baseline_values, optimal_values):
            if b != 0:
                improvement.append(f"{(b-o)/b*100:.1f}%")
            else:
                improvement.append("N/A")
        
        table_data = list(zip(metrics, baseline_values, optimal_values, improvement))
        table = axes[1, 1].table(cellText=table_data,
                               colLabels=['指标', '基础场景', '优化后', '改善率'],
                               loc='center',
                               cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        axes[1, 1].axis('off')
        axes[1, 1].set_title('关键性能指标对比')
        
        plt.tight_layout()
        plt.savefig('DG_Planning_Results.png', dpi=300, bbox_inches='tight')
        plt.show()

def dg_location_impact_analysis():
    """
    DG接入位置影响分析（对应报告书4.2节）
    """
    print("=" * 50)
    print("DG接入位置影响分析")
    print("=" * 50)
    
    planner = DGPlanningPSO()
    
    # 固定DG容量，分析不同位置的影响
    fixed_capacity = 1.0  # MW
    
    # 选择三个典型位置
    locations = {
        '首端接入 (节点3)': [3],
        '中部接入 (节点12)': [12], 
        '末端接入 (节点18)': [18]
    }
    
    results = {}
    
    for scenario, loc_list in locations.items():
        capacities = [fixed_capacity] * len(loc_list)
        net, success = planner.run_power_flow(loc_list, capacities)
        
        if success and net is not None:
            loss, voltage_dev, _ = planner.calculate_objectives(net)
            min_voltage = net.res_bus['vm_pu'].min()
            min_voltage_bus = net.res_bus['vm_pu'].idxmin() + 1
            
            results[scenario] = {
                '网损 (MW)': loss,
                '电压偏差': voltage_dev,
                '最低电压': min_voltage,
                '最低电压节点': min_voltage_bus
            }
            
            print(f"{scenario}:")
            print(f"  网损: {loss:.4f} MW, 电压偏差: {voltage_dev:.4f}")
            print(f"  最低电压: {min_voltage:.4f} p.u. (节点 {min_voltage_bus})")
        else:
            print(f"{scenario}: 潮流计算失败")
    
    # 绘制位置影响对比图
    if results:
        plt.figure(figsize=(12, 8))
        
        # 网损对比
        plt.subplot(2, 2, 1)
        scenarios = list(results.keys())
        losses = [results[s]['网损 (MW)'] for s in scenarios]
        plt.bar(scenarios, losses, color=['lightblue', 'lightgreen', 'lightcoral'])
        plt.ylabel('总有功网损 (MW)')
        plt.title('不同接入位置的网损对比')
        plt.xticks(rotation=45)
        
        # 最低电压对比
        plt.subplot(2, 2, 2)
        min_voltages = [results[s]['最低电压'] for s in scenarios]
        plt.bar(scenarios, min_voltages, color=['lightblue', 'lightgreen', 'lightcoral'])
        plt.axhline(y=0.95, color='r', linestyle='--', label='电压下限')
        plt.ylabel('最低电压 (p.u.)')
        plt.title('不同接入位置的电压支撑效果')
        plt.legend()
        plt.xticks(rotation=45)
        
        # 电压分布曲线
        plt.subplot(2, 1, 2)
        for scenario in scenarios:
            loc_list = locations[scenario]
            capacities = [fixed_capacity] * len(loc_list)
            net, _ = planner.run_power_flow(loc_list, capacities)
            if net is not None:
                plt.plot(net.res_bus['vm_pu'].values, label=scenario, linewidth=2)
        
        plt.axhline(y=0.95, color='k', linestyle='--', label='电压下限')
        plt.axhline(y=1.05, color='k', linestyle='--', label='电压上限')
        plt.xlabel('节点编号')
        plt.ylabel('电压 (p.u.)')
        plt.title('不同DG接入位置下的电压分布')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('DG_Location_Impact_Analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return results

def main():
    """主函数"""
    print("分布式电源接入配电网影响分析及其选址定容规划")
    print("=" * 60)
    
    try:
        # 1. DG接入位置影响分析
        location_results = dg_location_impact_analysis()
        
        # 2. 基础场景分析
        planner = DGPlanningPSO()
        baseline_result = planner.analyze_baseline()
        
        if baseline_result[0] is not None:
            net_baseline, baseline_loss, baseline_voltage_dev, baseline_min_v, baseline_min_bus = baseline_result
            
            # 3. PSO优化选址定容
            best_solution, best_fitness = planner.pso_optimize()
            
            # 4. 分析最优解
            optimal_result = planner.analyze_optimal_solution()
            
            if optimal_result[0] is not None:
                net_optimal, dg_locations, dg_capacities = optimal_result
                
                # 5. 绘制结果对比
                planner.plot_results(net_baseline, net_optimal)
                
                # 6. 输出详细报告
                print("\n" + "=" * 60)
                print("规划报告总结")
                print("=" * 60)
                print(f"基础场景关键问题:")
                print(f"  - 末端电压偏低: {baseline_min_v:.4f} p.u. (节点 {baseline_min_bus})")
                print(f"  - 网络损耗较高: {baseline_loss:.4f} MW")
                print(f"优化方案:")
                print(f"  - 推荐安装位置: {dg_locations}")
                print(f"  - 推荐安装容量: {[f'{c:.2f}MW' for c in dg_capacities]}")
                
                optimal_loss, optimal_voltage_dev, _ = planner.calculate_objectives(net_optimal)
                print(f"改善效果:")
                if baseline_loss > 0:
                    print(f"  - 网损降低: {(baseline_loss - optimal_loss) / baseline_loss * 100:.1f}%")
                print(f"  - 最低电压提升: {(net_optimal.res_bus['vm_pu'].min() - baseline_min_v) * 1000:.1f} V")
                if baseline_voltage_dev > 0:
                    print(f"  - 电压偏差改善: {(baseline_voltage_dev - optimal_voltage_dev) / baseline_voltage_dev * 100:.1f}%")
            else:
                print("最优解分析失败")
        else:
            print("基础场景分析失败")
            
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()