"""
main_part_2.3_enhanced.py
增强版分布式电源选址定容规划仿真程序
考虑新能源出力波动场景
"""

import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
from new_energy_scenario_generator import RenewableScenarioGenerator
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')


class EnhancedDGPlanningOptimizer:
    def __init__(self, distribution_network, load_growth_rate=0.1, n_scenarios=200, n_reduced=2):
        """
        增强版DG规划优化器 - 考虑新能源出力波动场景

        Parameters:
        distribution_network: 配电网对象
        load_growth_rate: 负荷增长率
        n_scenarios: 生成的总场景数
        n_reduced: 缩减后的场景数
        """
        self.dn = distribution_network
        self.network = distribution_network.net
        self.load_growth_rate = load_growth_rate
        self.n_scenarios = n_scenarios
        self.n_reduced = n_reduced
        self.base_loads = {}
        self.optimization_history = []

        # 场景相关数据
        self.scenario_generator = None
        self.wind_capacity = 0
        self.pv_capacity = 0
        self.reduced_scenarios = None
        self.scenario_weights = None

        # 记录基础负载
        self._record_base_loads()

    def _record_base_loads(self):
        """记录基础负载值"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            base_power = self.network.load.at[load_idx, 'p_mw']
            self.base_loads[bus_idx] = base_power

    def generate_and_reduce_scenarios(self, wind_capacity=2.0, pv_capacity=1.5,
                                      latitude=32.0, longitude=118.0):
        """
        生成并缩减新能源出力场景

        Parameters:
        wind_capacity: 风电装机容量(MW)
        pv_capacity: 光伏装机容量(MW)
        latitude: 地理纬度
        longitude: 地理经度
        """
        print(f"生成新能源出力场景集 ({self.n_scenarios}个场景)...")
        self.wind_capacity = wind_capacity
        self.pv_capacity = pv_capacity

        # 创建场景生成器
        self.scenario_generator = RenewableScenarioGenerator(
            n_scenarios=self.n_scenarios,
            time_steps=24
        )

        # 生成风光联合场景（百分比形式）
        combined_scenarios = self.scenario_generator.generate_annual_scenarios(
            wind_capacity=wind_capacity,
            pv_capacity=pv_capacity,
            latitude=latitude,
            longitude=longitude
        )

        # 使用K-means进行场景缩减
        print(f"使用K-means缩减场景至 {self.n_reduced} 个...")
        self.reduced_scenarios, selected_indices = self._reduce_scenarios_kmeans(
            combined_scenarios,
            n_clusters=self.n_reduced
        )

        # 计算场景权重（基于聚类大小）
        self.scenario_weights = self._calculate_scenario_weights(
            combined_scenarios,
            selected_indices
        )

        print(f"场景生成与缩减完成，选中场景索引: {selected_indices}")
        print(f"场景权重: {[f'{w:.3f}' for w in self.scenario_weights]}")

        return self.reduced_scenarios, self.scenario_weights

    def _reduce_scenarios_kmeans(self, scenarios, n_clusters):
        """K-means场景缩减"""
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(scenarios)

        reduced_scenarios = []
        selected_indices = []

        for i in range(n_clusters):
            cluster_mask = kmeans.labels_ == i
            cluster_data = scenarios[cluster_mask]
            center = kmeans.cluster_centers_[i]

            # 选择距离中心最近的实际场景
            distances = np.linalg.norm(cluster_data - center, axis=1)
            nearest_idx = np.argmin(distances)

            reduced_scenarios.append(cluster_data[nearest_idx])
            selected_indices.append(np.where(cluster_mask)[0][nearest_idx])

        return np.array(reduced_scenarios), selected_indices

    def _calculate_scenario_weights(self, original_scenarios, selected_indices):
        """计算场景权重（基于聚类大小）"""
        kmeans = KMeans(n_clusters=len(selected_indices), random_state=42, n_init=10)
        kmeans.fit(original_scenarios)

        weights = []
        for i in range(len(selected_indices)):
            cluster_size = np.sum(kmeans.labels_ == i)
            weights.append(cluster_size / len(original_scenarios))

        return np.array(weights)

    def apply_load_growth(self):
        """应用负荷增长"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            if bus_idx in self.base_loads:
                base_power = self.base_loads[bus_idx]
                new_power = base_power * (1 + self.load_growth_rate)
                self.network.load.at[load_idx, 'p_mw'] = new_power
                self.network.load.at[load_idx, 'q_mvar'] = new_power * 0.6

    def evaluate_scenario_performance(self, dg_locations, dg_capacities):
        """
        评估DG配置在所有场景下的综合性能

        Parameters:
        dg_locations: DG位置列表
        dg_capacities: DG容量列表

        Returns:
        weighted_metrics: 加权综合指标
        """
        # 清除现有DG
        self.network.sgen = self.network.sgen.iloc[0:0]

        # 添加所有DG单元
        for i, (location, capacity) in enumerate(zip(dg_locations, dg_capacities)):
            pp.create_sgen(self.network, bus=location,
                           p_mw=capacity, q_mvar=capacity * 0.32868,
                           name=f"DG_Unit_{i}")

        # 存储所有场景的24小时结果
        all_scenario_results = []

        # 对每个场景进行24小时计算
        for scenario_idx, scenario in enumerate(self.reduced_scenarios):
            scenario_metrics = []

            for hour in range(24):
                # 调整所有DG的出力（根据场景曲线）
                for dg_idx in range(len(dg_locations)):
                    power_ratio = scenario[hour]  # 使用联合场景比例
                    self.network.sgen.at[dg_idx, 'p_mw'] = dg_capacities[dg_idx] * power_ratio
                    self.network.sgen.at[dg_idx, 'q_mvar'] = dg_capacities[dg_idx] * power_ratio * 0.32868

                # 运行潮流
                try:
                    pp.runpp(self.network)
                    metrics = self.get_performance_metrics()
                    metrics['scenario'] = scenario_idx
                    metrics['hour'] = hour
                    scenario_metrics.append(metrics)
                except:
                    # 失败时添加惩罚值
                    scenario_metrics.append({
                        'losses': 1.0,
                        'min_voltage': 0.85,
                        'voltage_deviation': 0.2,
                        'scenario': scenario_idx,
                        'hour': hour
                    })

            all_scenario_results.append(scenario_metrics)

        # 计算加权综合指标
        weighted_metrics = self._calculate_weighted_metrics(all_scenario_results)

        return weighted_metrics

    def _calculate_weighted_metrics(self, all_results):
        """
        计算加权综合指标

        Parameters:
        all_results: 所有场景的所有小时结果列表

        Returns:
        weighted_metrics: 加权的综合性能指标
        """
        weighted_losses = 0
        weighted_min_voltage = 0
        weighted_voltage_deviation = 0
        total_weight = 0

        # 对每个场景进行平均，然后按权重加权
        for scenario_idx, scenario_results in enumerate(all_results):
            weight = self.scenario_weights[scenario_idx]

            # 该场景的平均指标
            scenario_losses = np.mean([r['losses'] for r in scenario_results])
            scenario_min_voltage = np.mean([r['min_voltage'] for r in scenario_results])
            scenario_voltage_deviation = np.mean([r['voltage_deviation'] for r in scenario_results])

            weighted_losses += scenario_losses * weight
            weighted_min_voltage += scenario_min_voltage * weight
            weighted_voltage_deviation += scenario_voltage_deviation * weight
            total_weight += weight

        # 归一化
        weighted_losses /= total_weight
        weighted_min_voltage /= total_weight
        weighted_voltage_deviation /= total_weight

        return {
            'losses': weighted_losses,
            'min_voltage': weighted_min_voltage,
            'voltage_deviation': weighted_voltage_deviation,
            'total_dg_capacity': 0,  # 将在外层计算
            'weighted': True
        }

    def get_performance_metrics(self):
        """获取性能指标"""
        try:
            if not hasattr(self.network, 'converged') or not self.network.converged:
                n_buses = len(self.dn.buses)
                return {
                    'losses': 0.3,
                    'min_voltage': 0.92,
                    'avg_voltage': 0.96,
                    'max_voltage': 1.0,
                    'voltage_deviation': 0.08,
                    'total_dg_capacity': 0,
                    'voltage_profile': np.ones(n_buses) * 0.96
                }

            voltage_profile = self.network.res_bus.vm_pu.values
            min_voltage = voltage_profile.min()
            max_voltage = voltage_profile.max()
            avg_voltage = voltage_profile.mean()

            losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
            total_dg_capacity = self.network.sgen.p_mw.sum() if len(self.network.sgen) > 0 else 0

            return {
                'losses': losses,
                'min_voltage': min_voltage,
                'avg_voltage': avg_voltage,
                'max_voltage': max_voltage,
                'voltage_deviation': max_voltage - min_voltage,
                'total_dg_capacity': total_dg_capacity,
                'voltage_profile': voltage_profile.copy()
            }

        except Exception as e:
            print(f"获取性能指标错误: {e}")
            n_buses = len(self.dn.buses)
            return {
                'losses': 0.3,
                'min_voltage': 0.92,
                'avg_voltage': 0.96,
                'max_voltage': 1.0,
                'voltage_deviation': 0.08,
                'total_dg_capacity': 0,
                'voltage_profile': np.ones(n_buses) * 0.96
            }

    def fuzzy_comprehensive_evaluation(self, metrics):
        """
        模糊综合评价函数
        """
        losses = metrics['losses']
        min_voltage = metrics['min_voltage']
        total_capacity = metrics['total_dg_capacity']

        # 1. 网损指标（越小越好）
        if losses < 0.05:
            loss_score = 1.0
        elif losses < 0.2:
            loss_score = 0.8 - (losses - 0.05) / 0.15 * 0.3
        elif losses < 0.5:
            loss_score = 0.5 - (losses - 0.2) / 0.3 * 0.4
        else:
            loss_score = 0.1

        # 2. 电压质量指标（越接近1.0越好）
        voltage_deviation = abs(1.0 - min_voltage)
        if voltage_deviation < 0.02:
            voltage_score = 1.0
        elif voltage_deviation < 0.05:
            voltage_score = 0.9 - (voltage_deviation - 0.02) / 0.03 * 0.2
        elif voltage_deviation < 0.1:
            voltage_score = 0.7 - (voltage_deviation - 0.05) / 0.05 * 0.4
        else:
            voltage_score = 0.3

        # 3. 容量指标（适中为好）
        if total_capacity < 1.0:
            capacity_score = 0.7 + total_capacity / 1.0 * 0.3
        elif total_capacity < 3.0:
            capacity_score = 1.0 - (total_capacity - 1.0) / 2.0 * 0.4
        elif total_capacity < 5.0:
            capacity_score = 0.6 - (total_capacity - 3.0) / 2.0 * 0.3
        else:
            capacity_score = 0.3

        # 权重设置
        weights = [0.45, 0.45, 0.1]
        comprehensive_score = (weights[0] * loss_score +
                               weights[1] * voltage_score +
                               weights[2] * capacity_score)

        return comprehensive_score

    def particle_swarm_optimization(self, n_dg_units=2, n_particles=30, max_iter=30):
        """
        PSO算法（适配场景评估版本）
        """
        print("开始考虑新能源波动的PSO优化...")
        start_time = time.time()

        # PSO参数
        c1 = 2.0
        c2 = 2.0
        w_max = 0.9
        w_min = 0.4

        # 搜索空间边界
        bounds = []
        for i in range(n_dg_units):
            bounds.append((1, len(self.dn.buses) - 1))  # 位置
            bounds.append((0.1, 3.0))  # 容量

        n_dim = 2 * n_dg_units

        # 初始化粒子群
        particles = np.random.uniform(
            low=[b[0] for b in bounds],
            high=[b[1] for b in bounds],
            size=(n_particles, n_dim)
        )
        velocities = np.zeros((n_particles, n_dim))

        # 个体最优
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(n_particles, np.inf)

        # 全局最优
        global_best_position = None
        global_best_score = np.inf

        # 优化历史
        iteration_history = []

        # PSO主循环
        for iteration in range(max_iter):
            print(f"迭代 {iteration + 1}/{max_iter}", end="\r")
            w = w_max - (w_max - w_min) * (iteration / max_iter)

            for i in range(n_particles):
                # 解析DG位置和容量
                dg_locations = []
                dg_capacities = []

                for j in range(0, n_dim, 2):
                    location = int(round(particles[i, j]))
                    capacity = max(particles[i, j + 1], 0.1)
                    dg_locations.append(location)
                    dg_capacities.append(capacity)

                # 评估当前粒子（考虑所有场景）
                current_score = self.objective_function(dg_locations, dg_capacities)

                # 更新个体最优
                if current_score < personal_best_scores[i]:
                    personal_best_scores[i] = current_score
                    personal_best_positions[i] = particles[i].copy()

                # 更新全局最优
                if current_score < global_best_score:
                    global_best_score = current_score
                    global_best_position = particles[i].copy()

            # 更新速度和位置
            for i in range(n_particles):
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                 c2 * r2 * (global_best_position - particles[i]))

                # 限制速度
                max_velocity = 0.2 * (np.array([b[1] for b in bounds]) - np.array([b[0] for b in bounds]))
                velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)

                # 更新位置
                particles[i] += velocities[i]

                # 边界处理
                for d in range(n_dim):
                    if particles[i, d] < bounds[d][0]:
                        particles[i, d] = bounds[d][0]
                        velocities[i, d] *= -0.5
                    elif particles[i, d] > bounds[d][1]:
                        particles[i, d] = bounds[d][1]
                        velocities[i, d] *= -0.5

            # 记录历史
            iteration_history.append({
                'iteration': iteration + 1,
                'global_best_score': -global_best_score,
                'global_best_position': global_best_position.copy()
            })

        # 记录优化历史
        optimization_time = time.time() - start_time
        self.optimization_history.append({
            'algorithm': 'PSO_Enhanced',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,
            'iteration_history': iteration_history,
            'n_scenarios': self.n_reduced,
            'scenario_weights': self.scenario_weights
        })

        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun

        return PSOResult(global_best_position, global_best_score)

    def objective_function(self, dg_locations, dg_capacities):
        """
        目标函数（增强版）- 评估DG配置在所有场景下的性能
        """
        try:
            # 评估该配置在所有场景下的性能
            weighted_metrics = self.evaluate_scenario_performance(dg_locations, dg_capacities)

            # 计算综合评分
            score = self.fuzzy_comprehensive_evaluation(weighted_metrics)

            return -score  # 最小化负分数

        except Exception as e:
            print(f"目标函数计算错误: {e}")
            return 1000  # 惩罚值

    def apply_optimal_solution(self, solution, n_dg_units=2):
        """应用最优解"""
        # 清除现有DG
        self.network.sgen = self.network.sgen.iloc[0:0]

        optimal_locations = []
        optimal_capacities = []

        for i in range(0, len(solution), 2):
            location = int(round(solution[i]))
            capacity = round(solution[i + 1], 2)

            optimal_locations.append(location)
            optimal_capacities.append(capacity)

            # 添加DG
            pp.create_sgen(self.network, bus=self.dn.buses[location],
                           p_mw=capacity, q_mvar=capacity * 0.32868,
                           name=f"Optimal_DG_{i // 2}")

        # 运行最终潮流计算
        self.run_power_flow()

        return optimal_locations, optimal_capacities

    def run_power_flow(self):
        """运行潮流计算"""
        try:
            pp.runpp(self.network)
            return True
        except Exception as e:
            print(f"潮流计算错误: {e}")
            return False

    def plot_pso_convergence(self):
        """绘制PSO收敛曲线"""
        if not self.optimization_history or 'iteration_history' not in self.optimization_history[-1]:
            print("没有收敛历史数据可绘制")
            return

        history = self.optimization_history[-1]['iteration_history']
        iterations = [h['iteration'] for h in history]
        scores = [h['global_best_score'] for h in history]

        plt.figure(figsize=(10, 6))
        plt.plot(iterations, scores, 'b-', linewidth=2, label='Best Score')
        plt.xlabel('Iterations')
        plt.ylabel('Comprehensive Evaluation Score')
        plt.title('PSO Convergence Curve (Considering Renewable Uncertainty)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig('pso_convergence_enhanced.png', dpi=300)
        plt.show()

    def print_optimization_report(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities, computation_time):
        """打印优化报告（增强版）"""
        print("\n" + "=" * 80)
        print("分布式电源选址定容优化报告 (考虑新能源出力波动)")
        print("=" * 80)

        print(f"\n配电网基本信息:")
        print(f"  总线数量: {len(self.dn.buses)}")
        print(f"  负载数量: {len(self.dn.loads)}")
        print(f"  负荷增长率: {self.load_growth_rate * 100}%")

        print(f"\n场景信息:")
        print(f"  原始场景数: {self.n_scenarios}")
        print(f"  缩减后场景数: {self.n_reduced}")
        print(f"  场景权重总和: {np.sum(self.scenario_weights):.3f}")

        print(f"\n优化计算时间: {computation_time:.2f} 秒")

        print(f"\n最优DG配置方案:")
        for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
            print(f"  DG{i + 1}: 总线 {loc}, 容量 {cap:.2f} MW")

        print(f"\n总DG容量: {sum(optimal_capacities):.2f} MW")

        print(f"\n加权性能比较:")
        print("-" * 60)
        print(f"{'指标':<20} {'负荷增长后(无DG)':<20} {'优化后(有DG)':<20} {'改善效果':<15}")
        print("-" * 60)

        losses_improvement = (base_metrics['losses'] - optimal_metrics['losses']) / base_metrics['losses'] * 100
        voltage_improvement = (optimal_metrics['min_voltage'] - base_metrics['min_voltage']) * 1000
        deviation_improvement = (base_metrics['voltage_deviation'] - optimal_metrics['voltage_deviation']) * 1000

        print(
            f"{'网损 (MW)':<20} {base_metrics['losses']:<20.4f} {optimal_metrics['losses']:<20.4f} {losses_improvement:>+6.1f}%")
        print(
            f"{'最低电压 (p.u.)':<20} {base_metrics['min_voltage']:<20.4f} {optimal_metrics['min_voltage']:<20.4f} {voltage_improvement:>+6.1f} mV")
        print(
            f"{'电压偏差 (p.u.)':<20} {base_metrics['voltage_deviation']:<20.4f} {optimal_metrics['voltage_deviation']:<20.4f} {deviation_improvement:>+6.1f} mV")

        base_score = self.fuzzy_comprehensive_evaluation(base_metrics)
        optimal_score = self.fuzzy_comprehensive_evaluation(optimal_metrics)
        print(f"{'综合评分':<20} {base_score:<20.4f} {optimal_score:<20.4f} {optimal_score - base_score:>+6.3f}")

        print("\n场景分析:")
        print(f"  场景权重分布: 均值={np.mean(self.scenario_weights):.3f}, 标准差={np.std(self.scenario_weights):.3f}")
        print(f"  最差场景权重: {np.min(self.scenario_weights):.3f}")
        print(f"  最优场景权重: {np.max(self.scenario_weights):.3f}")

        print("\n优化效果总结:")
        if losses_improvement > 0:
            print(f"  ✓ 网损减少: {losses_improvement:.1f}%")
        if voltage_improvement > 0:
            print(f"  ✓ 电压质量改善: {voltage_improvement:.1f} mV")
        if deviation_improvement > 0:
            print(f"  ✓ 电压稳定性提高: {deviation_improvement:.1f} mV")
        if optimal_score > base_score:
            print(f"  ✓ 综合评分提升: {optimal_score - base_score:.3f}")

    def plot_optimization_results(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities):
        """绘制优化结果"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 电压分布比较
        buses = range(len(self.dn.buses))
        ax1.plot(buses, base_metrics['voltage_profile'], 'b-o',
                 label='After load increase 10%(without DG)', linewidth=2, markersize=6)
        ax1.plot(buses, optimal_metrics['voltage_profile'], 'r-s',
                 label='After optimization (with DG)', linewidth=2, markersize=6)
        ax1.axhline(y=0.95, color='gray', linestyle='--', alpha=0.7, label='lowlim_voltage')
        ax1.axhline(y=1.05, color='gray', linestyle='--', alpha=0.7, label='highlim_voltage')
        ax1.set_xlabel('Bus Number')
        ax1.set_ylabel('Voltage (p.u.)')
        ax1.set_title('Voltage Distribution Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 性能指标比较
        metrics_labels = ['Losses(MW)', 'Min Voltage(p.u.)', 'Voltage Deviation(p.u.)']
        base_values = [base_metrics['losses'], base_metrics['min_voltage'],
                       base_metrics['voltage_deviation']]
        optimal_values = [optimal_metrics['losses'], optimal_metrics['min_voltage'],
                          optimal_metrics['voltage_deviation']]

        x_pos = np.arange(len(metrics_labels))
        width = 0.35

        ax2.bar(x_pos - width / 2, base_values, width, label='After load increase 10%(without DG)', alpha=0.8)
        ax2.bar(x_pos + width / 2, optimal_values, width, label='After optimization (with DG)', alpha=0.8)
        ax2.set_xlabel('Performance Index')
        ax2.set_ylabel('Value')
        ax2.set_title('Performance Indicators Comparison')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(metrics_labels)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. DG配置信息
        dg_info = []
        for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
            dg_info.append(f'DG{i + 1}: Bus {loc}, {cap}MW')

        ax3.axis('off')
        ax3.set_title('Optimal DG Configuration')
        ax3.text(0.1, 0.8, '\n'.join(dg_info), transform=ax3.transAxes,
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 4. 改善效果
        improvements = [
            (base_metrics['losses'] - optimal_metrics['losses']) / base_metrics['losses'] * 100,
            (optimal_metrics['min_voltage'] - base_metrics['min_voltage']) * 1000,
            (base_metrics['voltage_deviation'] - optimal_metrics['voltage_deviation']) * 1000
        ]
        improvement_labels = ['Loss Reduction(%)', 'Voltage Improvement(mV)',
                              'Deviation Reduction(mV)']

        colors = ['green' if x >= 0 else 'red' for x in improvements]
        bars = ax4.bar(improvement_labels, improvements, color=colors, alpha=0.8)
        ax4.set_title('Improvement Effect')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('dg_optimization_results_enhanced.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """增强版主函数"""
    print("分布式电源选址定容规划仿真 (考虑新能源出力波动)")
    print("=" * 60)

    # 1. 创建配电网
    from build_model import RadialDistributionNetwork

    print("1. 创建树干式配电网...")
    distribution_network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 2. 创建增强版优化器
    print("\n2. 初始化增强版优化器...")
    optimizer = EnhancedDGPlanningOptimizer(
        distribution_network,
        load_growth_rate=0.1,
        n_scenarios=200,
        n_reduced=10
    )

    # 3. 生成并缩减场景
    print("\n3. 生成新能源出力场景...")
    optimizer.generate_and_reduce_scenarios(
        wind_capacity=2.0,
        pv_capacity=1.5,
        latitude=32.0
    )

    # 4. 应用负荷增长并获取基础指标
    print("\n4. 应用负荷增长...")
    optimizer.apply_load_growth()
    optimizer.run_power_flow()
    base_metrics = optimizer.get_performance_metrics()

    print(f"\n负荷增长后基础情况:")
    print(f"  网损: {base_metrics['losses']:.4f} MW")
    print(f"  最低电压: {base_metrics['min_voltage']:.4f} p.u.")
    print(f"  电压偏差: {base_metrics['voltage_deviation']:.4f} p.u.")
    print(f"  综合评分: {optimizer.fuzzy_comprehensive_evaluation(base_metrics):.4f}")

    # 5. 运行优化
    print("\n5. 开始考虑场景波动的PSO优化...")
    result = optimizer.particle_swarm_optimization(
        n_dg_units=3,
        n_particles=20,
        max_iter=30
    )

    # 6. 应用最优解并获取结果
    optimal_locations, optimal_capacities = optimizer.apply_optimal_solution(result.x, n_dg_units=3)
    optimal_metrics = optimizer.get_performance_metrics()

    # 7. 显示结果
    computation_time = optimizer.optimization_history[-1]['computation_time']
    optimizer.print_optimization_report(base_metrics, optimal_metrics,
                                        optimal_locations, optimal_capacities, computation_time)

    # 8. 绘制图表
    optimizer.plot_pso_convergence()
    optimizer.plot_optimization_results(base_metrics, optimal_metrics,
                                        optimal_locations, optimal_capacities)

    # 9. 显示网络拓扑
    distribution_network.plot_topology(show_plot=True)

    # 10. 保存场景数据
    print("\n6. 保存场景数据...")
    if optimizer.scenario_generator:
        optimizer.scenario_generator.save_scenarios(
            filename_prefix='enhanced_scenarios',
            save_absolute=True,
            capacities={
                'wind': optimizer.wind_capacity,
                'pv': optimizer.pv_capacity,
                'combined': optimizer.wind_capacity + optimizer.pv_capacity
            }
        )

    print("\n仿真完成！结果已保存到文件。")


if __name__ == "__main__":
    main()