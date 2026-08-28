"""
main_part_2.3_enhanced_comp.py
增强版：增加标准场景对比和鲁棒性分析
"""

import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pandapower as pp
from new_energy_scenario_generator import RenewableScenarioGenerator
from sklearn.cluster import KMeans
from joblib import Parallel, delayed
import multiprocessing as mp

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class CachedNetwork:
    """缓存基础潮流结果的网络包装器"""

    def __init__(self, network, dn):
        self.network = network
        self.dn = dn
        self.base_case_cache = {}
        self.ybus_matrix = None

        # 提取关键数据为numpy数组
        self.load_buses = np.array([network.load.at[idx, 'bus'] for idx in dn.loads])
        self.load_base_p = np.array([network.load.at[idx, 'p_mw'] for idx in dn.loads])
        self.load_base_q = np.array([network.load.at[idx, 'q_mvar'] for idx in dn.loads])

        self._precompute_ybus()

    def _precompute_ybus(self):
        """预计算导纳矩阵"""
        try:
            pp.runpp(self.network, calculate_voltage_angles=True)
            if hasattr(self.network, '_ppc'):
                self.ybus_matrix = self.network._ppc['internal']['Ybus']
            else:
                self.ybus_matrix = None
        except:
            self.ybus_matrix = None

    def get_base_case(self, dg_locations, dg_capacities):
        """缓存基础潮流结果"""
        cache_key = tuple(sorted(zip(dg_locations, dg_capacities)))

        if cache_key not in self.base_case_cache:
            self.network.sgen = self.network.sgen.iloc[0:0]
            for loc, cap in zip(dg_locations, dg_capacities):
                pp.create_sgen(self.network, bus=self.dn.buses[loc],
                               p_mw=cap, q_mvar=cap * 0.32868)

            try:
                pp.runpp(self.network)
                self.base_case_cache[cache_key] = {
                    'voltage': self.network.res_bus.vm_pu.values.copy(),
                    'angles': self.network.res_bus.va_degree.values.copy(),
                    'losses': self.network.res_line.pl_mw.sum(),
                    'converged': self.network.converged
                }
            except:
                self.base_case_cache[cache_key] = None

        return self.base_case_cache[cache_key]

    def fast_hourly_flow(self, base_result, dg_locations, dg_capacities, power_ratios):
        """快速小时级潮流估算"""
        if base_result is None or base_result['converged'] == False:
            return {
                'losses': 1.0, 'min_voltage': 0.85,
                'voltage_deviation': 0.2, 'converged': False
            }

        # 简化的线性估算
        voltage_adjustment = 0
        loss_adjustment = 0

        for i, (loc, cap, ratio) in enumerate(zip(dg_locations, dg_capacities, power_ratios)):
            delta_p = cap * (ratio - 1.0)
            voltage_adjustment += delta_p * 0.001
            loss_adjustment += delta_p * 0.005

        estimated_voltage = np.clip(base_result['voltage'] + voltage_adjustment, 0.85, 1.05)
        estimated_losses = max(0.01, base_result['losses'] + loss_adjustment)

        return {
            'losses': float(estimated_losses),
            'min_voltage': float(estimated_voltage.min()),
            'voltage_deviation': float(estimated_voltage.max() - estimated_voltage.min()),
            'voltage_profile': estimated_voltage,
            'converged': True
        }


class ParallelEvaluator:
    """并行场景评估器"""

    def __init__(self, cached_network, n_jobs=None):
        self.cached_network = cached_network
        self.n_jobs = n_jobs or min(mp.cpu_count() - 1, 8)

    def evaluate_scenario_hour(self, args):
        """评估单一场景的单个小时"""
        scenario_idx, hour, power_ratios, dg_locations, dg_capacities, base_result = args

        result = self.cached_network.fast_hourly_flow(
            base_result, dg_locations, dg_capacities, power_ratios
        )

        result['scenario'] = scenario_idx
        result['hour'] = hour

        return result

    def evaluate_all_scenarios(self, scenarios, weights, dg_locations, dg_capacities, use_parallel=True):
        """评估所有场景"""
        base_result = self.cached_network.get_base_case(dg_locations, dg_capacities)

        tasks = []
        for scenario_idx, scenario in enumerate(scenarios):
            for hour in range(24):
                power_ratios = [scenario[hour]] * len(dg_locations)
                tasks.append((scenario_idx, hour, power_ratios, dg_locations, dg_capacities, base_result))

        if use_parallel and len(tasks) > 1:
            results = Parallel(n_jobs=self.n_jobs, backend='loky')(
                delayed(self.evaluate_scenario_hour)(task) for task in tasks
            )
        else:
            results = [self.evaluate_scenario_hour(task) for task in tasks]

        # 按场景聚合
        scenario_results = [[] for _ in range(len(scenarios))]
        for result in results:
            scenario_results[result['scenario']].append(result)

        return self._aggregate_weighted_metrics(scenario_results, weights)

    def _aggregate_weighted_metrics(self, scenario_results, weights):
        """聚合加权指标"""
        weighted_losses = 0
        weighted_min_voltage = 0
        weighted_voltage_deviation = 0
        total_weight = 0

        for scenario_idx, results in enumerate(scenario_results):
            weight = weights[scenario_idx]

            scenario_losses = np.mean([r['losses'] for r in results])
            scenario_min_voltage = np.mean([r['min_voltage'] for r in results])
            scenario_voltage_deviation = np.mean([r['voltage_deviation'] for r in results])

            weighted_losses += scenario_losses * weight
            weighted_min_voltage += scenario_min_voltage * weight
            weighted_voltage_deviation += scenario_voltage_deviation * weight
            total_weight += weight

        return {
            'losses': weighted_losses / total_weight,
            'min_voltage': weighted_min_voltage / total_weight,
            'voltage_deviation': weighted_voltage_deviation / total_weight,
            'total_dg_capacity': 0,
            'weighted': True
        }


class RobustnessAnalyzer:
    """鲁棒性分析器"""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def evaluate_robustness(self, scenarios, weights, solution_set):
        """
        评估多个方案的鲁棒性

        Parameters:
        scenarios: 场景数据
        weights: 场景权重
        solution_set: 方案字典，格式：{'name': (locations, capacities)}

        Returns:
        robustness_report: 鲁棒性分析报告
        """
        print("\n进行鲁棒性分析...")
        results = {}

        for name, (locations, capacities) in solution_set.items():
            print(f"  评估方案: {name}...")

            # 评估该方案在所有场景下的性能
            scenario_performance = []
            for scenario_idx, scenario in enumerate(scenarios):
                hourly_results = []
                for hour in range(24):
                    power_ratios = [scenario[hour]] * len(locations)
                    result = self.optimizer.parallel_evaluator.evaluate_scenario_hour(
                        (scenario_idx, hour, power_ratios, locations, capacities,
                         self.optimizer.cached_network.get_base_case(locations, capacities))
                    )
                    hourly_results.append(result)

                # 该场景的平均性能
                scenario_losses = np.mean([r['losses'] for r in hourly_results])
                scenario_min_voltage = np.mean([r['min_voltage'] for r in hourly_results])
                scenario_voltage_deviation = np.mean([r['voltage_deviation'] for r in hourly_results])

                scenario_performance.append({
                    'scenario': scenario_idx,
                    'losses': scenario_losses,
                    'min_voltage': scenario_min_voltage,
                    'voltage_deviation': scenario_voltage_deviation,
                    'weight': weights[scenario_idx]
                })

            # 计算鲁棒性指标
            losses_array = np.array([p['losses'] for p in scenario_performance])
            min_volt_array = np.array([p['min_voltage'] for p in scenario_performance])

            results[name] = {
                'mean_losses': np.average(losses_array, weights=weights),
                'std_losses': np.sqrt(
                    np.average((losses_array - np.average(losses_array, weights=weights)) ** 2, weights=weights)),
                'mean_min_voltage': np.average(min_volt_array, weights=weights),
                'std_min_voltage': np.sqrt(
                    np.average((min_volt_array - np.average(min_volt_array, weights=weights)) ** 2, weights=weights)),
                'worst_case_losses': np.max(losses_array),
                'worst_case_voltage': np.min(min_volt_array),
                'scenario_performance': scenario_performance,
                'locations': locations,
                'capacities': capacities
            }

        return results

    def print_comparison_report(self, robustness_results):
        """打印对比分析报告"""
        print("\n" + "=" * 80)
        print("标准方案对比与鲁棒性分析报告")
        print("=" * 80)

        schemes = list(robustness_results.keys())

        print(f"\n{'方案':<20} {'DG位置':<25} {'容量(MW)':<15}")
        print("-" * 60)

        for scheme in schemes:
            locs = robustness_results[scheme]['locations']
            caps = robustness_results[scheme]['capacities']
            loc_cap_str = ', '.join([f'Bus{l}:{c:.2f}MW' for l, c in zip(locs, caps)])
            print(f"{scheme:<20} {loc_cap_str:<25} {sum(caps):<15.2f}")

        print(f"\n性能对比:")
        print("-" * 80)
        print(f"{'方案':<20} {'平均网损(MW)':<15} {'网损标准差':<12} {'最低电压(p.u.)':<15} {'电压标准差':<12}")
        print("-" * 80)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['mean_losses']:<15.4f} {result['std_losses']:<12.4f} "
                  f"{result['mean_min_voltage']:<15.4f} {result['std_min_voltage']:<12.4f}")

        print(f"\n最坏情况分析:")
        print("-" * 60)
        print(f"{'方案':<20} {'最坏网损(MW)':<15} {'最坏电压(p.u.)':<15}")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['worst_case_losses']:<15.4f} {result['worst_case_voltage']:<15.4f}")

        print(f"\n鲁棒性评估:")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            loss_cv = result['std_losses'] / result['mean_losses'] if result['mean_losses'] > 0 else 0
            volt_cv = result['std_min_voltage'] / result['mean_min_voltage'] if result['mean_min_voltage'] > 0 else 0

            print(f"{scheme:<20} 网损变异系数: {loss_cv:.4f}, 电压变异系数: {volt_cv:.4f}")

            if loss_cv < 0.1 and volt_cv < 0.01:
                stability = "高鲁棒性"
            elif loss_cv < 0.2 and volt_cv < 0.02:
                stability = "中等鲁棒性"
            else:
                stability = "低鲁棒性"

            print(f"{'':<20} 稳定性评级: {stability}")

    def plot_robustness_comparison(self, robustness_results):
        """绘制鲁棒性对比图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        schemes = list(robustness_results.keys())
        n_schemes = len(schemes)

        # 1. 平均性能对比
        mean_losses = [robustness_results[s]['mean_losses'] for s in schemes]
        std_losses = [robustness_results[s]['std_losses'] for s in schemes]

        ax1.bar(range(n_schemes), mean_losses, yerr=std_losses, capsize=5,
                color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
        ax1.set_xticks(range(n_schemes))
        ax1.set_xticklabels(schemes, rotation=45)
        ax1.set_ylabel('Average Losses (MW)')
        ax1.set_title('Average Losses with Uncertainty')
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, (mean, std) in enumerate(zip(mean_losses, std_losses)):
            ax1.text(i, mean + std + 0.01, f'{mean:.3f}\n±{std:.3f}',
                     ha='center', va='bottom', fontsize=9)

        # 2. 电压质量鲁棒性
        mean_voltages = [robustness_results[s]['mean_min_voltage'] for s in schemes]
        std_voltages = [robustness_results[s]['std_min_voltage'] for s in schemes]

        ax2.bar(range(n_schemes), mean_voltages, yerr=std_voltages, capsize=5,
                color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
        ax2.set_xticks(range(n_schemes))
        ax2.set_xticklabels(schemes, rotation=45)
        ax2.set_ylabel('Average Min Voltage (p.u.)')
        ax2.set_title('Voltage Quality Robustness')
        ax2.grid(True, alpha=0.3)

        # 添加电压下限线
        ax2.axhline(y=0.95, color='red', linestyle='--', alpha=0.7, label='Voltage Limit (0.95)')
        ax2.legend()

        # 3. 最坏情况分析
        worst_losses = [robustness_results[s]['worst_case_losses'] for s in schemes]
        worst_voltages = [robustness_results[s]['worst_case_voltage'] for s in schemes]

        x = np.arange(n_schemes)
        width = 0.35

        ax3_twin = ax3.twinx()
        bars1 = ax3.bar(x - width / 2, worst_losses, width, label='Worst Case Losses',
                        color='orange', alpha=0.7)
        bars2 = ax3_twin.bar(x + width / 2, worst_voltages, width, label='Worst Case Voltage',
                             color='purple', alpha=0.7)

        ax3.set_xticks(x)
        ax3.set_xticklabels(schemes, rotation=45)
        ax3.set_ylabel('Worst Case Losses (MW)', color='orange')
        ax3_twin.set_ylabel('Worst Case Voltage (p.u.)', color='purple')
        ax3.set_title('Worst-Case Scenario Analysis')
        ax3.grid(True, alpha=0.3)

        # 合并图例
        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3_twin.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc='best')

        # 4. 综合评分对比
        # 计算每个方案的综合评分
        scheme_scores = {}
        for name, result in robustness_results.items():
            metrics = {
                'losses': result['mean_losses'],
                'min_voltage': result['mean_min_voltage'],
                'voltage_deviation': result['mean_min_voltage'] - result['worst_case_voltage'],
                'total_dg_capacity': sum(result['capacities'])
            }
            scheme_scores[name] = self.optimizer.fuzzy_comprehensive_evaluation(metrics)

        scores = [scheme_scores[s] for s in schemes]

        colors = ['red' if s != max(scores) else 'green' for s in scores]
        bars = ax4.bar(range(n_schemes), scores, color=colors, alpha=0.8)
        ax4.set_xticks(range(n_schemes))
        ax4.set_xticklabels(schemes, rotation=45)
        ax4.set_ylabel('Comprehensive Score')
        ax4.set_title('Overall Performance Comparison')
        ax4.grid(True, alpha=0.3)

        # 添加分数标签
        for i, score in enumerate(scores):
            ax4.text(i, score + 0.01, f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('robustness_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()




class OptimizedDGPlanningOptimizer:
    """高性能DG规划优化器"""

    def __init__(self, distribution_network, load_growth_rate=0.1,
                 n_scenarios=50, n_reduced=10, approximate_mode=True):
        self.dn = distribution_network
        self.network = distribution_network.net
        self.load_growth_rate = load_growth_rate
        self.n_scenarios = n_scenarios
        self.n_reduced = n_reduced
        self.approximate_mode = approximate_mode

        # 高性能组件
        self.cached_network = CachedNetwork(network=distribution_network.net, dn=distribution_network)
        self.parallel_evaluator = ParallelEvaluator(self.cached_network)
        self.robustness_analyzer = RobustnessAnalyzer(self)

        # 场景数据
        self.scenario_generator = None
        self.reduced_scenarios = None
        self.scenario_weights = None
        self.wind_capacity = 0
        self.pv_capacity = 0

        # 优化历史
        self.optimization_history = []
        self.best_score_trace = []

        # 负载基础数据
        self.base_load_p = np.array([self.network.load.at[idx, 'p_mw'] for idx in self.dn.loads])
        self.base_load_q = np.array([self.network.load.at[idx, 'q_mvar'] for idx in self.dn.loads])

    def generate_and_reduce_scenarios(self, wind_capacity=2.0, pv_capacity=1.5,
                                      latitude=32.0, longitude=118.0):
        """生成并缩减场景"""
        print(f"生成新能源出力场景集 ({self.n_scenarios}个场景)...")
        self.wind_capacity = wind_capacity
        self.pv_capacity = pv_capacity

        self.scenario_generator = RenewableScenarioGenerator(
            n_scenarios=self.n_scenarios, time_steps=24
        )

        combined_scenarios = self.scenario_generator.generate_annual_scenarios(
            wind_capacity=wind_capacity, pv_capacity=pv_capacity,
            latitude=latitude, longitude=longitude
        )

        print(f"使用K-means缩减场景至 {self.n_reduced} 个...")
        kmeans = KMeans(n_clusters=self.n_reduced, random_state=42, n_init=5)
        kmeans.fit(combined_scenarios)

        self.reduced_scenarios = kmeans.cluster_centers_

        distances = np.linalg.norm(combined_scenarios[:, np.newaxis] - self.reduced_scenarios, axis=2)
        nearest_clusters = np.argmin(distances, axis=1)
        unique, counts = np.unique(nearest_clusters, return_counts=True)

        self.scenario_weights = np.zeros(self.n_reduced)
        for idx, count in zip(unique, counts):
            self.scenario_weights[idx] = count / len(combined_scenarios)

        print(f"场景处理完成，权重: {[f'{w:.3f}' for w in self.scenario_weights]}")
        return self.reduced_scenarios, self.scenario_weights

    def apply_load_growth(self):
        """应用负荷增长"""
        growth_factor = 1 + self.load_growth_rate
        for idx, load_idx in enumerate(self.dn.loads):
            new_p = self.base_load_p[idx] * growth_factor
            new_q = self.base_load_q[idx] * growth_factor
            self.network.load.at[load_idx, 'p_mw'] = new_p
            self.network.load.at[load_idx, 'q_mvar'] = new_q

    def particle_swarm_optimization(self, n_dg_units=2, n_particles=20,
                                    max_iter=20, patience=5):
        """自适应PSO优化"""
        print(f"\n开始PSO优化 (并行: {self.parallel_evaluator.n_jobs}核心)...")
        start_time = time.time()

        # PSO参数
        c1, c2 = 2.0, 2.0
        w_max, w_min = 0.9, 0.4
        bounds = [(1, len(self.dn.buses) - 1), (0.1, 3.0)] * n_dg_units
        n_dim = 2 * n_dg_units

        # 初始化
        particles = np.random.uniform(
            low=[b[0] for b in bounds], high=[b[1] for b in bounds], size=(n_particles, n_dim)
        )
        velocities = np.zeros((n_particles, n_dim))
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(n_particles, np.inf)

        global_best_position = None
        global_best_score = np.inf
        no_improve_count = 0
        self.best_score_trace = []

        # 主循环
        for iteration in range(max_iter):
            print(f"迭代 {iteration + 1}/{max_iter} (最佳: {global_best_score:.4f})", end="\r")
            w = w_max - (w_max - w_min) * (iteration / max_iter)

            # 并行评估
            evaluation_args = []
            for i in range(n_particles):
                dg_locs = [int(round(particles[i, j])) for j in range(0, n_dim, 2)]
                dg_caps = [max(particles[i, j + 1], 0.1) for j in range(0, n_dim, 2)]
                evaluation_args.append((dg_locs, dg_caps))

            scores = Parallel(n_jobs=self.parallel_evaluator.n_jobs, backend='loky')(
                delayed(self.objective_function)(*args) for args in evaluation_args
            )

            # 更新最优
            for i, score in enumerate(scores):
                if score < personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = particles[i].copy()

                if score < global_best_score:
                    global_best_score = score
                    global_best_position = particles[i].copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1

            # 更新粒子
            for i in range(n_particles):
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                 c2 * r2 * (global_best_position - particles[i]))

                max_v = 0.2 * (np.array([b[1] for b in bounds]) - np.array([b[0] for b in bounds]))
                velocities[i] = np.clip(velocities[i], -max_v, max_v)
                particles[i] += velocities[i]

            self.best_score_trace.append(-global_best_score)

            if no_improve_count >= patience * n_particles:
                print(f"\n提前终止：连续{patience}代无改善")
                break

        optimization_time = time.time() - start_time
        self.optimization_history.append({
            'algorithm': 'PSO_Optimized',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,
            'actual_iterations': iteration + 1
        })

        print(f"\n优化完成！耗时: {optimization_time:.2f}秒")

        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun

        return PSOResult(global_best_position, global_best_score)

    def objective_function(self, dg_locations, dg_capacities):
        """目标函数"""
        try:
            cache_key = tuple(sorted(zip(dg_locations, dg_capacities)))
            if cache_key not in self.cached_network.base_case_cache:
                self.cached_network.base_case_cache.clear()

            weighted_metrics = self.parallel_evaluator.evaluate_all_scenarios(
                self.reduced_scenarios, self.scenario_weights,
                dg_locations, dg_capacities, use_parallel=True
            )

            weighted_metrics['total_dg_capacity'] = sum(dg_capacities)
            score = self.fuzzy_comprehensive_evaluation(weighted_metrics)
            return -score

        except Exception as e:
            print(f"目标函数错误: {e}")
            return 1000

    def evaluate_standard_scenarios(self):
        """评估标准对比方案（增强错误捕获）"""
        print("\n" + "=" * 60)
        print("评估标准对比方案")
        print("=" * 60)

        # 定义标准方案
        standard_solutions = {
            'Front-End DG': ([1, 2, 4], [0.5, 0.5, 0.5]),  # 前端集中DG
            'Back-End DG': ([6, 8, 9], [0.5, 0.5, 0.5]),  # 后端集中DG
            'Static-Opti-Result': ([6, 8, 9], [0.49, 0.24, 0.64]),
            'Optimal Solution': None  # 将由优化结果填充
        }

        # 获取优化结果
        if self.optimization_history:
            opt_solution = self.optimization_history[-1]['optimal_solution']
            opt_locs = [int(round(opt_solution[i])) for i in range(0, len(opt_solution), 2)]
            opt_caps = [opt_solution[i + 1] for i in range(0, len(opt_solution), 2)]
            standard_solutions['Optimal Solution'] = (opt_locs, opt_caps)
            print(f"  优化解配置: 位置{opt_locs}, 容量{[round(c, 2) for c in opt_caps]}")
        else:
            print("  警告: 未找到优化历史，将仅对比两种标准方案")
            del standard_solutions['Optimal Solution']

        try:
            # 鲁棒性分析（带错误捕获）
            robustness_results = self.robustness_analyzer.evaluate_robustness(
                self.reduced_scenarios, self.scenario_weights, standard_solutions
            )
            print("  ✓ 鲁棒性分析完成")
            return robustness_results

        except Exception as e:
            print(f"  ✗ 鲁棒性分析失败: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def plot_robustness_comparison(self, robustness_results):
        """绘制鲁棒性对比图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        schemes = list(robustness_results.keys())
        n_schemes = len(schemes)

        # 1. 平均性能对比
        mean_losses = [robustness_results[s]['mean_losses'] for s in schemes]
        std_losses = [robustness_results[s]['std_losses'] for s in schemes]

        ax1.bar(range(n_schemes), mean_losses, yerr=std_losses, capsize=5,
                color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
        ax1.set_xticks(range(n_schemes))
        ax1.set_xticklabels(schemes, rotation=45)
        ax1.set_ylabel('Average Losses (MW)')
        ax1.set_title('Average Losses with Uncertainty')
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, (mean, std) in enumerate(zip(mean_losses, std_losses)):
            ax1.text(i, mean + std + 0.01, f'{mean:.3f}\n±{std:.3f}',
                     ha='center', va='bottom', fontsize=9)

        # 2. 电压质量鲁棒性
        mean_voltages = [robustness_results[s]['mean_min_voltage'] for s in schemes]
        std_voltages = [robustness_results[s]['std_min_voltage'] for s in schemes]

        ax2.bar(range(n_schemes), mean_voltages, yerr=std_voltages, capsize=5,
                color=['skyblue', 'lightcoral', 'lightgreen'], alpha=0.8)
        ax2.set_xticks(range(n_schemes))
        ax2.set_xticklabels(schemes, rotation=45)
        ax2.set_ylabel('Average Min Voltage (p.u.)')
        ax2.set_title('Voltage Quality Robustness')
        ax2.grid(True, alpha=0.3)

        # 添加电压下限线
        ax2.axhline(y=0.95, color='red', linestyle='--', alpha=0.7, label='Voltage Limit (0.95)')
        ax2.legend()

        # 3. 最坏情况分析
        worst_losses = [robustness_results[s]['worst_case_losses'] for s in schemes]
        worst_voltages = [robustness_results[s]['worst_case_voltage'] for s in schemes]

        x = np.arange(n_schemes)
        width = 0.35

        ax3_twin = ax3.twinx()
        bars1 = ax3.bar(x - width / 2, worst_losses, width, label='Worst Case Losses',
                        color='orange', alpha=0.7)
        bars2 = ax3_twin.bar(x + width / 2, worst_voltages, width, label='Worst Case Voltage',
                             color='purple', alpha=0.7)

        ax3.set_xticks(x)
        ax3.set_xticklabels(schemes, rotation=45)
        ax3.set_ylabel('Worst Case Losses (MW)', color='orange')
        ax3_twin.set_ylabel('Worst Case Voltage (p.u.)', color='purple')
        ax3.set_title('Worst-Case Scenario Analysis')
        ax3.grid(True, alpha=0.3)

        # 合并图例
        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3_twin.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc='best')

        # 4. 综合评分对比
        # 计算每个方案的综合评分
        scheme_scores = {}
        for name, result in robustness_results.items():
            metrics = {
                'losses': result['mean_losses'],
                'min_voltage': result['mean_min_voltage'],
                'voltage_deviation': result['mean_min_voltage'] - result['worst_case_voltage'],
                'total_dg_capacity': sum(result['capacities'])
            }
            scheme_scores[name] = self.optimizer.fuzzy_comprehensive_evaluation(metrics)

        scores = [scheme_scores[s] for s in schemes]

        colors = ['red' if s != max(scores) else 'green' for s in scores]
        bars = ax4.bar(range(n_schemes), scores, color=colors, alpha=0.8)
        ax4.set_xticks(range(n_schemes))
        ax4.set_xticklabels(schemes, rotation=45)
        ax4.set_ylabel('Comprehensive Score')
        ax4.set_title('Overall Performance Comparison')
        ax4.grid(True, alpha=0.3)

        # 添加分数标签
        for i, score in enumerate(scores):
            ax4.text(i, score + 0.01, f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('robustness_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def print_comparison_report(self, robustness_results):
        """打印对比分析报告"""
        print("\n" + "=" * 80)
        print("标准方案对比与鲁棒性分析报告")
        print("=" * 80)

        schemes = list(robustness_results.keys())

        print(f"\n{'方案':<20} {'DG位置':<25} {'容量(MW)':<15}")
        print("-" * 60)

        for scheme in schemes:
            locs = robustness_results[scheme]['locations']
            caps = robustness_results[scheme]['capacities']
            loc_cap_str = ', '.join([f'Bus{l}:{c:.2f}MW' for l, c in zip(locs, caps)])
            print(f"{scheme:<20} {loc_cap_str:<25} {sum(caps):<15.2f}")

        print(f"\n性能对比:")
        print("-" * 80)
        print(f"{'方案':<20} {'平均网损(MW)':<15} {'网损标准差':<12} {'最低电压(p.u.)':<15} {'电压标准差':<12}")
        print("-" * 80)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['mean_losses']:<15.4f} {result['std_losses']:<12.4f} "
                  f"{result['mean_min_voltage']:<15.4f} {result['std_min_voltage']:<12.4f}")

        print(f"\n最坏情况分析:")
        print("-" * 60)
        print(f"{'方案':<20} {'最坏网损(MW)':<15} {'最坏电压(p.u.)':<15}")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['worst_case_losses']:<15.4f} {result['worst_case_voltage']:<15.4f}")

        print(f"\n鲁棒性评估:")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            loss_cv = result['std_losses'] / result['mean_losses'] if result['mean_losses'] > 0 else 0
            volt_cv = result['std_min_voltage'] / result['mean_min_voltage'] if result['mean_min_voltage'] > 0 else 0

            print(f"{scheme:<20} 网损变异系数: {loss_cv:.4f}, 电压变异系数: {volt_cv:.4f}")

            if loss_cv < 0.1 and volt_cv < 0.01:
                stability = "高鲁棒性"
            elif loss_cv < 0.2 and volt_cv < 0.02:
                stability = "中等鲁棒性"
            else:
                stability = "低鲁棒性"

            print(f"{'':<20} 稳定性评级: {stability}")


class OptimizedDGPlanningOptimizer:
    """高性能DG规划优化器"""

    def __init__(self, distribution_network, load_growth_rate=0.1,
                 n_scenarios=50, n_reduced=10, approximate_mode=True):
        self.dn = distribution_network
        self.network = distribution_network.net
        self.load_growth_rate = load_growth_rate
        self.n_scenarios = n_scenarios
        self.n_reduced = n_reduced
        self.approximate_mode = approximate_mode

        # 高性能组件
        self.cached_network = CachedNetwork(network=distribution_network.net, dn=distribution_network)
        self.parallel_evaluator = ParallelEvaluator(self.cached_network)
        self.robustness_analyzer = RobustnessAnalyzer(self)

        # 场景数据
        self.scenario_generator = None
        self.reduced_scenarios = None
        self.scenario_weights = None
        self.wind_capacity = 0
        self.pv_capacity = 0

        # 优化历史
        self.optimization_history = []
        self.best_score_trace = []

        # 负载基础数据
        self.base_load_p = np.array([self.network.load.at[idx, 'p_mw'] for idx in self.dn.loads])
        self.base_load_q = np.array([self.network.load.at[idx, 'q_mvar'] for idx in self.dn.loads])

    def generate_and_reduce_scenarios(self, wind_capacity=2.0, pv_capacity=1.5,
                                      latitude=32.0, longitude=118.0):
        """生成并缩减场景"""
        print(f"生成新能源出力场景集 ({self.n_scenarios}个场景)...")
        self.wind_capacity = wind_capacity
        self.pv_capacity = pv_capacity

        self.scenario_generator = RenewableScenarioGenerator(
            n_scenarios=self.n_scenarios, time_steps=24
        )

        combined_scenarios = self.scenario_generator.generate_annual_scenarios(
            wind_capacity=wind_capacity, pv_capacity=pv_capacity,
            latitude=latitude, longitude=longitude
        )

        print(f"使用K-means缩减场景至 {self.n_reduced} 个...")
        kmeans = KMeans(n_clusters=self.n_reduced, random_state=42, n_init=5)
        kmeans.fit(combined_scenarios)

        self.reduced_scenarios = kmeans.cluster_centers_

        distances = np.linalg.norm(combined_scenarios[:, np.newaxis] - self.reduced_scenarios, axis=2)
        nearest_clusters = np.argmin(distances, axis=1)
        unique, counts = np.unique(nearest_clusters, return_counts=True)

        self.scenario_weights = np.zeros(self.n_reduced)
        for idx, count in zip(unique, counts):
            self.scenario_weights[idx] = count / len(combined_scenarios)

        print(f"场景处理完成，权重: {[f'{w:.3f}' for w in self.scenario_weights]}")
        return self.reduced_scenarios, self.scenario_weights

    def apply_load_growth(self):
        """应用负荷增长"""
        growth_factor = 1 + self.load_growth_rate
        for idx, load_idx in enumerate(self.dn.loads):
            new_p = self.base_load_p[idx] * growth_factor
            new_q = self.base_load_q[idx] * growth_factor
            self.network.load.at[load_idx, 'p_mw'] = new_p
            self.network.load.at[load_idx, 'q_mvar'] = new_q

    def particle_swarm_optimization(self, n_dg_units=3, n_particles=20,
                                    max_iter=20, patience=5):
        """自适应PSO优化"""
        print(f"\n开始PSO优化 (并行: {self.parallel_evaluator.n_jobs}核心)...")
        start_time = time.time()

        c1, c2 = 2.0, 2.0
        w_max, w_min = 0.9, 0.4
        bounds = [(1, len(self.dn.buses) - 1), (0.1, 3.0)] * n_dg_units
        n_dim = 2 * n_dg_units

        particles = np.random.uniform(
            low=[b[0] for b in bounds], high=[b[1] for b in bounds], size=(n_particles, n_dim)
        )
        velocities = np.zeros((n_particles, n_dim))
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(n_particles, np.inf)

        global_best_position = None
        global_best_score = np.inf
        no_improve_count = 0
        self.best_score_trace = []

        for iteration in range(max_iter):
            print(f"迭代 {iteration + 1}/{max_iter} (最佳: {global_best_score:.4f})", end="\r")
            w = w_max - (w_max - w_min) * (iteration / max_iter)

            # 并行评估
            evaluation_args = []
            for i in range(n_particles):
                dg_locs = [int(round(particles[i, j])) for j in range(0, n_dim, 2)]
                dg_caps = [max(particles[i, j + 1], 0.1) for j in range(0, n_dim, 2)]
                evaluation_args.append((dg_locs, dg_caps))

            scores = Parallel(n_jobs=self.parallel_evaluator.n_jobs, backend='loky')(
                delayed(self.objective_function)(*args) for args in evaluation_args
            )

            # 更新最优
            for i, score in enumerate(scores):
                if score < personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = particles[i].copy()

                if score < global_best_score:
                    global_best_score = score
                    global_best_position = particles[i].copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1

            # 更新粒子
            for i in range(n_particles):
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                 c2 * r2 * (global_best_position - particles[i]))

                max_v = 0.2 * (np.array([b[1] for b in bounds]) - np.array([b[0] for b in bounds]))
                velocities[i] = np.clip(velocities[i], -max_v, max_v)
                particles[i] += velocities[i]

                for d in range(n_dim):
                    if particles[i, d] < bounds[d][0]:
                        particles[i, d] = bounds[d][0]
                        velocities[i, d] *= -0.5
                    elif particles[i, d] > bounds[d][1]:
                        particles[i, d] = bounds[d][1]
                        velocities[i, d] *= -0.5

            self.best_score_trace.append(-global_best_score)

            if no_improve_count >= patience * n_particles:
                print(f"\n提前终止：连续{patience}代无改善")
                break

        optimization_time = time.time() - start_time
        self.optimization_history.append({
            'algorithm': 'PSO_Optimized',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,
            'actual_iterations': iteration + 1
        })

        print(f"\n优化完成！耗时: {optimization_time:.2f}秒")

        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun

        return PSOResult(global_best_position, global_best_score)

    def objective_function(self, dg_locations, dg_capacities):
        """目标函数"""
        try:
            cache_key = tuple(sorted(zip(dg_locations, dg_capacities)))
            if cache_key not in self.cached_network.base_case_cache:
                self.cached_network.base_case_cache.clear()

            weighted_metrics = self.parallel_evaluator.evaluate_all_scenarios(
                self.reduced_scenarios, self.scenario_weights,
                dg_locations, dg_capacities, use_parallel=True
            )

            weighted_metrics['total_dg_capacity'] = sum(dg_capacities)
            score = self.fuzzy_comprehensive_evaluation(weighted_metrics)
            return -score

        except Exception as e:
            print(f"目标函数错误: {e}")
            return 1000

    def apply_optimal_solution(self, solution, n_dg_units=3):
        """应用最优解"""
        self.network.sgen = self.network.sgen.iloc[0:0]

        optimal_locations = []
        optimal_capacities = []

        for i in range(0, len(solution), 2):
            location = int(round(solution[i]))
            capacity = round(solution[i + 1], 2)
            optimal_locations.append(location)
            optimal_capacities.append(capacity)

            pp.create_sgen(self.network, bus=self.dn.buses[location],
                           p_mw=capacity, q_mvar=capacity * 0.32868,
                           name=f"Optimal_DG_{i // 2}")

        self.run_power_flow()
        return optimal_locations, optimal_capacities

    def run_power_flow(self):
        """运行潮流"""
        try:
            pp.runpp(self.network)
            return True
        except:
            return False

    def get_performance_metrics(self):
        """获取性能指标"""
        try:
            if not self.network.converged:
                n_buses = len(self.dn.buses)
                return {
                    'losses': 0.3, 'min_voltage': 0.92, 'avg_voltage': 0.96,
                    'max_voltage': 1.0, 'voltage_deviation': 0.08,
                    'total_dg_capacity': 0, 'voltage_profile': np.ones(n_buses) * 0.96
                }

            voltage_profile = self.network.res_bus.vm_pu.values
            min_voltage = voltage_profile.min()
            max_voltage = voltage_profile.max()
            losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
            total_dg = self.network.sgen.p_mw.sum() if len(self.network.sgen) > 0 else 0

            return {
                'losses': losses, 'min_voltage': min_voltage,
                'avg_voltage': voltage_profile.mean(), 'max_voltage': max_voltage,
                'voltage_deviation': max_voltage - min_voltage,
                'total_dg_capacity': total_dg, 'voltage_profile': voltage_profile
            }

        except:
            n_buses = len(self.dn.buses)
            return {
                'losses': 0.3, 'min_voltage': 0.92, 'avg_voltage': 0.96,
                'max_voltage': 1.0, 'voltage_deviation': 0.08,
                'total_dg_capacity': 0, 'voltage_profile': np.ones(n_buses) * 0.96
            }

    def fuzzy_comprehensive_evaluation(self, metrics):
        """快速模糊评价"""
        losses = metrics['losses']
        min_voltage = metrics['min_voltage']
        total_capacity = metrics['total_dg_capacity']

        # 简化的分段线性函数
        loss_score = max(0, 1.2 - losses * 2) if losses < 0.5 else max(0, 0.6 - (losses - 0.5) * 0.8)

        voltage_dev = abs(1.0 - min_voltage)
        voltage_score = max(0, 1.1 - voltage_dev * 10) if voltage_dev < 0.1 else max(0, 0.3 - (voltage_dev - 0.1) * 5)

        capacity_score = min(1.0, 0.7 + total_capacity / 3.0) if total_capacity < 3.0 else max(0, 0.8 - (
                    total_capacity - 3.0) * 0.2)

        weights = [0.45, 0.45, 0.1]
        return weights[0] * loss_score + weights[1] * voltage_score + weights[2] * capacity_score

    def print_optimization_report(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities, computation_time):
        """打印优化报告"""
        print("\n" + "=" * 80)
        print("分布式电源选址定容优化报告")
        print("=" * 80)

        print(f"\n优化计算时间: {computation_time:.2f} 秒")
        print(f"\n最优DG配置:")
        for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
            print(f"  DG{i + 1}: 总线 {loc}, 容量 {cap:.2f} MW")

        print(f"\n性能对比:")
        print("-" * 50)
        print(f"{'指标':<15} {'无DG':<12} {'有DG':<12} {'改善':<10}")
        print("-" * 50)

        loss_imp = (base_metrics['losses'] - optimal_metrics['losses']) / base_metrics['losses'] * 100
        volt_imp = (optimal_metrics['min_voltage'] - base_metrics['min_voltage']) * 1000

        print(f"{'网损(MW)':<15} {base_metrics['losses']:<12.4f} {optimal_metrics['losses']:<12.4f} {loss_imp:>+7.1f}%")
        print(
            f"{'最低电压':<15} {base_metrics['min_voltage']:<12.4f} {optimal_metrics['min_voltage']:<12.4f} {volt_imp:>+7.1f}mV")

        base_score = self.fuzzy_comprehensive_evaluation(base_metrics)
        opt_score = self.fuzzy_comprehensive_evaluation(optimal_metrics)
        print(f"\n综合评分: {base_score:.4f} → {opt_score:.4f} (提升{opt_score - base_score:.3f})")

    def evaluate_standard_scenarios(self):
        """评估标准对比方案（增强错误捕获）"""
        print("\n" + "=" * 60)
        print("评估标准对比方案")
        print("=" * 60)

        # 定义标准方案
        standard_solutions = {
            'Front-End DG': ([1, 2, 4], [0.5, 0.5, 0.5]),  # 前端集中DG
            'Back-End DG': ([6, 8, 9], [0.5, 0.5, 0.5]),  # 后端集中DG
            'Static-Opti-Result': ([6, 8, 9], [0.49, 0.24, 0.64]),
            'Optimal Solution': None  # 将由优化结果填充
        }

        # 获取优化结果
        if self.optimization_history:
            opt_solution = self.optimization_history[-1]['optimal_solution']
            opt_locs = [int(round(opt_solution[i])) for i in range(0, len(opt_solution), 2)]
            opt_caps = [opt_solution[i + 1] for i in range(0, len(opt_solution), 2)]
            standard_solutions['Optimal Solution'] = (opt_locs, opt_caps)
            print(f"  优化解配置: 位置{opt_locs}, 容量{[round(c, 2) for c in opt_caps]}")
        else:
            print("  警告: 未找到优化历史，将仅对比两种标准方案")
            del standard_solutions['Optimal Solution']

        try:
            # 鲁棒性分析（带错误捕获）
            robustness_results = self.robustness_analyzer.evaluate_robustness(
                self.reduced_scenarios, self.scenario_weights, standard_solutions
            )
            print("  ✓ 鲁棒性分析完成")
            return robustness_results

        except Exception as e:
            print(f"  ✗ 鲁棒性分析失败: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def print_comparison_report(self, robustness_results):
        """打印对比分析报告"""
        print("\n" + "=" * 80)
        print("标准方案对比与鲁棒性分析报告")
        print("=" * 80)

        schemes = list(robustness_results.keys())

        print(f"\n{'方案':<20} {'DG位置':<25} {'容量(MW)':<15}")
        print("-" * 60)

        for scheme in schemes:
            locs = robustness_results[scheme]['locations']
            caps = robustness_results[scheme]['capacities']
            loc_cap_str = ', '.join([f'Bus{l}:{c:.2f}MW' for l, c in zip(locs, caps)])
            print(f"{scheme:<20} {loc_cap_str:<25} {sum(caps):<15.2f}")

        print(f"\n性能对比:")
        print("-" * 80)
        print(f"{'方案':<20} {'平均网损(MW)':<15} {'网损标准差':<12} {'最低电压(p.u.)':<15} {'电压标准差':<12}")
        print("-" * 80)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['mean_losses']:<15.4f} {result['std_losses']:<12.4f} "
                  f"{result['mean_min_voltage']:<15.4f} {result['std_min_voltage']:<12.4f}")

        print(f"\n最坏情况分析:")
        print("-" * 60)
        print(f"{'方案':<20} {'最坏网损(MW)':<15} {'最坏电压(p.u.)':<15}")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            print(f"{scheme:<20} {result['worst_case_losses']:<15.4f} {result['worst_case_voltage']:<15.4f}")

        print(f"\n鲁棒性评估:")
        print("-" * 60)

        for scheme in schemes:
            result = robustness_results[scheme]
            loss_cv = result['std_losses'] / result['mean_losses'] if result['mean_losses'] > 0 else 0
            volt_cv = result['std_min_voltage'] / result['mean_min_voltage'] if result['mean_min_voltage'] > 0 else 0

            print(f"{scheme:<20} 网损变异系数: {loss_cv:.4f}, 电压变异系数: {volt_cv:.4f}")

            if loss_cv < 0.1 and volt_cv < 0.01:
                stability = "高鲁棒性"
            elif loss_cv < 0.2 and volt_cv < 0.02:
                stability = "中等鲁棒性"
            else:
                stability = "低鲁棒性"

            print(f"{'':<20} 稳定性评级: {stability}")

    def plot_optimization_results(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities):
        """快速绘图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

        buses = range(len(self.dn.buses))
        ax1.plot(buses, base_metrics['voltage_profile'], 'b-o', label='Without DG', linewidth=2)
        ax1.plot(buses, optimal_metrics['voltage_profile'], 'r-s', label='With DG', linewidth=2)
        ax1.axhline(y=0.95, color='gray', linestyle='--', alpha=0.7)
        ax1.set_xlabel('Bus Number')
        ax1.set_ylabel('Voltage (p.u.)')
        ax1.set_title('Voltage Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 性能指标对比
        metrics_labels = ['Losses(MW)', 'Min Voltage(p.u.)']
        base_values = [base_metrics['losses'], base_metrics['min_voltage']]
        optimal_values = [optimal_metrics['losses'], optimal_metrics['min_voltage']]

        x_pos = np.arange(len(metrics_labels))
        width = 0.35

        ax2.bar(x_pos - width / 2, base_values, width, label='Without DG', alpha=0.8)
        ax2.bar(x_pos + width / 2, optimal_values, width, label='With DG', alpha=0.8)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(metrics_labels)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # DG配置
        ax3.axis('off')
        dg_info = [f'DG{i + 1}: Bus {loc}, {cap}MW' for i, (loc, cap) in
                   enumerate(zip(optimal_locations, optimal_capacities))]
        ax3.text(0.1, 0.8, '\n'.join(dg_info), transform=ax3.transAxes,
                 fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax3.set_title('Optimal Configuration')

        # 收敛曲线
        ax4.plot(range(1, len(self.best_score_trace) + 1), self.best_score_trace, 'b-', linewidth=2)
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('Best Score')
        ax4.set_title('Convergence Curve')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('dg_optimization_results_optimized.png', dpi=200, bbox_inches='tight')
        plt.show()


def main():
    """完整的主函数（含对比分析）"""
    print("分布式电源优化规划 (含标准方案对比与鲁棒性分析)")
    print("=" * 60)

    # 1. 创建配电网
    from build_model import RadialDistributionNetwork

    print("\n1. 创建配电网...")
    distribution_network = RadialDistributionNetwork(
        n_buses=10, base_voltage=10.0, line_length=0.4, base_load=0.3
    )

    # 2. 创建优化器
    print("\n2. 初始化优化器...")
    optimizer = OptimizedDGPlanningOptimizer(
        distribution_network,
        load_growth_rate=0.1,
        n_scenarios=2000,
        n_reduced=5,
        approximate_mode=False
    )

    # 3. 生成场景
    print("\n3. 生成场景...")
    optimizer.generate_and_reduce_scenarios(wind_capacity=2.0, pv_capacity=1.5, latitude=32.0)

    # 4. 应用负荷增长
    print("\n4. 应用负荷增长...")
    optimizer.apply_load_growth()
    optimizer.run_power_flow()
    base_metrics = optimizer.get_performance_metrics()

    print(f"\n基础情况: 网损={base_metrics['losses']:.4f}MW, 最低电压={base_metrics['min_voltage']:.4f}p.u.")

    # 5. 运行优化
    print("\n5. 开始PSO优化...")
    result = optimizer.particle_swarm_optimization(
        n_dg_units=3, n_particles=15, max_iter=15, patience=3
    )

    # 6. 应用最优解
    optimal_locations, optimal_capacities = optimizer.apply_optimal_solution(result.x, n_dg_units=3)
    optimal_metrics = optimizer.get_performance_metrics()

    # 7. 输出优化报告
    computation_time = optimizer.optimization_history[-1]['computation_time']
    optimizer.print_optimization_report(base_metrics, optimal_metrics,
                                        optimal_locations, optimal_capacities, computation_time)

    # 8. 对比分析
    print("\n6. 标准方案对比与鲁棒性分析...")
    robustness_results = optimizer.evaluate_standard_scenarios()

    # 9. 输出对比报告
    optimizer.robustness_analyzer.print_comparison_report(robustness_results)

    # 10. 可视化对比
    optimizer.robustness_analyzer.plot_robustness_comparison(robustness_results)

    # 11. 保存详细数据
    print("\n7. 保存对比数据...")
    comparison_df = pd.DataFrame({
        'Scheme': list(robustness_results.keys()),
        'DG_Locations': [str(r['locations']) for r in robustness_results.values()],
        'DG_Capacities': [str(r['capacities']) for r in robustness_results.values()],
        'Mean_Losses': [r['mean_losses'] for r in robustness_results.values()],
        'Std_Losses': [r['std_losses'] for r in robustness_results.values()],
        'Mean_Min_Voltage': [r['mean_min_voltage'] for r in robustness_results.values()],
        'Std_Min_Voltage': [r['std_min_voltage'] for r in robustness_results.values()],
        'Worst_Case_Losses': [r['worst_case_losses'] for r in robustness_results.values()],
        'Worst_Case_Voltage': [r['worst_case_voltage'] for r in robustness_results.values()]
    })
    comparison_df.to_csv('robustness_analysis.csv', index=False, encoding='utf-8-sig')

    # 12. 场景数据保存
    if optimizer.scenario_generator:
        optimizer.scenario_generator.save_scenarios(
            filename_prefix='final_scenarios'
        )

    print("\n仿真完成！所有结果已保存。")


if __name__ == "__main__":
    mp.freeze_support()
    main()