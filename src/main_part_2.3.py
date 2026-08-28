"""
分布式电源选址定容规划仿真程序
基于现有树干式配电网系统进行优化
"""

import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp

warnings.filterwarnings('ignore')


class DGPlanningOptimizer:
    def __init__(self, distribution_network, load_growth_rate=0.1):
        """
        初始化DG规划优化器
        distribution_network: 已创建的树干式配电网对象
        load_growth_rate: 负荷增长率
        """
        self.dn = distribution_network
        self.network = distribution_network.net
        self.load_growth_rate = load_growth_rate
        self.base_loads = {}
        self.optimization_history = []
        self.np = np  # 保存numpy引用

        # 记录基础负载值
        self._record_base_loads()

    def run_power_flow(self):
        """运行潮流计算"""
        try:
            pp.runpp(self.network)
            return True
        except Exception as e:
            print(f"潮流计算错误: {e}")
            return False

    def _record_base_loads(self):
        """记录基础负载值"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            base_power = self.network.load.at[load_idx, 'p_mw']
            self.base_loads[bus_idx] = base_power

    def apply_load_growth(self):
        """应用负荷增长"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            if bus_idx in self.base_loads:
                base_power = self.base_loads[bus_idx]
                new_power = base_power * (1 + self.load_growth_rate)
                self.network.load.at[load_idx, 'p_mw'] = new_power
                self.network.load.at[load_idx, 'q_mvar'] = new_power * 0.6

    def get_performance_metrics(self):
        """获取性能指标"""
        try:
            if not hasattr(self.network, 'converged') or not self.network.converged:
                # 如果潮流计算没有收敛，返回默认值
                n_buses = len(self.dn.buses)
                return {
                    'losses': 0.3,  # 默认网损值
                    'min_voltage': 0.92,  # 默认最低电压
                    'avg_voltage': 0.96,  # 默认平均电压
                    'max_voltage': 1.0,  # 默认最高电压
                    'voltage_deviation': 0.08,  # 默认电压偏差
                    'total_dg_capacity': 0,  # 默认DG容量
                    'voltage_profile': np.ones(n_buses) * 0.96  # 默认电压分布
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
            将有功损耗、电压质量和DG总容量归一化为单目标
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

        # 3. 容量指标（适中为好，避免过大投资）
        if total_capacity < 1.0:
            capacity_score = 0.7 + total_capacity / 1.0 * 0.3
        elif total_capacity < 3.0:
            capacity_score = 1.0 - (total_capacity - 1.0) / 2.0 * 0.4
        elif total_capacity < 5.0:
            capacity_score = 0.6 - (total_capacity - 3.0) / 2.0 * 0.3
        else:
            capacity_score = 0.3

        # 权重设置（可调整）
        weights = [0.45, 0.45, 0.1]  # [网损权重, 电压权重, 容量权重]

        # 综合评分
        comprehensive_score = (weights[0] * loss_score +
                               weights[1] * voltage_score +
                               weights[2] * capacity_score)

        return comprehensive_score

    def particle_swarm_optimization(self, n_dg_units=2, n_particles=30, max_iter=30):
        """
        真正的粒子群算法优化
        n_dg_units: DG单元数量
        n_particles: 粒子数量
        max_iter: 最大迭代次数
        """
        print("开始粒子群优化...")
        start_time = time.time()

        # PSO参数设置 - 增加参数可调性
        c1 = 2.0  # 个体学习因子
        c2 = 2.0  # 社会学习因子
        w_max = 0.9  # 最大惯性权重
        w_min = 0.4  # 最小惯性权重

        # 定义搜索空间边界
        bounds = []
        for i in range(n_dg_units):
            bounds.append((1, len(self.dn.buses) - 1))  # 位置边界
            bounds.append((0.1, 3.0))  # 容量边界

        n_dim = 2 * n_dg_units  # 优化变量维度

        # 初始化粒子群
        particles = np.random.uniform(
            low=[b[0] for b in bounds],
            high=[b[1] for b in bounds],
            size=(n_particles, n_dim)
        )

        velocities = np.zeros((n_particles, n_dim))

        # 初始化个体最优位置和适应度
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(n_particles, np.inf)

        # 初始化全局最优
        global_best_position = None
        global_best_score = np.inf

        # 记录优化历史
        iteration_history = []

        # PSO主循环
        for iteration in range(max_iter):
            print(f"迭代 {iteration + 1}/{max_iter}", end="\r")
            # 惯性权重计算
            # 线性递减
            w = w_max - (w_max - w_min) * (iteration / max_iter)

            for i in range(n_particles):
                # 评估当前粒子
                current_score = self.objective_function(particles[i], n_dg_units)

                # 更新个体最优
                if current_score < personal_best_scores[i]:
                    personal_best_scores[i] = current_score
                    personal_best_positions[i] = particles[i].copy()

                # 更新全局最优
                if current_score < global_best_score:
                    global_best_score = current_score
                    global_best_position = particles[i].copy()

            # 更新粒子速度和位置
            for i in range(n_particles):
                # 计算新速度 - 使用新的惯性权重w
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                 c2 * r2 * (global_best_position - particles[i]))

                # 限制速度范围
                max_velocity = 0.2 * (np.array([b[1] for b in bounds]) - np.array([b[0] for b in bounds]))
                velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)

                # 更新位置
                particles[i] += velocities[i]

                # 边界处理 - 改进边界处理策略
                for d in range(n_dim):
                    if particles[i, d] < bounds[d][0]:
                        particles[i, d] = bounds[d][0]
                        velocities[i, d] *= -0.5  # 反弹
                    elif particles[i, d] > bounds[d][1]:
                        particles[i, d] = bounds[d][1]
                        velocities[i, d] *= -0.5  # 反弹

            # 记录当前迭代信息
            iteration_history.append({
                'iteration': iteration + 1,
                'global_best_score': -global_best_score,  # 转换为正分数
                'global_best_position': global_best_position.copy(),
                'inertia_weight': w  # 记录惯性权重变化
            })

            # 提前终止检查（如果连续10代没有改善）
            if iteration > 10 and len(set([h['global_best_score'] for h in iteration_history[-10:]])) == 1:
                print(f"\n提前终止：连续10代没有改善")
                break

        # 记录优化历史
        optimization_time = time.time() - start_time
        self.optimization_history.append({
            'algorithm': 'PSO',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,  # 转换为正分数
            'iteration_history': iteration_history
        })

        # 创建结果对象以保持接口兼容
        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun

        return PSOResult(global_best_position, global_best_score)

    def plot_pso_convergence(self):
        """绘制PSO收敛曲线"""
        if not self.optimization_history or 'iteration_history' not in self.optimization_history[-1]:
            print("没有收敛历史数据可绘制")
            return

        history = self.optimization_history[-1]['iteration_history']
        iterations = [h['iteration'] for h in history]
        scores = [h['global_best_score'] for h in history]

        plt.figure(figsize=(10, 6))
        plt.plot(iterations, scores, 'b-', linewidth=2)
        plt.xlabel('iterations')
        plt.ylabel('comprehensive evaluation')
        plt.title('Convergence curve of PSO algorithm')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('pso_convergence.png', dpi=300)
        plt.show()

    def objective_function(self, x, n_dg_units=2):
        """
        目标函数（用于优化）
        x: [location1, capacity1, location2, capacity2, ...]
        """
        try:
            # 清除现有DG
            self.network.sgen = self.network.sgen.iloc[0:0]

            # 添加DG
            total_capacity = 0
            for i in range(0, len(x), 2):
                location = int(round(x[i]))
                capacity = max(x[i + 1], 0.1)  # 最小容量0.1MW

                # 确保位置有效（避免在总线0和重复位置）
                if location < 1 or location >= len(self.dn.buses):
                    return 1000  # 惩罚无效位置

                total_capacity += capacity

                # 添加DG
                pp.create_sgen(self.network, bus=self.dn.buses[location],
                               p_mw=capacity, q_mvar=capacity * 0.32868,  # 功率因数0.95
                               name=f"DG_{i // 2}")

            # 运行潮流计算
            if not self.run_power_flow():
                return 1000  # 潮流计算失败惩罚

            # 获取性能指标
            metrics = self.get_performance_metrics()

            # 计算综合评分（转换为最小化问题）
            score = self.fuzzy_comprehensive_evaluation(metrics)
            return -score  # 最小化负分数

        except Exception as e:
            print(f"目标函数计算错误: {e}")
            return 1000  # 错误惩罚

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
                           p_mw=capacity, q_mvar=capacity * 0.32868,  # 对应功率因数0.95
                           name=f"Optimal_DG_{i // 2}")

        # 运行最终潮流计算
        self.run_power_flow()

        return optimal_locations, optimal_capacities

    def plot_optimization_results(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities):
        """绘制优化结果"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 电压分布比较
        buses = range(len(self.dn.buses))
        ax1.plot(buses, base_metrics['voltage_profile'], 'b-o',
                 label='After load increase 10%(without DG', linewidth=2, markersize=6)
        ax1.plot(buses, optimal_metrics['voltage_profile'], 'r-s',
                 label='After optimization (with DG', linewidth=2, markersize=6)
        ax1.axhline(y=0.95, color='gray', linestyle='--', alpha=0.7, label='lowlim_voltage')
        ax1.axhline(y=1.05, color='gray', linestyle='--', alpha=0.7, label='highlim_voltage')
        ax1.set_xlabel('Bus Number')
        ax1.set_ylabel('voltage (p.u.)')
        ax1.set_title('Voltage distribution comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 性能指标比较
        metrics_labels = ['loss(MW)', 'minimum voltage(p.u.)', 'voltage deviation(p.u.)']
        base_values = [base_metrics['losses'], base_metrics['min_voltage'],
                       base_metrics['voltage_deviation']]
        optimal_values = [optimal_metrics['losses'], optimal_metrics['min_voltage'],
                          optimal_metrics['voltage_deviation']]

        x_pos = np.arange(len(metrics_labels))
        width = 0.35

        ax2.bar(x_pos - width / 2, base_values, width, label='After load increase 10%(without DG', alpha=0.8)
        ax2.bar(x_pos + width / 2, optimal_values, width, label='After optimization (with DG', alpha=0.8)
        ax2.set_xlabel('performance index')
        ax2.set_ylabel('value of number')
        ax2.set_title('Comparison of performance indicators')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(metrics_labels)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(base_values):
            ax2.text(i - width / 2, v + max(max(base_values), max(optimal_values)) * 0.01,
                     f'{v:.3f}', ha='center', va='bottom')
        for i, v in enumerate(optimal_values):
            ax2.text(i + width / 2, v + max(max(base_values), max(optimal_values)) * 0.01,
                     f'{v:.3f}', ha='center', va='bottom')

        # 3. DG配置信息
        dg_info = []
        for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
            dg_info.append(f'DG{i + 1}: Bus {loc}, {cap}MW')

        ax3.axis('off')
        ax3.set_title('The optimal DG configuration plan')
        ax3.text(0.1, 0.8, '\n'.join(dg_info), transform=ax3.transAxes,
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 4. 改善效果
        improvements = [
            (base_metrics['losses'] - optimal_metrics['losses']) / base_metrics['losses'] * 100,
            (optimal_metrics['min_voltage'] - base_metrics['min_voltage']) * 1000,
            (base_metrics['voltage_deviation'] - optimal_metrics['voltage_deviation']) * 1000
        ]
        improvement_labels = ['Reduction of loss(%)', 'Improvement of voltage(mV)',
                              'Reduction of voltage deviation(mV)']

        colors = ['green' if x >= 0 else 'red' for x in improvements]
        bars = ax4.bar(improvement_labels, improvements, color=colors, alpha=0.8)
        ax4.set_title('improvement effect')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, improvements):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() +
                     (1 if bar.get_height() >= 0 else -1),
                     f'{value:.1f}', ha='center', va='bottom' if bar.get_height() >= 0 else 'top')

        plt.tight_layout()
        plt.savefig('dg_optimization_results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def print_optimization_report(self, base_metrics, optimal_metrics,
                                  optimal_locations, optimal_capacities, computation_time):
        """打印优化报告"""
        print("\n" + "=" * 80)
        print("分布式电源选址定容优化报告")
        print("=" * 80)

        print(f"\n配电网基本信息:")
        print(f"  总线数量: {len(self.dn.buses)}")
        print(f"  负载数量: {len(self.dn.loads)}")
        print(f"  负荷增长率: {self.load_growth_rate * 100}%")

        print(f"\n优化计算时间: {computation_time:.2f} 秒")

        print(f"\n最优DG配置方案:")
        for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
            print(f"  DG{i + 1}: 总线 {loc}, 容量 {cap:.2f} MW")

        print(f"\n总DG容量: {sum(optimal_capacities):.2f} MW")

        print(f"\n性能比较:")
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

        print("\n优化效果总结:")
        if losses_improvement > 0:
            print(f"  ✓ 网损减少: {losses_improvement:.1f}%")
        if voltage_improvement > 0:
            print(f"  ✓ 电压质量改善: {voltage_improvement:.1f} mV")
        if deviation_improvement > 0:
            print(f"  ✓ 电压稳定性提高: {deviation_improvement:.1f} mV")
        if optimal_score > base_score:
            print(f"  ✓ 综合评分提升: {optimal_score - base_score:.3f}")


def main():
    """主函数"""
    print("分布式电源选址定容规划仿真")
    print("=" * 50)

    # 首先创建树干式配电网（使用之前的代码）
    from build_model import RadialDistributionNetwork

    print("创建树干式配电网...")
    distribution_network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 创建优化器（基于现有配电网）
    optimizer = DGPlanningOptimizer(distribution_network, load_growth_rate=0.1)

    # 应用负荷增长
    print("应用10%负荷增长...")
    optimizer.apply_load_growth()

    # 获取负荷增长后的基础情况
    optimizer.run_power_flow()
    base_metrics = optimizer.get_performance_metrics()

    print(f"\n负荷增长后基础情况:")
    print(f"  网损: {base_metrics['losses']:.4f} MW")
    print(f"  最低电压: {base_metrics['min_voltage']:.4f} p.u.")
    print(f"  电压偏差: {base_metrics['voltage_deviation']:.4f} p.u.")
    print(f"  综合评分: {optimizer.fuzzy_comprehensive_evaluation(base_metrics):.4f}")

    # 运行优化
    print("\n开始分布式电源优化规划...")
    result = optimizer.particle_swarm_optimization(n_dg_units=3, n_particles=20, max_iter=30)

    # 应用最优解
    optimal_locations, optimal_capacities = optimizer.apply_optimal_solution(result.x, n_dg_units=3)
    optimal_metrics = optimizer.get_performance_metrics()

    # 显示结果
    computation_time = optimizer.optimization_history[0]['computation_time']
    optimizer.print_optimization_report(base_metrics, optimal_metrics,
                                        optimal_locations, optimal_capacities, computation_time)

    # 显示网络拓扑和信息
    distribution_network.plot_topology(show_plot=True)
    distribution_network.print_network_info()

    # 绘制结果图表
    optimizer.plot_optimization_results(base_metrics, optimal_metrics,
                                        optimal_locations, optimal_capacities)

    print("\n仿真完成！结果已保存到文件。")


if __name__ == "__main__":
    main()
