"""
分布式电源选址定容规划仿真程序 - 改进版本
在优化环节引入不确定性分析
"""

import warnings
import matplotlib.pyplot as plt
import numpy as np

from improved_optimizer import RobustDGPlanningOptimizer

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def save_optimization_result(locations, capacities, computation_time):
    """保存优化结果到JSON文件"""
    import json
    import datetime

    result_data = {
        'timestamp': datetime.datetime.now().isoformat(),
        'computation_time': computation_time,
        'optimal_locations': locations,
        'optimal_capacities': capacities,
        'dg_configs': list(zip(locations, capacities))
    }

    with open('optimized_dg_config.json', 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    print(f"✓ 优化结果已保存到: optimized_dg_config.json")
    print(f"  最优配置: {list(zip(locations, capacities))}")


def main_robust():
    """主函数 - 鲁棒优化版本"""
    print("分布式电源选址定容规划仿真 - 鲁棒优化版本")
    print("=" * 50)

    # 首先创建树干式配电网
    from build_model import RadialDistributionNetwork

    print("创建树干式配电网...")
    distribution_network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 创建鲁棒优化器
    print("初始化鲁棒优化器...")
    robust_optimizer = RobustDGPlanningOptimizer(
        distribution_network,
        load_growth_rate=0.1,
        dg_type_mix={'pv': 0.5, 'wind': 0.5},  # 50%光伏, 50%风电
        n_scenarios=20  # 15个场景
    )

    # 应用负荷增长（使用基础优化器）
    print("应用10%负荷增长...")
    robust_optimizer.base_optimizer.apply_load_growth()

    # 获取负荷增长后的基础情况
    robust_optimizer.base_optimizer.run_power_flow()
    base_metrics = robust_optimizer.base_optimizer.get_performance_metrics()

    print(f"\n负荷增长后基础情况:")
    print(f"  网损: {base_metrics['losses']:.4f} MW")
    print(f"  最低电压: {base_metrics['min_voltage']:.4f} p.u.")
    print(f"  电压偏差: {base_metrics['voltage_deviation']:.4f} p.u.")
    print(f"  综合评分: {robust_optimizer.base_optimizer.fuzzy_comprehensive_evaluation(base_metrics):.4f}")

    # 运行鲁棒优化
    print("\n开始鲁棒分布式电源优化规划...")
    result = robust_optimizer.robust_particle_swarm_optimization(
        n_dg_units=3,
        n_particles=20,
        max_iter=50
    )

    # 应用最优解（使用额定容量）
    optimal_locations, optimal_capacities = robust_optimizer.base_optimizer.apply_optimal_solution(
        result.x, n_dg_units=3
    )
    optimal_metrics = robust_optimizer.base_optimizer.get_performance_metrics()

    # 鲁棒性分析
    print("\n进行鲁棒性分析...")
    robustness_results = robust_optimizer.analyze_robustness(result.x, n_dg_units=3)

    # 显示结果
    computation_time = robust_optimizer.base_optimizer.optimization_history[-1]['computation_time']
    robust_optimizer.base_optimizer.print_optimization_report(
        base_metrics, optimal_metrics,
        optimal_locations, optimal_capacities, computation_time
    )

    # 显示鲁棒性分析结果
    print_robustness_analysis(robustness_results, optimal_locations, optimal_capacities)

    # 显示网络拓扑和信息
    distribution_network.plot_topology(show_plot=True)
    distribution_network.print_network_info()

    # 绘制结果图表
    robust_optimizer.base_optimizer.plot_optimization_results(
        base_metrics, optimal_metrics,
        optimal_locations, optimal_capacities
    )

    # 绘制鲁棒性分析图表
    plot_robustness_analysis(robustness_results)

    print("\n鲁棒优化仿真完成！结果已保存到文件。")

    print("\n保存优化结果到文件...")
    save_optimization_result(optimal_locations, optimal_capacities, computation_time)


def print_robustness_analysis(robustness_results, locations, capacities):
    """打印鲁棒性分析结果"""
    print("\n" + "=" * 80)
    print("鲁棒性分析结果")
    print("=" * 80)

    scores = [result['score'] for result in robustness_results.values()]

    print(f"场景数量: {len(robustness_results)}")
    print(f"平均综合评分: {np.mean(scores):.4f}")
    print(f"评分标准差: {np.std(scores):.4f}")
    print(f"最坏场景评分: {np.min(scores):.4f}")
    print(f"最好场景评分: {np.max(scores):.4f}")
    print(f"评分变异系数: {np.std(scores) / np.mean(scores):.4f}")

    print(f"\nDG配置:")
    for i, (loc, cap) in enumerate(zip(locations, capacities)):
        print(f"  DG{i + 1}: 总线 {loc}, 容量 {cap:.2f} MW")

    print("\n各场景表现:")
    for scenario, result in robustness_results.items():
        print(f"  {scenario}: 评分 {result['score']:.4f}")
        for dg_name, power in result['powers'].items():
            print(f"    {dg_name}: 实际出力 {power:.3f} MW")


def plot_robustness_analysis(robustness_results):
    """绘制鲁棒性分析图表"""
    scenarios = list(robustness_results.keys())
    scores = [result['score'] for result in robustness_results.values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 场景评分分布
    ax1.bar(scenarios, scores, color='lightblue', edgecolor='navy', alpha=0.8)
    ax1.axhline(y=np.mean(scores), color='red', linestyle='--', label=f'平均评分: {np.mean(scores):.3f}')
    ax1.set_xlabel('场景')
    ax1.set_ylabel('综合评分')
    ax1.set_title('各场景下的综合评分')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)

    # 添加数值标签
    for i, score in enumerate(scores):
        ax1.text(i, score + 0.01, f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

    # 出力波动分析
    scenario_powers = []
    for scenario, result in robustness_results.items():
        powers = list(result['powers'].values())
        scenario_powers.append(powers)

    # 箱型图显示出力波动
    ax2.boxplot(scenario_powers, labels=scenarios)
    ax2.set_xlabel('场景')
    ax2.set_ylabel('DG出力 (MW)')
    ax2.set_title('各场景下DG出力分布')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('robustness_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main_robust()
