"""
分布式电源选址定容规划 - 真正的鲁棒优化主程序
"""

import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import json
import datetime
from true_robust_optimizer import TrueRobustOptimizer

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def convert_numpy_to_python(obj):
    """将numpy类型转换为Python原生类型以便JSON序列化"""
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, 
                         np.int32, np.int64, np.uint8, np.uint16, 
                         np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, (np.void)): 
        return None
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_python(item) for item in obj]
    else:
        return obj

def save_optimization_result(optimizer, locations, capacities, types, computation_time):
    """保存优化结果到JSON文件"""
    # 构建结果数据
    result_data = {
        'timestamp': datetime.datetime.now().isoformat(),
        'computation_time': computation_time,
        'n_scenarios': optimizer.n_scenarios,
        'optimal_locations': locations,
        'optimal_capacities': capacities,
        'optimal_types': types,
        'dg_configs': list(zip(locations, capacities, types)),
    }
    
    # 添加优化历史（如果有）
    if optimizer.optimization_history:
        try:
            # 转换numpy类型
            history_data = convert_numpy_to_python(optimizer.optimization_history[-1])
            result_data['optimization_history'] = history_data
        except Exception as e:
            print(f"⚠ 转换优化历史时出错: {e}")
            # 创建简化的历史记录
            simplified_history = {
                'algorithm': optimizer.optimization_history[-1].get('algorithm', 'Robust_PSO'),
                'computation_time': float(optimizer.optimization_history[-1].get('computation_time', 0)),
                'optimal_value': float(optimizer.optimization_history[-1].get('optimal_value', 0))
            }
            result_data['optimization_history'] = simplified_history
    
    # 保存到文件
    try:
        with open('true_robust_optimized_dg_config.json', 'w', encoding='utf-8') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        print(f"✓ 优化结果已保存到: true_robust_optimized_dg_config.json")
    except Exception as e:
        print(f"❌ 保存优化结果失败: {e}")
        # 尝试保存简化版本
        try:
            simplified_data = {
                'timestamp': datetime.datetime.now().isoformat(),
                'optimal_locations': locations,
                'optimal_capacities': capacities,
                'optimal_types': types,
                'dg_configs': list(zip(locations, capacities, types))
            }
            with open('true_robust_optimized_dg_config_simple.json', 'w', encoding='utf-8') as f:
                json.dump(simplified_data, f, indent=2, ensure_ascii=False)
            print(f"✓ 简化版结果已保存到: true_robust_optimized_dg_config_simple.json")
        except Exception as e2:
            print(f"❌ 连简化版保存也失败: {e2}")

def plot_robustness_analysis(robustness_analysis, solution_performance):
    """绘制鲁棒性分析图表"""
    try:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('分布式电源配置鲁棒性分析', fontsize=16, fontweight='bold')
        
        # 1. 场景评分分布
        scenarios = list(solution_performance.keys())
        scores = [result['score'] for result in solution_performance.values()]
        
        bars = ax1.bar(scenarios, scores, color='lightblue', edgecolor='navy', alpha=0.8)
        ax1.axhline(y=robustness_analysis['score_statistics']['mean'], 
                    color='red', linestyle='--', 
                    label=f'平均评分: {robustness_analysis["score_statistics"]["mean"]:.3f}')
        ax1.set_xlabel('场景')
        ax1.set_ylabel('综合评分')
        ax1.set_title('各场景下的综合评分分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for i, score in enumerate(scores):
            ax1.text(i, score + 0.01, f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. 鲁棒性指标雷达图
        metrics = ['性能均值', '稳定性', '电压安全', '最坏情况']
        values = [
            robustness_analysis['score_statistics']['mean'],
            1 - robustness_analysis['score_statistics']['cv'],
            robustness_analysis['voltage_statistics']['mean_min_voltage'],
            1 - (robustness_analysis['worst_case_scenario']['score'] / robustness_analysis['score_statistics']['mean'])
        ]
        
        # 归一化到0-1
        values = [max(0, min(1, v)) for v in values]
        values += values[:1]  # 闭合雷达图
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        ax2 = plt.subplot(222, polar=True)
        ax2.plot(angles, values, 'o-', linewidth=2, label='鲁棒性指标')
        ax2.fill(angles, values, alpha=0.25)
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics)
        ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax2.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
        ax2.set_title('鲁棒性指标雷达图')
        ax2.grid(True)
        
        # 3. 电压质量分析
        min_voltages = [result['metrics']['min_voltage'] for result in solution_performance.values()]
        
        ax3.bar(scenarios, min_voltages, color=['red' if v < 0.95 else 'green' for v in min_voltages], 
                alpha=0.8, edgecolor='black')
        ax3.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='电压下限 (0.95 p.u.)')
        ax3.set_xlabel('场景')
        ax3.set_ylabel('最低电压 (p.u.)')
        ax3.set_title('各场景最低电压')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. DG出力波动分析
        dg_names = list(solution_performance[scenarios[0]]['dg_powers'].keys())
        scenario_powers = {dg_name: [] for dg_name in dg_names}
        
        for scenario in scenarios:
            for dg_name, power_info in solution_performance[scenario]['dg_powers'].items():
                scenario_powers[dg_name].append(power_info['actual_power'])
        
        for dg_name, powers in scenario_powers.items():
            ax4.plot(scenarios, powers, 'o-', label=dg_name, markersize=4)
        
        ax4.set_xlabel('场景')
        ax4.set_ylabel('实际出力 (MW)')
        ax4.set_title('各场景下DG实际出力')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('true_robustness_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"⚠ 绘制鲁棒性分析图表时出错: {e}")
        # 创建简单的图表作为后备
        plt.figure(figsize=(10, 6))
        scores = [result['score'] for result in solution_performance.values()]
        plt.plot(range(len(scores)), scores, 'bo-')
        plt.xlabel('场景编号')
        plt.ylabel('综合评分')
        plt.title('场景性能评分')
        plt.grid(True)
        plt.savefig('simple_robustness_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def print_comprehensive_report(report, robustness_analysis):
    """打印综合分析报告"""
    print("\n" + "=" * 80)
    print("分布式电源鲁棒优化综合分析报告")
    print("=" * 80)
    
    opt_summary = report['optimization_summary']
    robustness = report['robustness_analysis']
    recommendations = report['recommendations']
    
    print(f"\n优化总结:")
    print(f"  算法: {opt_summary['algorithm']}")
    print(f"  计算时间: {opt_summary['computation_time']:.2f} 秒")
    print(f"  最优评分: {opt_summary['optimal_value']:.4f}")
    print(f"  场景数量: {opt_summary['n_scenarios']}")
    
    print(f"\n鲁棒性分析:")
    score_stats = robustness['score_statistics']
    print(f"  平均评分: {score_stats['mean']:.4f}")
    print(f"  评分标准差: {score_stats['std']:.4f}")
    print(f"  最坏评分: {score_stats['min']:.4f}")
    print(f"  评分变异系数: {score_stats['cv']:.4f}")
    
    voltage_stats = robustness['voltage_statistics']
    print(f"  平均最低电压: {voltage_stats['mean_min_voltage']:.4f} p.u.")
    print(f"  最差电压: {voltage_stats['min_min_voltage']:.4f} p.u.")
    print(f"  电压越限场景数: {voltage_stats['violation_count']}")
    
    print(f"  鲁棒性指数: {robustness['robustness_index']:.4f}")
    
    worst_case = robustness['worst_case_scenario']
    print(f"  最坏场景: {worst_case['scenario']}")
    print(f"    评分: {worst_case['score']:.4f}")
    print(f"    网损: {worst_case['losses']:.4f} MW")
    print(f"    最低电压: {worst_case['min_voltage']:.4f} p.u.")
    
    print(f"\n建议:")
    for i, recommendation in enumerate(recommendations, 1):
        print(f"  {i}. {recommendation}")

def main_true_robust_optimization():
    """真正的鲁棒优化主流程"""
    print("分布式电源选址定容规划 - 真正的鲁棒优化")
    print("=" * 60)
    
    try:
        # 首先创建树干式配电网
        from build_model import RadialDistributionNetwork
        
        print("创建树干式配电网...")
        distribution_network = RadialDistributionNetwork(
            n_buses=10,
            base_voltage=10.0,
            line_length=0.4,
            base_load=0.3
        )
        
        # 创建真正的鲁棒优化器
        print("初始化鲁棒优化器...")
        robust_optimizer = TrueRobustOptimizer(
            distribution_network,
            load_growth_rate=0.1,
            n_scenarios=15  # 使用15个场景进行优化
        )
        
        # 应用负荷增长
        print("应用10%负荷增长...")
        robust_optimizer.apply_load_growth()
        
        # 获取负荷增长后的基础情况
        robust_optimizer.run_power_flow()
        base_metrics = robust_optimizer.get_performance_metrics()
        
        print(f"\n负荷增长后基础情况:")
        print(f"  网损: {base_metrics['losses']:.4f} MW")
        print(f"  最低电压: {base_metrics['min_voltage']:.4f} p.u.")
        print(f"  电压偏差: {base_metrics['voltage_deviation']:.4f} p.u.")
        print(f"  综合评分: {robust_optimizer.fuzzy_comprehensive_evaluation(base_metrics):.4f}")
        
        # 运行真正的鲁棒优化
        print("\n开始真正的鲁棒分布式电源优化规划...")
        start_time = time.time()
        result = robust_optimizer.robust_particle_swarm_optimization(
            n_dg_units=3,
            n_particles=25,
            max_iter=50
        )
        optimization_time = time.time() - start_time
        
        # 应用最优解
        optimal_locations, optimal_capacities, optimal_types = robust_optimizer.apply_optimal_solution(
            result.x, n_dg_units=3
        )
        optimal_metrics = robust_optimizer.get_performance_metrics()
        
        # 进行详细的鲁棒性分析
        print("\n进行详细的鲁棒性分析...")
        robustness_analysis = robust_optimizer.analyze_solution_robustness(
            result.x, n_dg_units=3, n_test_scenarios=20
        )
        
        # 生成综合报告
        comprehensive_report = robust_optimizer.generate_comprehensive_report(
            result, robustness_analysis
        )
        
        # 显示结果
        print_comprehensive_report(comprehensive_report, robustness_analysis)
        
        # 显示网络拓扑和信息
        distribution_network.plot_topology(show_plot=True)
        distribution_network.print_network_info()
        
        # 绘制收敛曲线
        robust_optimizer.plot_convergence_curve()
        
        # 绘制鲁棒性分析图表
        if hasattr(robust_optimizer, 'robust_analysis_results') and robust_optimizer.robust_analysis_results:
            plot_robustness_analysis(robustness_analysis, robust_optimizer.robust_analysis_results['performance'])
        
        # 保存优化结果
        print("\n保存优化结果到文件...")
        save_optimization_result(robust_optimizer, optimal_locations, optimal_capacities, 
                               optimal_types, optimization_time)
        
        print("\n真正的鲁棒优化仿真完成！")
        print("生成的文件:")
        print("  - true_robust_optimized_dg_config.json (优化结果)")
        print("  - robust_pso_convergence.png (收敛曲线)")
        print("  - true_robustness_analysis.png (鲁棒性分析)")
        print("  - 10_image.png (网络拓扑图)")
        
    except Exception as e:
        print(f"\n❌ 程序执行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 建议: 检查配电网参数和依赖库是否正确安装")

if __name__ == "__main__":
    main_true_robust_optimization()