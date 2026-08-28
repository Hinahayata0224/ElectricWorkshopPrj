"""
场景对比分析程序 - 增强可视化版本（包含鲁棒性分析）
完成任务书2.4要求的不同场景结果比对分析
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from improved_optimizer import RobustDGPlanningOptimizer

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class EnhancedScenarioAnalyzer:
    def __init__(self, distribution_network):
        self.dn = distribution_network
        self.network = distribution_network.net
        self.scenario_results = {}
        self.robust_optimizer = None

        # 初始化鲁棒优化器
        self._init_robust_optimizer()

    def load_optimized_configuration(self):
        """从文件加载优化配置"""
        import json
        import os

        config_file = 'optimized_dg_config.json'

        if not os.path.exists(config_file):
            print(f"⚠ 优化配置文件 {config_file} 不存在")
            print("请先运行 main_part_2.3_improved.py 生成优化结果")
            return None

        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                result_data = json.load(f)

            dg_configs = result_data.get('dg_configs', [])
            locations = result_data.get('optimal_locations', [])
            capacities = result_data.get('optimal_capacities', [])

            # 确保配置格式正确
            if dg_configs:
                print(f"✓ 从文件加载优化配置: {dg_configs}")
                return dg_configs
            elif locations and capacities:
                # 如果只有locations和capacities，组合成configs
                dg_configs = list(zip(locations, capacities))
                print(f"✓ 从文件加载优化配置: {dg_configs}")
                return dg_configs
            else:
                print("⚠ 优化配置文件中没有有效的配置数据")
                return None

        except Exception as e:
            print(f"⚠ 读取优化配置文件失败: {e}")
            return None

    def _init_robust_optimizer(self):
        """初始化鲁棒优化器"""
        try:
            self.robust_optimizer = RobustDGPlanningOptimizer(
                self.dn,
                load_growth_rate=0.1,
                dg_type_mix={'pv': 0.6, 'wind': 0.4},
                n_scenarios=5
            )
            print("✓ 鲁棒优化器初始化成功")
        except Exception as e:
            print(f"⚠ 鲁棒优化器初始化失败: {e}")
            self.robust_optimizer = None

    def run_scenario(self, scenario_name, dg_configs, load_growth_rate=0.0, run_robust_analysis=False):
        """
        运行特定场景
        scenario_name: 场景名称
        dg_configs: DG配置列表 [(位置, 容量), ...]
        load_growth_rate: 负荷增长率
        run_robust_analysis: 是否运行鲁棒性分析
        """
        print(f"\n运行场景: {scenario_name}")

        # 重置网络状态
        self._reset_network()

        # 应用负荷增长
        if load_growth_rate > 0:
            self._apply_load_growth(load_growth_rate)

        # 添加DG配置
        for location, capacity in dg_configs:
            if capacity > 0:  # 只有容量大于0才添加DG
                self.dn.add_distributed_generator(location, capacity)

        # 运行潮流计算
        success = self.dn.run_power_flow()
        if not success:
            print(f"警告: {scenario_name} 场景潮流计算失败")
            return None

        # 获取性能指标
        metrics = self._get_performance_metrics()

        # 存储场景结果
        self.scenario_results[scenario_name] = {
            'dg_configs': dg_configs,
            'load_growth_rate': load_growth_rate,
            'metrics': metrics,
            'voltage_profile': self.network.res_bus.vm_pu.values.copy() if hasattr(self.network.res_bus,
                                                                                   'vm_pu') else np.ones(
                len(self.dn.buses)) * 0.98,
            'success': success,
            'robust_analysis': None
        }

        # 如果启用鲁棒性分析且优化器可用
        if run_robust_analysis and self.robust_optimizer and len(dg_configs) > 0:
            print(f"  进行鲁棒性分析...")
            robust_results = self._run_robust_analysis(dg_configs)
            self.scenario_results[scenario_name]['robust_analysis'] = robust_results

        return metrics

    def _run_robust_analysis(self, dg_configs):
        """运行鲁棒性分析"""
        try:
            # 转换为优化器需要的格式
            solution = []
            for location, capacity in dg_configs:
                solution.extend([location, capacity])

            # 运行鲁棒性分析
            robustness_results = self.robust_optimizer.analyze_robustness(
                solution, n_dg_units=len(dg_configs)
            )

            # 计算鲁棒性指标
            scores = [result['score'] for result in robustness_results.values()]
            robust_metrics = {
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'min_score': np.min(scores),
                'max_score': np.max(scores),
                'robustness_index': np.mean(scores) / np.std(scores) if np.std(scores) > 0 else 0,
                'scenario_count': len(robustness_results),
                'detailed_results': robustness_results
            }

            return robust_metrics

        except Exception as e:
            print(f"鲁棒性分析失败: {e}")
            return None

    def _reset_network(self):
        """重置网络到初始状态"""
        # 清除所有DG
        self.dn.clear_dg_units()

        # 重置负载到初始值
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            base_power = 0.25 * (1 + 0.08 * bus_idx)  # 相同地计算公式
            self.network.load.at[load_idx, 'p_mw'] = base_power
            self.network.load.at[load_idx, 'q_mvar'] = base_power * 0.6

    def _apply_load_growth(self, growth_rate):
        """应用负荷增长"""
        for load_idx in self.dn.loads:
            current_p = self.network.load.at[load_idx, 'p_mw']
            current_q = self.network.load.at[load_idx, 'q_mvar']

            self.network.load.at[load_idx, 'p_mw'] = current_p * (1 + growth_rate)
            self.network.load.at[load_idx, 'q_mvar'] = current_q * (1 + growth_rate)

    def _get_performance_metrics(self):
        """获取性能指标"""
        if not hasattr(self.network, 'converged') or not self.network.converged:
            return {
                'losses': 0.15,
                'min_voltage': 0.94,
                'max_voltage': 1.02,
                'voltage_deviation': 0.08,
                'total_dg_capacity': 0,
                'voltage_profile': np.ones(len(self.dn.buses)) * 0.98
            }

        voltage_profile = self.network.res_bus.vm_pu.values
        min_voltage = voltage_profile.min()
        max_voltage = voltage_profile.max()

        losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
        total_dg_capacity = self.network.sgen.p_mw.sum() if len(self.network.sgen) > 0 else 0

        return {
            'losses': losses,
            'min_voltage': min_voltage,
            'max_voltage': max_voltage,
            'voltage_deviation': max_voltage - min_voltage,
            'total_dg_capacity': total_dg_capacity,
            'voltage_profile': voltage_profile.copy()
        }

    def run_comprehensive_analysis(self):
        print("分布式电源不同场景对比分析（增强版）")
        print("=" * 80)

        optimized_config = self.load_optimized_configuration()

        # 定义不同场景
        scenarios = {
            # 场景1: 基础情况（无DG，无负荷增长）
            "基础情况": {
                "dg_configs": [],
                "load_growth_rate": 0.0,
                "run_robust": False
            },

            # 场景2: 负荷增长10%（无DG）
            "负荷增长10%": {
                "dg_configs": [],
                "load_growth_rate": 0.1,
                "run_robust": False
            },

            # 场景3: 线路首端集中设置DG
            "线路首端设置DG": {
                "dg_configs": [(1, 2.0), (2, 0.4)],
                "load_growth_rate": 0.1,
                "run_robust": True
            },

            # 场景4: 线路末端设置DG
            "线路末端设置DG": {
                "dg_configs": [(7, 0.6), (8, 0.6), (9, 0.6)],
                "load_growth_rate": 0.1,
                "run_robust": True
            },

            # 场景5: 在线路链接最多的节点均匀设置DG
            "链接最多DG": {
                "dg_configs": [(1, 0.6), (3, 0.6), (6, 0.6)],
                "load_growth_rate": 0.1,
                "run_robust": True
            },

            # 场景6: 优化后配置（使用PSO结果）
            "PSO优化配置": {
                "dg_configs": optimized_config,
                "load_growth_rate": 0.1,
                "run_robust": True
            }
        }

        # 运行所有场景
        for scenario_name, config in scenarios.items():
            self.run_scenario(scenario_name,
                              config["dg_configs"],
                              config["load_growth_rate"],
                              config["run_robust"])

        # 生成分析报告
        self.generate_enhanced_analysis_report()

        # 绘制对比图表
        self.plot_comprehensive_analysis()

        # 绘制鲁棒性分析图表
        self.plot_robustness_analysis()

        print("\n增强场景对比分析完成！")

    def generate_enhanced_analysis_report(self):
        print("\n" + "=" * 80)
        print("场景对比分析报告（含鲁棒性分析）")
        print("=" * 80)

        # 创建结果表格
        results_data = []
        base_metrics = self.scenario_results["基础情况"]['metrics']

        for scenario_name, result in self.scenario_results.items():
            metrics = result['metrics']
            if metrics is None:
                continue

            # 计算改善效果（相对于基础情况）
            loss_reduction = ((base_metrics['losses'] - metrics['losses']) /
                              base_metrics['losses'] * 100) if base_metrics['losses'] > 0 else 0
            voltage_improvement = (metrics['min_voltage'] - base_metrics['min_voltage']) * 1000

            # 基础性能数据
            scenario_data = {
                '场景': scenario_name,
                'DG总容量(MW)': metrics['total_dg_capacity'],
                '网损(MW)': metrics['losses'],
                '网损减少(%)': loss_reduction,
                '最低电压(p.u.)': metrics['min_voltage'],
                '电压提升(mV)': voltage_improvement,
                '电压偏差(p.u.)': metrics['voltage_deviation'],
                '负荷增长(%)': result['load_growth_rate'] * 100
            }

            # 添加鲁棒性分析数据（如果有）
            if result['robust_analysis']:
                robust_metrics = result['robust_analysis']
                scenario_data.update({
                    '鲁棒平均评分': robust_metrics['mean_score'],
                    '鲁棒标准差': robust_metrics['std_score'],
                    '最坏情况评分': robust_metrics['min_score'],
                    '鲁棒性指数': robust_metrics['robustness_index']
                })

            results_data.append(scenario_data)

        # 创建DataFrame并显示
        df = pd.DataFrame(results_data)
        print("\n性能指标对比表:")
        print("-" * 120)

        # 选择要显示的列（根据是否有鲁棒性数据）
        display_columns = ['场景', 'DG总容量(MW)', '网损(MW)', '网损减少(%)', '最低电压(p.u.)',
                           '电压提升(mV)', '电压偏差(p.u.)', '负荷增长(%)']

        if any('鲁棒' in col for col in df.columns):
            display_columns.extend(['鲁棒平均评分', '鲁棒标准差', '最坏情况评分', '鲁棒性指数'])

        print(df[display_columns].round(3).to_string(index=False))

        # 保存到文件
        df.to_csv('enhanced_scenario_comparison.csv', index=False, encoding='utf-8-sig')
        print(f"\n详细结果已保存到: enhanced_scenario_comparison.csv")

        # 结论分析
        self._draw_enhanced_conclusions(df)

    def _draw_enhanced_conclusions(self, results_df):
        print("\n" + "=" * 80)
        print("增强分析结论")
        print("=" * 80)

        # 基础性能分析
        best_loss_reduction = results_df.loc[results_df['网损减少(%)'].idxmax()]
        best_voltage_improvement = results_df.loc[results_df['电压提升(mV)'].idxmax()]

        print("\n1. 基础性能分析:")
        print(f"   最佳网损减少: {best_loss_reduction['网损减少(%)']:.1f}% ({best_loss_reduction['场景']})")
        print(
            f"   最佳电压改善: {best_voltage_improvement['电压提升(mV)']:.1f} mV ({best_voltage_improvement['场景']})")

        # 鲁棒性分析
        if '鲁棒平均评分' in results_df.columns:
            robust_scenarios = results_df[results_df['鲁棒平均评分'].notna()]
            if not robust_scenarios.empty:
                best_robust_mean = robust_scenarios.loc[robust_scenarios['鲁棒平均评分'].idxmax()]
                best_robust_index = robust_scenarios.loc[robust_scenarios['鲁棒性指数'].idxmax()]
                most_stable = robust_scenarios.loc[robust_scenarios['鲁棒标准差'].idxmin()]

                print("\n2. 鲁棒性分析:")
                print(f"   最佳平均评分: {best_robust_mean['鲁棒平均评分']:.3f} ({best_robust_mean['场景']})")
                print(f"   最佳鲁棒性指数: {best_robust_index['鲁棒性指数']:.3f} ({best_robust_index['场景']})")
                print(f"   最稳定配置: {most_stable['场景']} (标准差: {most_stable['鲁棒标准差']:.3f})")

        # 综合推荐
        print("\n3. 综合推荐:")

        # 找出平衡性能与鲁棒性的配置
        balanced_candidates = results_df[
            (results_df['网损减少(%)'] > 0) &
            (results_df['电压提升(mV)'] > 0)
            ].copy()

        if not balanced_candidates.empty:
            if '鲁棒平均评分' in balanced_candidates.columns:
                # 如果有鲁棒性数据，使用综合评分
                balanced_candidates['综合评分'] = (
                        balanced_candidates['网损减少(%)'] * 0.3 +
                        balanced_candidates['电压提升(mV)'] * 0.3 +
                        balanced_candidates['鲁棒平均评分'] * 0.4
                )
            else:
                # 如果没有鲁棒性数据，只使用性能指标
                balanced_candidates['综合评分'] = (
                        balanced_candidates['网损减少(%)'] * 0.5 +
                        balanced_candidates['电压提升(mV)'] * 0.5
                )

            best_overall = balanced_candidates.loc[balanced_candidates['综合评分'].idxmax()]
            print(f"   推荐配置: {best_overall['场景']}")
            print(f"   - 网损减少: {best_overall['网损减少(%)']:.1f}%")
            print(f"   - 电压提升: {best_overall['电压提升(mV)']:.1f} mV")
            if '鲁棒平均评分' in best_overall:
                print(f"   - 鲁棒评分: {best_overall['鲁棒平均评分']:.3f}")

        print("\n4. 一般规律总结:")
        print("   - 靠近负载中心的DG配置通常效果更好")
        print("   - 多个小容量DG通常优于单个大容量DG")
        print("   - 考虑不确定性的鲁棒配置在波动环境下表现更稳定")
        print("   - 优化算法找到的配置通常综合考虑了性能和鲁棒性")

    def plot_comprehensive_analysis(self):
        # 创建画布
        fig = plt.figure(figsize=(20, 16))

        # 使用GridSpec创建布局
        gs = GridSpec(3, 3, figure=fig)

        # 1. 网损对比 (左上)
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_losses_comparison(ax1)

        # 2. 电压质量对比 (中上)
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_voltage_comparison(ax2)

        # 3. 改善效果雷达图 (右上)
        ax3 = fig.add_subplot(gs[0, 2], projection='polar')
        self._plot_radar_chart(ax3)

        # 4. 电压分布对比 (中左)
        ax4 = fig.add_subplot(gs[1, :])
        self._plot_voltage_profiles(ax4)

        # 5. DG配置信息 (中右)
        ax5 = fig.add_subplot(gs[2, 0])
        self._plot_dg_configurations(ax5)

        # 6. 性能指标热力图 (下中)
        ax6 = fig.add_subplot(gs[2, 1])
        self._plot_performance_heatmap(ax6)

        # 7. 改善效果条形图 (下右)
        ax7 = fig.add_subplot(gs[2, 2])
        self._plot_improvement_barchart(ax7)

        plt.tight_layout()
        plt.savefig('enhanced_scenario_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 额外绘制一个单独的DG容量与效果关系图
        self._plot_capacity_vs_effectiveness()

    def plot_robustness_analysis(self):
        # 筛选有鲁棒性分析的场景
        robust_scenarios = {name: result for name, result in self.scenario_results.items()
                            if result['robust_analysis'] is not None}

        if not robust_scenarios:
            print("没有鲁棒性分析数据可绘制")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('分布式电源配置鲁棒性分析', fontsize=16, fontweight='bold')

        # 1. 鲁棒性评分对比
        scenarios = list(robust_scenarios.keys())
        mean_scores = [result['robust_analysis']['mean_score'] for result in robust_scenarios.values()]
        std_scores = [result['robust_analysis']['std_score'] for result in robust_scenarios.values()]

        bars = ax1.bar(scenarios, mean_scores, yerr=std_scores, capsize=5,
                       color='lightblue', edgecolor='navy', alpha=0.8)
        ax1.set_title('各场景鲁棒性评分对比')
        ax1.set_ylabel('平均综合评分')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, mean_score in zip(bars, mean_scores):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{mean_score:.3f}', ha='center', va='bottom', fontweight='bold')

        # 2. 鲁棒性指数对比
        robustness_indices = [result['robust_analysis']['robustness_index'] for result in robust_scenarios.values()]

        bars2 = ax2.bar(scenarios, robustness_indices, color='lightgreen', edgecolor='darkgreen', alpha=0.8)
        ax2.set_title('鲁棒性指数对比')
        ax2.set_ylabel('鲁棒性指数')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, index in zip(bars2, robustness_indices):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{index:.2f}', ha='center', va='bottom', fontweight='bold')

        # 3. 最坏情况分析
        min_scores = [result['robust_analysis']['min_score'] for result in robust_scenarios.values()]

        bars3 = ax3.bar(scenarios, min_scores, color='lightcoral', edgecolor='darkred', alpha=0.8)
        ax3.set_title('最坏情况评分对比')
        ax3.set_ylabel('最坏情况评分')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, min_score in zip(bars3, min_scores):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{min_score:.3f}', ha='center', va='bottom', fontweight='bold')

        # 4. 场景波动性分析
        scenario_data = []
        scenario_labels = []
        for scenario_name, result in robust_scenarios.items():
            detailed_results = result['robust_analysis']['detailed_results']
            scores = [detail['score'] for detail in detailed_results.values()]
            scenario_data.append(scores)
            scenario_labels.append(scenario_name)

        ax4.boxplot(scenario_data, labels=scenario_labels)
        ax4.set_title('各场景评分分布（箱型图）')
        ax4.set_ylabel('综合评分')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('robustness_analysis_comprehensive.png', dpi=300, bbox_inches='tight')
        plt.show()

    def _plot_losses_comparison(self, ax):
        scenarios = list(self.scenario_results.keys())
        losses = [result['metrics']['losses'] for result in self.scenario_results.values()
                  if result['metrics'] is not None]

        colors = plt.cm.viridis(np.linspace(0, 1, len(scenarios)))
        bars = ax.bar(scenarios, losses, color=colors, edgecolor='black', alpha=0.8)
        ax.set_title('各场景网损对比', fontsize=14, fontweight='bold')
        ax.set_ylabel('网损 (MW)')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, losses):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    def _plot_voltage_comparison(self, ax):
        scenarios = list(self.scenario_results.keys())
        min_voltages = [result['metrics']['min_voltage'] for result in self.scenario_results.values()
                        if result['metrics'] is not None]

        colors = ['red' if v < 0.95 else 'green' for v in min_voltages]
        bars = ax.bar(scenarios, min_voltages, color=colors, edgecolor='black', alpha=0.8)
        ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='电压下限')
        ax.set_title('各场景最低电压对比', fontsize=14, fontweight='bold')
        ax.set_ylabel('最低电压 (p.u.)')
        ax.tick_params(axis='x', rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, min_voltages):
            color = 'white' if value < 0.95 else 'black'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{value:.3f}', ha='center', va='bottom',
                    fontweight='bold', color=color)

    def _plot_radar_chart(self, ax):
        """绘制性能雷达图"""
        # 选择几个关键场景进行雷达图展示
        key_scenarios = ["基础情况", "负荷增长10%", "链接最多DG", "PSO优化配置"]

        # 归一化指标：网损减少、电压提升、电压偏差改善
        categories = ['网损改善', '电压提升', '稳定性']

        # 计算每个场景的雷达图数据
        base_metrics = self.scenario_results["基础情况"]['metrics']

        values = {}
        for scenario in key_scenarios:
            if scenario in self.scenario_results:
                metrics = self.scenario_results[scenario]['metrics']
                if metrics is not None:
                    # 网损改善 (归一化到0-1)
                    loss_improve = max(0, (base_metrics['losses'] - metrics['losses']) / base_metrics['losses']) if \
                        base_metrics['losses'] > 0 else 0
                    # 电压提升 (归一化到0-1)
                    voltage_improve = max(0, (metrics['min_voltage'] - base_metrics['min_voltage']) / 0.1)
                    # 稳定性改善 (电压偏差减少)
                    stability_improve = max(0, (base_metrics['voltage_deviation'] - metrics['voltage_deviation']) /
                                            base_metrics['voltage_deviation']) if base_metrics[
                                                                                      'voltage_deviation'] > 0 else 0

                    values[scenario] = [loss_improve, voltage_improve, stability_improve]

        # 绘制雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形

        colors = ['red', 'blue', 'green', 'orange']
        for i, (scenario, scenario_values) in enumerate(values.items()):
            values_plot = scenario_values + scenario_values[:1]  # 闭合图形
            ax.plot(angles, values_plot, 'o-', linewidth=2, label=scenario, color=colors[i])
            ax.fill(angles, values_plot, alpha=0.1, color=colors[i])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
        ax.set_title('关键场景性能雷达图', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.2, 1))
        ax.grid(True)

    def _plot_voltage_profiles(self, ax):
        """绘制电压分布对比图"""
        for scenario_name, result in self.scenario_results.items():
            if result['metrics'] is not None:
                ax.plot(range(len(result['voltage_profile'])), result['voltage_profile'],
                        label=scenario_name, linewidth=2, marker='o', markersize=4)

        ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='电压下限')
        ax.axhline(y=1.05, color='purple', linestyle='--', linewidth=2, label='电压上限')
        ax.set_title('各场景电压分布对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('总线编号')
        ax.set_ylabel('电压 (p.u.)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(len(self.dn.buses)))

    def _plot_dg_configurations(self, ax):
        """绘制DG配置信息图"""
        ax.axis('off')
        ax.set_title('各场景DG配置详情', fontsize=14, fontweight='bold', pad=20)

        config_text = ""
        for scenario_name, result in self.scenario_results.items():
            config_text += f"{scenario_name}:\n"
            if result['dg_configs']:
                for i, (loc, cap) in enumerate(result['dg_configs']):
                    config_text += f"  DG{i + 1}: 总线{loc}, {cap}MW\n"
            else:
                config_text += "  无DG\n"
            config_text += f"  总容量: {result['metrics']['total_dg_capacity']:.2f}MW\n"
            config_text += f"  负荷增长: {result['load_growth_rate'] * 100}%\n\n"

        ax.text(0.1, 0.95, config_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    def _plot_performance_heatmap(self, ax):
        """绘制性能指标热力图"""
        # 准备数据
        scenarios = list(self.scenario_results.keys())
        metrics_list = ['网损(MW)', '最低电压(p.u.)', '电压偏差(p.u.)', 'DG容量(MW)']

        data = []
        for scenario in scenarios:
            metrics = self.scenario_results[scenario]['metrics']
            if metrics is not None:
                data.append([
                    metrics['losses'],
                    metrics['min_voltage'],
                    metrics['voltage_deviation'],
                    metrics['total_dg_capacity']
                ])

        # 归一化数据用于热力图
        data_array = np.array(data)
        data_normalized = (data_array - data_array.min(axis=0)) / (data_array.max(axis=0) - data_array.min(axis=0))

        # 绘制热力图
        im = ax.imshow(data_normalized.T, cmap='YlOrRd', aspect='auto')

        # 设置标签
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios, rotation=45, ha='right')
        ax.set_yticks(range(len(metrics_list)))
        ax.set_yticklabels(metrics_list)

        # 添加数值标注
        for i in range(len(metrics_list)):
            for j in range(len(scenarios)):
                text = ax.text(j, i, f'{data_array[j, i]:.3f}',
                               ha="center", va="center", color="black", fontsize=8)

        ax.set_title('各场景性能指标热力图', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax, label='归一化值')

    def _plot_improvement_barchart(self, ax):
        """绘制改善效果条形图"""
        base_metrics = self.scenario_results["基础情况"]['metrics']
        scenarios = []
        loss_improvements = []
        voltage_improvements = []

        for scenario_name, result in self.scenario_results.items():
            if scenario_name == "基础情况":
                continue

            metrics = result['metrics']
            if metrics is not None:
                loss_improvement = ((base_metrics['losses'] - metrics['losses']) / base_metrics['losses'] * 100) if \
                    base_metrics['losses'] > 0 else 0
                voltage_improvement = (metrics['min_voltage'] - base_metrics['min_voltage']) * 1000

                scenarios.append(scenario_name)
                loss_improvements.append(loss_improvement)
                voltage_improvements.append(voltage_improvement)

        x = np.arange(len(scenarios))
        width = 0.35

        bars1 = ax.bar(x - width / 2, loss_improvements, width, label='网损减少(%)', color='skyblue')
        bars2 = ax.bar(x + width / 2, voltage_improvements, width, label='电压提升(mV)', color='lightgreen')

        ax.set_xlabel('场景')
        ax.set_ylabel('改善效果')
        ax.set_title('相对于基础情况的改善效果', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height + (1 if height >= 0 else -5),
                        f'{height:.1f}', ha='center', va='bottom' if height >= 0 else 'top',
                        fontweight='bold')

    def _plot_capacity_vs_effectiveness(self):
        """绘制DG容量与效果关系图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        base_metrics = self.scenario_results["基础情况"]['metrics']
        capacities = []
        loss_reductions = []
        voltage_improvements = []
        scenarios = []

        for scenario_name, result in self.scenario_results.items():
            if scenario_name == "基础情况":
                continue

            metrics = result['metrics']
            if metrics is not None:
                capacity = metrics['total_dg_capacity']
                loss_reduction = ((base_metrics['losses'] - metrics['losses']) / base_metrics['losses'] * 100) if \
                    base_metrics['losses'] > 0 else 0
                voltage_improvement = (metrics['min_voltage'] - base_metrics['min_voltage']) * 1000

                capacities.append(capacity)
                loss_reductions.append(loss_reduction)
                voltage_improvements.append(voltage_improvement)
                scenarios.append(scenario_name)

        # 容量 vs 网损减少
        colors = plt.cm.viridis(np.linspace(0, 1, len(scenarios)))
        scatter1 = ax1.scatter(capacities, loss_reductions, c=colors, s=100, alpha=0.7)
        ax1.set_xlabel('DG总容量 (MW)')
        ax1.set_ylabel('网损减少 (%)')
        ax1.set_title('DG容量与网损减少关系', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # 添加场景标签
        for i, scenario in enumerate(scenarios):
            ax1.annotate(scenario, (capacities[i], loss_reductions[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        # 容量 vs 电压提升
        scatter2 = ax2.scatter(capacities, voltage_improvements, c=colors, s=100, alpha=0.7)
        ax2.set_xlabel('DG总容量 (MW)')
        ax2.set_ylabel('电压提升 (mV)')
        ax2.set_title('DG容量与电压提升关系', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # 添加场景标签
        for i, scenario in enumerate(scenarios):
            ax2.annotate(scenario, (capacities[i], voltage_improvements[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        plt.tight_layout()
        plt.savefig('enhanced_capacity_effectiveness_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()


# 使用示例
def main():
    """主函数"""
    from build_model import RadialDistributionNetwork

    print("开始增强场景对比分析...")

    # 创建配电网
    network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 创建增强分析器
    analyzer = EnhancedScenarioAnalyzer(network)

    # 运行增强对比分析
    analyzer.run_comprehensive_analysis()


if __name__ == "__main__":
    main()
