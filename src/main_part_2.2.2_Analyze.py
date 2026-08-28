"""
批量DG接入影响分析程序 - 修复中文显示和浮点数精度问题
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from build_model import RadialDistributionNetwork
import warnings

warnings.filterwarnings('ignore')

# 修复中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


class DGBatchAnalyzer:
    def __init__(self, network):
        """
        初始化批量分析器
        network: 配电网对象
        """
        self.network = network
        self.results_df = pd.DataFrame()

    def run_batch_analysis(self, bus_range=None, capacity_range=None):
        """
        运行批量分析
        bus_range: 总线范围，默认1-9
        capacity_range: 容量范围(MW)，默认0.1-2.0
        """
        print("Starting batch DG impact analysis...")

        # 设置默认范围
        if bus_range is None:
            bus_range = range(1, 10)  # 总线1-9
        if capacity_range is None:
            # 修复浮点数精度问题：使用整数步长避免浮点误差
            capacity_range = np.round(np.arange(0.1, 2.05, 0.1), 1)  # 0.1-2.0MW，步长0.1

        print(f"Scan range: Bus {list(bus_range)}, Capacity {capacity_range.min():.1f}-{capacity_range.max():.1f} MW")

        results = []
        total_scenarios = len(bus_range) * len(capacity_range)
        current_scenario = 0

        # 获取基础情况（无DG）
        print("\nGetting base case...")
        self.network.clear_dg_units()
        base_results = self.network.run_power_flow()
        base_metrics = self._calculate_metrics(base_results)

        # 批量扫描
        for bus_idx in bus_range:
            for capacity in capacity_range:
                current_scenario += 1
                print(f"Progress: {current_scenario}/{total_scenarios} - Bus {bus_idx}, Capacity {capacity:.1f}MW",
                      end="\r")

                # 重置网络
                self.network.clear_dg_units()

                try:
                    # 添加DG
                    self.network.add_distributed_generator(bus_idx, capacity)

                    # 运行潮流计算
                    results_dg = self.network.run_power_flow()

                    if results_dg['success'] and results_dg['converged']:
                        metrics = self._calculate_metrics(results_dg)

                        # 计算改善效果
                        loss_reduction = ((base_metrics['losses'] - metrics['losses']) /
                                          base_metrics['losses'] * 100) if base_metrics['losses'] > 0 else 0
                        voltage_improvement = (metrics['min_voltage'] - base_metrics['min_voltage']) * 1000

                        result = {
                            'bus_location': bus_idx,
                            'dg_capacity': capacity,
                            'losses': metrics['losses'],
                            'min_voltage': metrics['min_voltage'],
                            'max_voltage': metrics['max_voltage'],
                            'voltage_deviation': metrics['voltage_deviation'],
                            'loss_reduction_pct': loss_reduction,
                            'voltage_improvement_mv': voltage_improvement,
                            'converged': True
                        }
                    else:
                        result = {
                            'bus_location': bus_idx,
                            'dg_capacity': capacity,
                            'losses': np.nan,
                            'min_voltage': np.nan,
                            'max_voltage': np.nan,
                            'voltage_deviation': np.nan,
                            'loss_reduction_pct': np.nan,
                            'voltage_improvement_mv': np.nan,
                            'converged': False
                        }

                except Exception as e:
                    result = {
                        'bus_location': bus_idx,
                        'dg_capacity': capacity,
                        'losses': np.nan,
                        'min_voltage': np.nan,
                        'max_voltage': np.nan,
                        'voltage_deviation': np.nan,
                        'loss_reduction_pct': np.nan,
                        'voltage_improvement_mv': np.nan,
                        'converged': False,
                        'error': str(e)
                    }

                results.append(result)

        # 创建结果DataFrame
        self.results_df = pd.DataFrame(results)
        self.base_metrics = base_metrics

        print(f"\nBatch analysis completed! Total {len(self.results_df)} scenarios analyzed")
        print(f"Valid scenarios: {self.results_df['converged'].sum()}")

        return self.results_df

    def _calculate_metrics(self, results):
        """计算性能指标"""
        if not results['success'] or not results['converged']:
            return {
                'losses': np.nan,
                'min_voltage': np.nan,
                'max_voltage': np.nan,
                'voltage_deviation': np.nan
            }

        voltage_profile = results['voltage_profile']
        return {
            'losses': results['line_losses'],
            'min_voltage': voltage_profile.min(),
            'max_voltage': voltage_profile.max(),
            'voltage_deviation': voltage_profile.max() - voltage_profile.min()
        }

    def analyze_impact_patterns(self):
        """分析影响规律"""
        if self.results_df.empty:
            print("Please run batch analysis first!")
            return

        valid_results = self.results_df[self.results_df['converged']].copy()

        print("\n" + "=" * 80)
        print("DG Access Impact Pattern Analysis")
        print("=" * 80)

        # 1. 最佳配置分析
        best_loss_reduction = valid_results.loc[valid_results['loss_reduction_pct'].idxmax()]
        best_voltage_improvement = valid_results.loc[valid_results['voltage_improvement_mv'].idxmax()]

        print("\n1. Optimal Configuration Analysis:")
        print(f"  Best Loss Reduction: {best_loss_reduction['loss_reduction_pct']:.1f}% "
              f"(Bus {best_loss_reduction['bus_location']}, {best_loss_reduction['dg_capacity']:.1f}MW)")
        print(f"  Best Voltage Improvement: {best_voltage_improvement['voltage_improvement_mv']:.1f} mV "
              f"(Bus {best_voltage_improvement['bus_location']}, {best_voltage_improvement['dg_capacity']:.1f}MW)")

        # 2. 位置影响分析
        print("\n2. Location Impact Analysis:")
        position_analysis = valid_results.groupby('bus_location').agg({
            'loss_reduction_pct': 'max',
            'voltage_improvement_mv': 'max',
            'min_voltage': 'max'
        }).round(3)

        print("Best Effects by Bus:")
        print(position_analysis)

        # 3. 容量影响分析
        print("\n3. Capacity Impact Analysis:")
        capacity_analysis = valid_results.groupby('dg_capacity').agg({
            'loss_reduction_pct': 'mean',
            'voltage_improvement_mv': 'mean'
        }).round(3)

        print("Average Effects by Capacity:")
        print(capacity_analysis.head(10))  # 只显示前10个容量

        # 4. 规律总结
        self._draw_conclusions(valid_results)

        return valid_results

    def _draw_conclusions(self, valid_results):
        """得出分析结论"""
        print("\n4. Impact Pattern Summary:")

        # 按位置分组分析
        position_stats = valid_results.groupby('bus_location').agg({
            'loss_reduction_pct': ['max', 'mean'],
            'voltage_improvement_mv': ['max', 'mean']
        }).round(2)

        # 找出效果最好的位置
        best_position_loss = position_stats[('loss_reduction_pct', 'mean')].idxmax()
        best_position_voltage = position_stats[('voltage_improvement_mv', 'mean')].idxmax()

        print(f"  - Best Location for Loss Reduction: Bus {best_position_loss}")
        print(f"  - Best Location for Voltage Improvement: Bus {best_position_voltage}")

        # 容量影响规律
        capacity_corr = valid_results[['dg_capacity', 'loss_reduction_pct', 'voltage_improvement_mv']].corr()
        capacity_effect = capacity_corr.loc['dg_capacity', ['loss_reduction_pct', 'voltage_improvement_mv']]

        print(f"  - Correlation between Capacity and Loss Reduction: {capacity_effect['loss_reduction_pct']:.3f}")
        print(
            f"  - Correlation between Capacity and Voltage Improvement: {capacity_effect['voltage_improvement_mv']:.3f}")

        # 一般规律
        print("\n5. General Patterns:")
        print("  - DG near load centers usually has better effects")
        print("  - Appropriate capacity can improve both loss and voltage")
        print("  - Excessive capacity may cause voltage violations or reduced effects")
        print("  - Different locations have different sensitivity to capacity")

    def plot_analysis_results(self):
        """绘制分析结果图表"""
        if self.results_df.empty:
            print("Please run batch analysis first!")
            return

        valid_results = self.results_df[self.results_df['converged']].copy()

        # 修复浮点数精度问题：对容量进行四舍五入
        valid_results['dg_capacity'] = valid_results['dg_capacity'].round(1)

        # 创建图表
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Impact Analysis of DG Access on Distribution Network Operation Characteristics',
                     fontsize=16, fontweight='bold')

        # 1. 网损减少热力图
        self._plot_heatmap(valid_results, 'loss_reduction_pct',
                           'Loss Reduction Percentage (%)', axes[0, 0])

        # 2. 电压改善热力图
        self._plot_heatmap(valid_results, 'voltage_improvement_mv',
                           'Voltage Improvement (mV)', axes[0, 1])

        # 3. 最低电压热力图
        self._plot_heatmap(valid_results, 'min_voltage',
                           'Minimum Voltage (p.u.)', axes[0, 2])

        # 4. 位置影响分析
        self._plot_position_impact(valid_results, axes[1, 0])

        # 5. 容量影响分析
        self._plot_capacity_impact(valid_results, axes[1, 1])

        # 6. 最佳配置展示
        self._plot_best_configurations(valid_results, axes[1, 2])

        plt.tight_layout()
        plt.savefig('dg_batch_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def _plot_heatmap(self, data, metric, title, ax):
        """绘制热力图"""
        # 修复浮点数精度问题：确保容量值整齐
        data_clean = data.copy()
        data_clean['dg_capacity'] = data_clean['dg_capacity'].round(1)

        pivot_data = data_clean.pivot_table(
            index='bus_location',
            columns='dg_capacity',
            values=metric,
            aggfunc='mean'
        )

        # 修复热力图标签显示
        sns.heatmap(pivot_data, annot=False, cmap='viridis', ax=ax,
                    cbar_kws={'label': title},
                    xticklabels=[f"{x:.1f}" for x in pivot_data.columns])
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('DG Capacity (MW)')
        ax.set_ylabel('Bus Location')

    def _plot_position_impact(self, data, ax):
        """绘制位置影响分析"""
        position_impact = data.groupby('bus_location').agg({
            'loss_reduction_pct': 'max',
            'voltage_improvement_mv': 'max'
        })

        x = position_impact.index
        width = 0.35

        ax.bar(x - width / 2, position_impact['loss_reduction_pct'], width,
               label='Max Loss Reduction (%)', alpha=0.8, color='skyblue')
        ax.bar(x + width / 2, position_impact['voltage_improvement_mv'], width,
               label='Max Voltage Improvement (mV)', alpha=0.8, color='lightgreen')

        ax.set_xlabel('Bus Location')
        ax.set_ylabel('Improvement')
        ax.set_title('Maximum Improvement by Bus Location')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 设置x轴刻度为整数
        ax.set_xticks(x)
        ax.set_xticklabels([f'Bus {i}' for i in x])

    def _plot_capacity_impact(self, data, ax):
        """绘制容量影响分析"""
        # 修复浮点数精度问题：对容量分组时进行四舍五入
        data_clean = data.copy()
        data_clean['dg_capacity'] = data_clean['dg_capacity'].round(1)

        capacity_impact = data_clean.groupby('dg_capacity').agg({
            'loss_reduction_pct': 'mean',
            'voltage_improvement_mv': 'mean'
        })

        # 修复浮点数显示：确保x轴标签整齐
        x_values = capacity_impact.index
        ax.plot(x_values, capacity_impact['loss_reduction_pct'],
                'o-', linewidth=2, label='Average Loss Reduction (%)', markersize=4)
        ax.plot(x_values, capacity_impact['voltage_improvement_mv'],
                's-', linewidth=2, label='Average Voltage Improvement (mV)', markersize=4)

        ax.set_xlabel('DG Capacity (MW)')
        ax.set_ylabel('Average Improvement')
        ax.set_title('Average Improvement by DG Capacity')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 设置x轴刻度为整齐的数值
        ax.set_xticks(x_values[::2])  # 每隔一个显示一个标签

    def _plot_best_configurations(self, data, ax):
        """绘制最佳配置"""
        best_loss = data.nlargest(5, 'loss_reduction_pct')
        best_voltage = data.nlargest(5, 'voltage_improvement_mv')

        ax.axis('off')
        ax.set_title('Top 5 Configurations', fontweight='bold')

        text_content = "Best Loss Reduction:\n"
        for i, (_, row) in enumerate(best_loss.iterrows()):
            text_content += f"{i + 1}. Bus {row['bus_location']}, {row['dg_capacity']:.1f}MW: {row['loss_reduction_pct']:.1f}%\n"

        text_content += "\nBest Voltage Improvement:\n"
        for i, (_, row) in enumerate(best_voltage.iterrows()):
            text_content += f"{i + 1}. Bus {row['bus_location']}, {row['dg_capacity']:.1f}MW: {row['voltage_improvement_mv']:.1f} mV\n"

        ax.text(0.1, 0.9, text_content, transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    def save_detailed_results(self, filename='dg_batch_analysis_detailed.csv'):
        """保存详细结果到CSV文件"""
        if not self.results_df.empty:
            # 修复浮点数精度问题：保存前对容量进行四舍五入
            results_to_save = self.results_df.copy()
            results_to_save['dg_capacity'] = results_to_save['dg_capacity'].round(1)

            results_to_save.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"\nDetailed results saved to: {filename}")

            # 同时保存有效结果的统计摘要
            valid_results = results_to_save[results_to_save['converged']].copy()
            summary_stats = valid_results.describe()
            summary_stats.to_csv('dg_analysis_summary.csv', encoding='utf-8-sig')
            print(f"Statistical summary saved to: dg_analysis_summary.csv")


def main():
    """主函数"""
    print("DG Access Impact Batch Analysis Program")
    print("=" * 50)

    # 创建配电网
    print("Creating 10-node radial distribution network...")
    network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 创建批量分析器
    analyzer = DGBatchAnalyzer(network)

    # 定义扫描范围 - 使用修复后的浮点数范围
    bus_range = range(1, 10)  # 总线1-9
    capacity_range = np.round(np.arange(0.1, 2.05, 0.1), 1)  # 0.1-2.0MW，修复浮点误差

    print(f"Capacity range: {capacity_range}")

    # 运行批量分析
    results = analyzer.run_batch_analysis(bus_range, capacity_range)

    # 分析影响规律
    valid_results = analyzer.analyze_impact_patterns()

    # 绘制结果图表
    analyzer.plot_analysis_results()

    # 保存详细结果
    analyzer.save_detailed_results()

    print("\nBatch analysis completed!")
    print("Generated:")
    print("  - Impact pattern analysis report")
    print("  - Multiple visualization charts")
    print("  - Detailed data files")


if __name__ == "__main__":
    main()
