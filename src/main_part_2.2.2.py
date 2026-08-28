"""
part2_main_analysis.py
主函数 - DG接入影响分析
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from build_model import RadialDistributionNetwork

class DGImpactAnalyzer:
    def __init__(self, network):
        self.network = network
        self.analysis_results = []
    
    def analyze_dg_impact(self, dg_capacity, dg_location):
        """
        分析特定DG配置的影响
        dg_capacity: DG容量 (MW)
        dg_location: DG位置 (总线索引)
        """
        # 清除现有DG
        self.network.clear_dg_units()
        
        # 添加指定DG
        try:
            self.network.add_distributed_generator(dg_location, dg_capacity)
        except Exception as e:
            print(f"添加DG失败: {e}")
            return None
        
        # 运行潮流计算
        results = self.network.run_power_flow()
        
        if not results['success'] or not results['converged']:
            print("潮流计算不收敛！")
            return None
        
        # 计算性能指标
        voltage_profile = results['voltage_profile']
        min_voltage = voltage_profile.min()
        max_voltage = voltage_profile.max()
        avg_voltage = voltage_profile.mean()
        voltage_deviation = max_voltage - min_voltage
        
        losses = results['line_losses']
        
        # 存储结果
        result = {
            'dg_capacity': dg_capacity,
            'dg_location': dg_location,
            'losses': losses,
            'min_voltage': min_voltage,
            'max_voltage': max_voltage,
            'avg_voltage': avg_voltage,
            'voltage_deviation': voltage_deviation,
            'voltage_profile': voltage_profile.copy(),
            'grid_power': results['grid_power']
        }
        
        self.analysis_results.append(result)
        return result
    
    def compare_with_base_case(self, base_case):
        """与基础情况比较"""
        comparison_results = []
        
        for result in self.analysis_results:
            # 确保基础情况有losses数据
            base_losses = base_case.get('losses', 0)
            base_min_voltage = base_case.get('min_voltage', 1.0)
            
            loss_reduction = 0
            if base_losses > 0:
                loss_reduction = ((base_losses - result['losses']) / base_losses * 100)
            
            voltage_improvement = (result['min_voltage'] - base_min_voltage) * 1000
            
            comparison = {
                'scenario': f"DG {result['dg_capacity']}MW at Bus {result['dg_location']}",
                'losses_mw': result['losses'],
                'loss_reduction_pct': loss_reduction,
                'min_voltage': result['min_voltage'],
                'voltage_improvement_mv': voltage_improvement,
                'voltage_deviation': result['voltage_deviation']
            }
            
            comparison_results.append(comparison)
        
        return pd.DataFrame(comparison_results)
    
    def plot_voltage_comparison(self, base_case):
        """绘制电压比较图"""
        plt.figure(figsize=(12, 8))
        
        # 绘制基础情况
        base_voltage = base_case.get('voltage_profile', np.zeros(self.network.n_buses))
        plt.plot(range(len(base_voltage)), base_voltage, 
                label='Base Case (No DG)', linewidth=3, color='black', marker='o')
        
        # 绘制各DG配置情况
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, result in enumerate(self.analysis_results):
            if i < len(colors):
                plt.plot(range(len(result['voltage_profile'])), result['voltage_profile'], 
                        label=f"DG {result['dg_capacity']}MW at Bus {result['dg_location']}",
                        linewidth=2, marker='s', color=colors[i])
        
        plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='lowlim_voltage (0.95 p.u.)')
        plt.axhline(y=1.05, color='purple', linestyle='--', alpha=0.7, label='Highlim_voltage (1.05 p.u.)')
        
        plt.xlabel('Bus Number', fontsize=12)
        plt.ylabel('voltage (p.u.)', fontsize=12)
        plt.title('Comparison of voltage distribution under different DG configurations', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xticks(range(self.network.n_buses))
        
        plt.tight_layout()
        plt.savefig('voltage_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_impact_analysis(self, comparison_df):
        """绘制影响分析图"""
        if comparison_df.empty:
            print("没有数据可绘制")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 网损减少百分比
        scenarios = comparison_df['scenario']
        loss_reduction = comparison_df['loss_reduction_pct']
        
        bars = ax1.bar(range(len(scenarios)), loss_reduction, color='skyblue', edgecolor='navy', alpha=0.8)
        ax1.set_xlabel('DG configuration scenario')
        ax1.set_ylabel('Percentage reduction in network loss (%)')
        ax1.set_title('The influence of DG on network loss', fontsize=12, fontweight='bold')
        ax1.set_xticks(range(len(scenarios)))
        ax1.set_xticklabels(scenarios, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, value in zip(bars, loss_reduction):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # 电压改善
        voltage_improvement = comparison_df['voltage_improvement_mv']
        
        bars2 = ax2.bar(range(len(scenarios)), voltage_improvement, color='lightgreen', edgecolor='darkgreen', alpha=0.8)
        ax2.set_xlabel('DG configuration scenario')
        ax2.set_ylabel('Minimum voltage improvement value (mV)')
        ax2.set_title('Improvement of voltage quality by DG', fontsize=12, fontweight='bold')
        ax2.set_xticks(range(len(scenarios)))
        ax2.set_xticklabels(scenarios, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, value in zip(bars2, voltage_improvement):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{value:.1f} mV', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('dg_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """主函数"""
    print("=" * 70)
    print("分布式电源(DG)接入对配电网运行特性的影响分析")
    print("=" * 70)
    
    # 创建10节点树干式配电网
    print("创建10节点树干式配电网模型...")
    network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )
    '''    
    # 显示网络拓扑
    network.plot_topology(show_plot=True)
    network.print_network_info()
    '''  
    # 获取基础情况（无DG）
    print("\n获取基础运行情况（无DG）...")
    network.clear_dg_units()
    base_case = network.run_power_flow()
    
    if base_case['success'] and base_case['converged']:
        print(f"基础网损: {base_case.get('losses', 0):.4f} MW")
        print(f"基础最低电压: {base_case.get('min_voltage', 0):.4f} p.u.")
        print(f"基础最高电压: {base_case.get('voltage_profile', np.zeros(10)).max():.4f} p.u.")
    else:
        print("基础潮流计算失败！")
        # 创建默认基础情况
        base_case = {
            'losses': 0.1,
            'min_voltage': 0.95,
            'voltage_profile': np.ones(10) * 0.98
        }
    
    # 用户选择DG配置
    analyzer = DGImpactAnalyzer(network)
    
    print("\n" + "=" * 50)
    print("请选择DG接入配置（输入0结束选择）")
    print("=" * 50)
    
    while True:
        try:
            print(f"\n当前可选择的总线范围: 1-{network.n_buses-1} (0为外部电网，不建议接入DG)")
            dg_location_input = input("请输入DG接入位置（总线编号，输入0结束）: ")
            dg_location = int(dg_location_input)
            
            if dg_location == 0:
                break
                
            if dg_location < 1 or dg_location >= network.n_buses:
                print(f"错误！总线编号必须在1-{network.n_buses-1}之间")
                continue
                
            dg_capacity_input = input("请输入DG容量（MW）: ")
            dg_capacity = float(dg_capacity_input)
            
            if dg_capacity <= 0:
                print("错误！DG容量必须大于0")
                continue
            
            # 分析该DG配置的影响
            print(f"\n分析DG配置: {dg_capacity}MW at Bus {dg_location}...")
            result = analyzer.analyze_dg_impact(dg_capacity, dg_location)
            
            if result:
                print(f"  网损: {result['losses']:.4f} MW")
                print(f"  最低电压: {result['min_voltage']:.4f} p.u.")
                print(f"  电压偏差: {result['voltage_deviation']:.4f} p.u.")
                print(f"  从电网吸收功率: {result['grid_power']:.3f} MW")
            else:
                print("  分析失败")
            
            continue_analysis = input("是否继续分析其他配置？(y/n): ").lower()
            if continue_analysis != 'y':
                break
                
        except ValueError:
            print("输入错误！请输入有效的数字。")
        except Exception as e:
            print(f"发生错误: {e}")
    
    # 显示比较结果
    if analyzer.analysis_results:
        print("\n" + "=" * 70)
        print("DG接入影响分析结果")
        print("=" * 70)
        
        # 生成比较表格
        comparison_df = analyzer.compare_with_base_case(base_case)
        print("\n性能比较:")
        print("-" * 80)
        print(comparison_df.to_string(index=False))
        
        # 绘制图表
        analyzer.plot_voltage_comparison(base_case)
        analyzer.plot_impact_analysis(comparison_df)
        
        # 输出分析结论
        print("\n" + "=" * 70)
        print("分析结论")
        print("=" * 70)
        
        if not comparison_df.empty:
            best_loss_reduction = comparison_df['loss_reduction_pct'].max()
            best_voltage_improvement = comparison_df['voltage_improvement_mv'].max()
            
            best_loss_scenario = comparison_df.loc[comparison_df['loss_reduction_pct'].idxmax()]
            best_voltage_scenario = comparison_df.loc[comparison_df['voltage_improvement_mv'].idxmax()]
            
            print(f"最佳网损减少: {best_loss_reduction:.1f}% ({best_loss_scenario['scenario']})")
            print(f"最佳电压改善: {best_voltage_improvement:.1f} mV ({best_voltage_scenario['scenario']})")
        
        # 一般规律总结
        print("\n一般规律总结:")
        print("1. DG接入通常能降低网损，改善电压质量")
        print("2. 合适位置的DG比大容量DG更重要")
        print("3. 靠近负载中心的DG通常效果更好")
        print("4. 过大的DG容量可能导致电压越限")
        
    else:
        print("未进行任何DG配置分析。")

if __name__ == "__main__":
    main()
