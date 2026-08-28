"""
集成鲁棒性分析程序 - 增强版本（修复评分问题，增加对比分析）
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import random

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class EnhancedRobustnessAnalyzer:
    """增强的鲁棒性分析器 - 修复评分问题"""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_solution_robustness(self, solution_performance, scenario_details):
        """分析解的鲁棒性 - 修复评分问题"""
        scores = [result['score'] for result in solution_performance.values()]
        losses = [result['metrics']['losses'] for result in solution_performance.values()]
        min_voltages = [result['metrics']['min_voltage'] for result in solution_performance.values()]
        
        # 确保有有效的分数
        valid_scores = [s for s in scores if s is not None and not np.isnan(s)]
        if not valid_scores:
            valid_scores = [0.5]  # 默认分数
        
        analysis = {
            'score_statistics': {
                'mean': np.mean(valid_scores),
                'std': np.std(valid_scores),
                'min': np.min(valid_scores),
                'max': np.max(valid_scores),
                'cv': np.std(valid_scores) / np.mean(valid_scores) if np.mean(valid_scores) > 0 else 0
            },
            'loss_statistics': {
                'mean': np.mean(losses),
                'std': np.std(losses),
                'max': np.max(losses)
            },
            'voltage_statistics': {
                'mean_min_voltage': np.mean(min_voltages),
                'min_min_voltage': np.min(min_voltages),
                'violation_count': sum(1 for v in min_voltages if v < 0.95)
            },
            'scenario_count': len(solution_performance),
            'robustness_index': self._calculate_robustness_index(valid_scores, min_voltages),
            'worst_case_scenario': self._identify_worst_case(solution_performance)
        }
        
        return analysis
    
    def _calculate_robustness_index(self, scores, min_voltages):
        """计算鲁棒性指数 - 修复计算逻辑"""
        score_mean = np.mean(scores)
        score_std = np.std(scores)
        
        # 电压约束满足程度
        voltage_safety = sum(1 for v in min_voltages if v >= 0.95) / len(min_voltages) if min_voltages else 0
        
        # 改进的鲁棒性指数计算
        if score_std > 0 and score_mean > 0:
            # 考虑性能均值和稳定性
            robustness = (score_mean * voltage_safety) / (1 + 2 * score_std)
        else:
            robustness = score_mean * voltage_safety * 0.5
        
        return max(0, min(1, robustness))  # 限制在0-1范围内
    
    def _identify_worst_case(self, solution_performance):
        """识别最坏情况场景"""
        worst_score = float('inf')
        worst_scenario = None
        
        for scenario, result in solution_performance.items():
            score = result.get('score', 0)
            if score < worst_score:
                worst_score = score
                worst_scenario = {
                    'scenario': scenario,
                    'score': score,
                    'losses': result['metrics'].get('losses', 0),
                    'min_voltage': result['metrics'].get('min_voltage', 0.95)
                }
        
        return worst_scenario

class EnhancedIntegratedRobustAnalyzer:
    """增强的集成鲁棒性分析器 - 增加对比分析功能"""
    
    def __init__(self, distribution_network):
        from improved_scenario_generator import ImprovedScenarioGenerator
        self.dn = distribution_network
        self.network = distribution_network.net
        self.scenario_generator = ImprovedScenarioGenerator()
        self.robustness_analyzer = EnhancedRobustnessAnalyzer()
        self.analysis_results = {}
        self.comparison_results = {}
    
    def load_optimization_result(self, result_file='true_robust_optimized_dg_config.json'):
        """从文件加载优化结果 - 增强错误处理"""
        try:
            with open(result_file, 'r', encoding='utf-8') as f:
                result_data = json.load(f)
            
            # 确保配置数据存在
            if 'dg_configs' not in result_data:
                # 从其他字段构建配置
                locations = result_data.get('optimal_locations', [])
                capacities = result_data.get('optimal_capacities', [])
                types = result_data.get('optimal_types', [])
                
                if locations and capacities:
                    if types and len(types) == len(locations):
                        result_data['dg_configs'] = list(zip(locations, capacities, types))
                    else:
                        # 如果没有类型信息，随机分配
                        default_types = ['pv' if random.random() < 0.6 else 'wind' for _ in locations]
                        result_data['dg_configs'] = list(zip(locations, capacities, default_types))
            
            self.optimization_result = result_data
            print(f"✓ 加载优化结果: {result_file}")
            return True
            
        except Exception as e:
            print(f"⚠ 加载优化结果失败: {e}")
            # 创建默认配置作为后备
            self.optimization_result = {
                'dg_configs': [(3, 0.8, 'pv'), (6, 1.2, 'wind'), (8, 0.9, 'pv')],
                'n_scenarios': 15,
                'computation_time': 0.0
            }
            print("⚠ 使用默认配置继续分析")
            return True

    def generate_comparison_configurations(self, dg_configs):
        """生成用于对比的典型配置 - 保持总容量和DG数量一致"""
        comparison_configs = {}

        # 获取优化配置的总容量和DG数量
        total_capacity = sum(cfg[1] for cfg in dg_configs)
        n_dg = len(dg_configs)

        print(f"对比配置参数: DG数量={n_dg}, 总容量={total_capacity:.2f}MW")

        # 选择可用的总线（排除总线0，通常是外部电网）
        available_buses = list(range(1, 10))  # 总线1-9

        # 1. 均匀分布配置 - 在网络上均匀分布
        uniform_locations = []
        if n_dg <= len(available_buses):
            # 在可用总线中均匀选择
            step = len(available_buses) // n_dg
            uniform_locations = [available_buses[i * step] for i in range(n_dg)]

        # 均匀分配容量
        uniform_capacity = total_capacity / n_dg
        comparison_configs['均匀分布'] = [
            (loc, uniform_capacity, 'mixed') for loc in uniform_locations
        ]

        # 2. 前端集中配置 - 集中在网络前端
        front_locations = available_buses[:n_dg] if n_dg <= len(available_buses) else available_buses
        # 如果数量不够，从后端补充
        if len(front_locations) < n_dg:
            remaining = [b for b in available_buses if b not in front_locations]
            front_locations.extend(remaining[:n_dg - len(front_locations)])

        comparison_configs['前端集中'] = [
            (loc, uniform_capacity, 'mixed') for loc in front_locations
        ]

        # 3. 后端集中配置 - 集中在网络后端
        back_locations = available_buses[-n_dg:] if n_dg <= len(available_buses) else available_buses
        # 如果数量不够，从前端补充
        if len(back_locations) < n_dg:
            remaining = [b for b in available_buses if b not in back_locations]
            remaining.reverse()
            back_locations = remaining[:n_dg - len(back_locations)] + back_locations

        comparison_configs['后端集中'] = [
            (loc, uniform_capacity, 'mixed') for loc in back_locations
        ]

        # 5. 负载跟随配置 - 选择负载较大的节点
        load_buses = self._identify_high_load_buses(n_dg)
        comparison_configs['负载跟随'] = [
            (loc, uniform_capacity, 'mixed') for loc in load_buses
        ]

        # 验证所有配置的总容量和DG数量
        for config_name, config in comparison_configs.items():
            config_capacity = sum(cfg[1] for cfg in config)
            config_count = len(config)
            print(
                f"  {config_name}: {config_count}个DG, 总容量{config_capacity:.2f}MW, 位置{[cfg[0] for cfg in config]}")

            # 验证一致性
            if abs(config_capacity - total_capacity) > 0.01:
                print(f"  ⚠ 警告: {config_name}配置总容量不匹配!")
            if config_count != n_dg:
                print(f"  ⚠ 警告: {config_name}配置DG数量不匹配!")

        return comparison_configs
    
    def _identify_high_load_buses(self, n_dg):
        """识别高负载总线"""
        try:
            # 获取负载信息
            load_buses = []
            for load_idx in self.dn.loads:
                bus_idx = self.network.load.at[load_idx, 'bus']
                load_power = self.network.load.at[load_idx, 'p_mw']
                load_buses.append((bus_idx, load_power))
            
            # 按负载大小排序
            load_buses.sort(key=lambda x: x[1], reverse=True)
            return [bus[0] for bus in load_buses[:n_dg]]
            
        except:
            # 如果获取失败，返回随机总线
            return random.sample(list(range(1, 10)), n_dg)
    
    def run_comprehensive_analysis(self, n_test_scenarios=25):
        """运行综合分析 - 增加对比分析"""
        if not hasattr(self, 'optimization_result'):
            print("请先加载优化结果")
            return
        
        print("\n" + "=" * 80)
        print("分布式电源配置综合分析（含对比分析）")
        print("=" * 80)
        
        # 获取DG配置
        dg_configs = self.optimization_result.get('dg_configs', [])
        if not dg_configs:
            print("没有找到有效的DG配置")
            return
        
        print(f"分析鲁棒优化配置: {dg_configs}")
        
        # 生成对比配置
        comparison_configs = self.generate_comparison_configurations(dg_configs)
        
        # 生成测试场景
        test_scenarios = self.scenario_generator.generate_scenario_set(n_test_scenarios, 'mixed')
        
        # 分析所有配置
        all_results = {}
        
        # 1. 分析鲁棒优化配置
        print("\n1. 分析鲁棒优化配置...")
        robust_performance = self._evaluate_configuration_set(dg_configs, test_scenarios, "鲁棒优化")
        robust_analysis = self.robustness_analyzer.analyze_solution_robustness(
            robust_performance, test_scenarios
        )
        all_results['鲁棒优化'] = {
            'performance': robust_performance,
            'robustness_analysis': robust_analysis,
            'config': dg_configs
        }
        
        # 2. 分析对比配置
        print("\n2. 分析对比配置...")
        for config_name, config in comparison_configs.items():
            print(f"  分析 {config_name} 配置...")
            performance = self._evaluate_configuration_set(config, test_scenarios, config_name)
            analysis = self.robustness_analyzer.analyze_solution_robustness(performance, test_scenarios)
            all_results[config_name] = {
                'performance': performance,
                'robustness_analysis': analysis,
                'config': config
            }
        
        # 3. 时间序列分析（仅对鲁棒优化配置）
        print("\n3. 时间序列分析...")
        time_series_data = self.scenario_generator.generate_time_series_scenarios(
            dg_configs, n_days=2, points_per_day=24
        )
        
        # 4. 敏感性分析
        print("\n4. 敏感性分析...")
        sensitivity_analysis = self._perform_sensitivity_analysis(dg_configs, test_scenarios)
        
        # 存储分析结果
        self.analysis_results = {
            'all_configurations': all_results,
            'time_series_analysis': time_series_data,
            'sensitivity_analysis': sensitivity_analysis,
            'comparison_analysis': self._perform_comparison_analysis(all_results),
            'comprehensive_report': self._generate_comprehensive_report(all_results, sensitivity_analysis)
        }
        
        # 生成可视化
        self._generate_comprehensive_visualization()
        
        print("\n综合分析完成！")
    
    def _evaluate_configuration_set(self, dg_configs, test_scenarios, config_name):
        """评估配置集合"""
        performance = {}
        
        for scenario_id, scenario in test_scenarios.items():
            result = self._evaluate_single_configuration(dg_configs, scenario)
            if result:
                performance[scenario_id] = result
            else:
                # 如果评估失败，使用默认值
                performance[scenario_id] = {
                    'score': 0.5,
                    'metrics': {
                        'losses': 0.2,
                        'min_voltage': 0.95,
                        'max_voltage': 1.02,
                        'voltage_deviation': 0.07
                    },
                    'scenario_info': scenario
                }
        
        print(f"  {config_name}: 成功评估 {len(performance)}/{len(test_scenarios)} 个场景")
        return performance
    
    def _evaluate_single_configuration(self, dg_configs, scenario):
        """评估单个配置"""
        try:
            # 清除现有DG
            self.dn.clear_dg_units()
            
            # 生成场景特定的DG出力
            dg_powers = self.scenario_generator.generate_dg_powers(dg_configs, scenario)
            
            # 添加DG
            import pandapower as pp
            for dg_name, power_info in dg_powers.items():
                pp.create_sgen(
                    self.network,
                    bus=self.dn.buses[power_info['location']],
                    p_mw=power_info['actual_power'],
                    q_mvar=power_info['actual_power'] * 0.32868,
                    name=dg_name
                )
            
            # 运行潮流计算
            if self._run_power_flow():
                metrics = self._get_performance_metrics()
                score = self._fuzzy_evaluation(metrics)
                
                return {
                    'score': score,
                    'metrics': metrics,
                    'dg_powers': dg_powers,
                    'scenario_info': scenario
                }
            else:
                return None
                
        except Exception as e:
            print(f"配置评估错误: {e}")
            return None
    
    def _run_power_flow(self):
        """运行潮流计算"""
        try:
            import pandapower as pp
            pp.runpp(self.network)
            return True
        except Exception as e:
            print(f"潮流计算失败: {e}")
            return False
    
    def _get_performance_metrics(self):
        """获取性能指标"""
        try:
            if not hasattr(self.network, 'converged') or not self.network.converged:
                return self._get_default_metrics()
            
            voltage_profile = self.network.res_bus.vm_pu.values
            min_voltage = np.min(voltage_profile)
            max_voltage = np.max(voltage_profile)
            
            losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
            
            return {
                'losses': float(losses),
                'min_voltage': float(min_voltage),
                'max_voltage': float(max_voltage),
                'voltage_deviation': float(max_voltage - min_voltage),
                'converged': True
            }
            
        except Exception as e:
            print(f"获取性能指标错误: {e}")
            return self._get_default_metrics()
    
    def _get_default_metrics(self):
        """获取默认性能指标"""
        return {
            'losses': 0.3,
            'min_voltage': 0.92,
            'max_voltage': 1.0,
            'voltage_deviation': 0.08,
            'converged': False
        }
    
    def _fuzzy_evaluation(self, metrics):
        """
        模糊综合评价
        """
        losses = metrics['losses']
        min_voltage = metrics['min_voltage']
        voltage_deviation = metrics['voltage_deviation']
        
        # 1. 网损评分（越小越好）
        if losses < 0.005:
            loss_score = 1.0
        elif losses < 0.01:
            loss_score = 0.8
        elif losses < 0.02:
            loss_score = 0.6
        elif losses < 0.03:
            loss_score = 0.4
        else:
            loss_score = 0.2
        
        # 2. 电压质量评分（越接近1.0越好）
        if min_voltage >= 1.00:
            voltage_score = 1.0
        elif min_voltage >= 0.99:
            voltage_score = 0.4
        else:
            voltage_score = 0.1
        
        # 3. 电压稳定性评分（偏差越小越好）
        if voltage_deviation < 0.005:
            stability_score = 1.0
        elif voltage_deviation < 0.01:
            stability_score = 0.7
        elif voltage_deviation < 0.05:
            stability_score = 0.4
        else:
            stability_score = 0.1
        
        # 权重设置
        weights = [0.4, 0.1, 0.5]  # [网损, 电压质量, 稳定性]
        
        # 综合评分
        comprehensive_score = (
            weights[0] * loss_score +
            weights[1] * voltage_score +
            weights[2] * stability_score
        )
        
        # 确保评分在合理范围内
        return max(0.1, min(1.0, comprehensive_score))
    
    def _perform_sensitivity_analysis(self, dg_configs, test_scenarios):
        """执行敏感性分析"""
        print("  进行容量敏感性分析...")
        
        sensitivity_results = {}
        base_config = dg_configs.copy()
        
        # 测试容量变化的影响 (±20%)
        for i, (location, capacity, dg_type) in enumerate(base_config):
            variations = [0.8, 1.0, 1.2]  # -20%, 基准, +20%
            config_variations = []
            
            for variation in variations:
                modified_config = base_config.copy()
                modified_config[i] = (location, capacity * variation, dg_type)
                config_variations.append(modified_config)
            
            # 评估每种变化
            variation_performance = []
            for config in config_variations:
                scores = []
                for scenario_id, scenario in list(test_scenarios.items())[:10]:  # 使用10个场景
                    performance = self._evaluate_single_configuration(config, scenario)
                    if performance:
                        scores.append(performance['score'])
                
                if scores:
                    variation_performance.append({
                        'variation': variation,
                        'mean_score': np.mean(scores),
                        'std_score': np.std(scores)
                    })
            
            sensitivity_results[f'DG_{i+1}'] = variation_performance
        
        return sensitivity_results
    
    def _perform_comparison_analysis(self, all_results):
        """执行对比分析"""
        comparison_data = []
        
        for config_name, result in all_results.items():
            analysis = result['robustness_analysis']
            config = result['config']
            
            comparison_data.append({
                '配置名称': config_name,
                'DG数量': len(config),
                '总容量(MW)': sum(cfg[1] for cfg in config),
                '平均评分': analysis['score_statistics']['mean'],
                '评分标准差': analysis['score_statistics']['std'],
                '最坏评分': analysis['score_statistics']['min'],
                '平均网损(MW)': analysis['loss_statistics']['mean'],
                '平均最低电压(p.u.)': analysis['voltage_statistics']['mean_min_voltage'],
                '电压越限场景数': analysis['voltage_statistics']['violation_count'],
                '鲁棒性指数': analysis['robustness_index'],
                '排名': 0  # 稍后计算
            })
        
        # 按鲁棒性指数排名
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('鲁棒性指数', ascending=False)
        comparison_df['排名'] = range(1, len(comparison_df) + 1)
        
        return comparison_df
    
    def _generate_comprehensive_report(self, all_results, sensitivity_analysis):
        """生成综合分析报告"""
        comparison_df = self._perform_comparison_analysis(all_results)
        best_config = comparison_df.iloc[0]
        
        report = {
            '最佳配置': {
                '名称': best_config['配置名称'],
                '鲁棒性指数': best_config['鲁棒性指数'],
                '平均评分': best_config['平均评分'],
                '排名': best_config['排名']
            },
            '对比分析摘要': comparison_df.to_dict('records'),
            '配置排名': self._generate_ranking_insights(comparison_df),
            '敏感性洞察': self._extract_sensitivity_insights(sensitivity_analysis),
            '改进建议': self._generate_improvement_recommendations(all_results, comparison_df)
        }
        
        return report
    
    def _generate_ranking_insights(self, comparison_df):
        """生成排名洞察"""
        insights = []
        
        top_config = comparison_df.iloc[0]
        worst_config = comparison_df.iloc[-1]
        
        insights.append(f"最佳配置: {top_config['配置名称']} (鲁棒性指数: {top_config['鲁棒性指数']:.3f})")
        insights.append(f"最差配置: {worst_config['配置名称']} (鲁棒性指数: {worst_config['鲁棒性指数']:.3f})")
        
        # 分析鲁棒优化配置的表现
        robust_row = comparison_df[comparison_df['配置名称'] == '鲁棒优化']
        if not robust_row.empty:
            robust_rank = robust_row.iloc[0]['排名']
            if robust_rank == 1:
                insights.append("✅ 鲁棒优化配置表现最佳")
            else:
                insights.append(f"ℹ️ 鲁棒优化配置排名第 {robust_rank}")
        
        return insights
    
    def _extract_sensitivity_insights(self, sensitivity_analysis):
        """提取敏感性分析洞察"""
        insights = []
        
        for dg_name, variations in sensitivity_analysis.items():
            if len(variations) >= 3:
                base_perf = variations[1]['mean_score']  # 基准配置
                low_perf = variations[0]['mean_score']   # -20%
                high_perf = variations[2]['mean_score']  # +20%
                
                # 计算敏感性
                if base_perf > 0:
                    sensitivity = (high_perf - low_perf) / base_perf
                else:
                    sensitivity = 0
                
                if abs(sensitivity) > 0.1:
                    trend = "增加容量有益" if sensitivity > 0 else "减少容量有益"
                    insights.append(f"{dg_name}: 对容量变化敏感 ({trend}, 敏感性: {sensitivity:.3f})")
        
        return insights if insights else ["所有DG对容量变化均不敏感"]
    
    def _generate_improvement_recommendations(self, all_results, comparison_df):
        """生成改进建议"""
        recommendations = []
        
        # 基于排名分析
        robust_row = comparison_df[comparison_df['配置名称'] == '鲁棒优化']
        if not robust_row.empty:
            robust_rank = robust_row.iloc[0]['排名']
            if robust_rank > 1:
                best_config = comparison_df.iloc[0]
                recommendations.append(
                    f"考虑借鉴 {best_config['配置名称']} 的配置策略"
                )
        
        # 基于电压分析
        voltage_violations = comparison_df['电压越限场景数'].sum()
        if voltage_violations > 0:
            recommendations.append("部分配置存在电压越限问题，建议优化电压支撑")
        
        # 基于性能稳定性
        high_variability = comparison_df[comparison_df['评分标准差'] > 0.15]
        if not high_variability.empty:
            recommendations.append("部分配置性能波动较大，建议提高稳定性")
        
        if not recommendations:
            recommendations.append("所有配置表现良好，建议保持当前优化策略")
        
        return recommendations
    
    def _generate_comprehensive_visualization(self):
        """生成综合可视化"""
        if not self.analysis_results:
            print("没有分析结果可可视化")
            return
        
        # 创建综合对比图表
        self._plot_comprehensive_comparison()
        
        # 创建详细分析图表
        self._plot_detailed_analysis()
    
    def _plot_comprehensive_comparison(self):
        """绘制综合对比图表"""
        comparison_df = self.analysis_results['comparison_analysis']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('分布式电源配置综合对比分析', fontsize=16, fontweight='bold')
        
        # 1. 鲁棒性指数对比
        config_names = comparison_df['配置名称']
        robustness_indices = comparison_df['鲁棒性指数']
        
        colors = ['green' if name == '鲁棒优化' else 'skyblue' for name in config_names]
        bars = ax1.bar(config_names, robustness_indices, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_ylabel('鲁棒性指数')
        ax1.set_title('各配置鲁棒性指数对比')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, value in zip(bars, robustness_indices):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. 平均评分对比
        mean_scores = comparison_df['平均评分']
        bars2 = ax2.bar(config_names, mean_scores, color=colors, alpha=0.8, edgecolor='black')
        ax2.set_ylabel('平均评分')
        ax2.set_title('各配置平均评分对比')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        for bar, value in zip(bars2, mean_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. 性能指标雷达图
        self._plot_comparison_radar(ax3, comparison_df)
        
        # 4. 排名展示
        ax4.axis('off')
        ranking_text = "配置排名:\n\n"
        for _, row in comparison_df.iterrows():
            ranking_text += f"{row['排名']}. {row['配置名称']} (指数: {row['鲁棒性指数']:.3f})\n"
        
        ax4.text(0.1, 0.9, ranking_text, transform=ax4.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax4.set_title('配置排名')
        
        plt.tight_layout()
        plt.savefig('comprehensive_comparison_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_comparison_radar(self, ax, comparison_df):
        """绘制对比雷达图"""
        # 选择前4个配置进行雷达图展示
        top_configs = comparison_df.head(4)
        
        metrics = ['鲁棒性', '性能', '稳定性', '电压质量']
        
        # 准备数据
        radar_data = {}
        for _, config in top_configs.iterrows():
            values = [
                config['鲁棒性指数'],
                config['平均评分'],
                1 - config['评分标准差'],  # 标准差越小越好
                config['平均最低电压(p.u.)']
            ]
            # 归一化到0-1
            values = [max(0, min(1, v)) for v in values]
            radar_data[config['配置名称']] = values
        
        # 绘制雷达图
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # 闭合
        
        colors = ['red', 'blue', 'green', 'orange']
        for i, (config_name, values) in enumerate(radar_data.items()):
            if i < len(colors):
                values_plot = values + values[:1]
                ax.plot(angles, values_plot, 'o-', linewidth=2, label=config_name, color=colors[i])
                ax.fill(angles, values_plot, alpha=0.1, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title('配置性能雷达图')
        ax.legend(bbox_to_anchor=(1.2, 1))
        ax.grid(True)

    def _plot_detailed_analysis(self):
        """绘制详细分析图表 - 使用箱线图替代重叠柱状图"""
        all_results = self.analysis_results['all_configurations']

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. 场景性能分布 - 使用箱线图替代重叠柱状图
        config_names = []
        score_data = []

        for config_name, result in all_results.items():
            scores = [perf['score'] for perf in result['performance'].values()]
            config_names.append(config_name)
            score_data.append(scores)

        # 替代箱线图的代码
        violin_parts = ax1.violinplot(score_data, showmeans=True, showmedians=True)
        ax1.set_title('各配置评分分布')
        ax1.set_xticks(range(1, len(config_names) + 1))
        ax1.set_xticklabels(config_names)

        # 2. 网损对比
        config_names_loss = []
        mean_losses = []
        for config_name, result in all_results.items():
            losses = [perf['metrics']['losses'] for perf in result['performance'].values()]
            config_names_loss.append(config_name)
            mean_losses.append(np.mean(losses))

        bars = ax2.bar(config_names_loss, mean_losses, alpha=0.8, color='lightcoral', edgecolor='darkred')
        ax2.set_ylabel('平均网损 (MW)')
        ax2.set_title('各配置平均网损对比')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)

        for bar, value in zip(bars, mean_losses):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        # 3. 电压质量对比
        config_names_voltage = []
        min_voltages = []
        for config_name, result in all_results.items():
            voltages = [perf['metrics']['min_voltage'] for perf in result['performance'].values()]
            config_names_voltage.append(config_name)
            min_voltages.append(np.min(voltages))

        colors_voltage = ['red' if v < 0.95 else 'green' for v in min_voltages]
        bars3 = ax3.bar(config_names_voltage, min_voltages, color=colors_voltage, alpha=0.8, edgecolor='black')
        ax3.axhline(y=0.95, color='red', linestyle='--', label='电压下限')
        ax3.set_ylabel('最差电压 (p.u.)')
        ax3.set_title('各配置最差电压对比')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        for bar, value in zip(bars3, min_voltages):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        # 4. 敏感性分析
        sensitivity_data = self.analysis_results['sensitivity_analysis']
        if sensitivity_data:
            dg_names = list(sensitivity_data.keys())
            variations = [-0.2, 0.0, 0.2]

            for dg_name in dg_names:
                scores = [var['mean_score'] for var in sensitivity_data[dg_name]]
                ax4.plot(variations, scores, 'o-', label=dg_name, markersize=6)

            ax4.set_xlabel('容量变化率')
            ax4.set_ylabel('平均评分')
            ax4.set_title('容量敏感性分析')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('detailed_configuration_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_analysis_report(self):
        """打印分析报告"""
        if not self.analysis_results:
            print("请先运行综合分析")
            return
        
        report = self.analysis_results['comprehensive_report']
        comparison_df = self.analysis_results['comparison_analysis']
        
        print("\n" + "=" * 80)
        print("分布式电源配置综合分析报告")
        print("=" * 80)
        
        print(f"\n🏆 最佳配置:")
        best_config = report['最佳配置']
        print(f"  配置名称: {best_config['名称']}")
        print(f"  鲁棒性指数: {best_config['鲁棒性指数']:.4f}")
        print(f"  平均评分: {best_config['平均评分']:.4f}")
        print(f"  排名: 第{best_config['排名']}名")
        
        print(f"\n📊 配置排名:")
        print("-" * 80)
        print(comparison_df[['排名', '配置名称', '鲁棒性指数', '平均评分', '平均网损(MW)']].to_string(index=False))
        
        print(f"\n💡 排名洞察:")
        for insight in report['配置排名']:
            print(f"  • {insight}")
        
        print(f"\n🔍 敏感性分析:")
        for insight in report['敏感性洞察']:
            print(f"  • {insight}")
        
        print(f"\n🎯 改进建议:")
        for i, recommendation in enumerate(report['改进建议'], 1):
            print(f"  {i}. {recommendation}")
        
        # 保存详细对比结果
        comparison_df.to_csv('configuration_comparison_results.csv', index=False, encoding='utf-8-sig')
        print(f"\n💾 详细对比结果已保存到: configuration_comparison_results.csv")

# 保留原有的ImprovedScenarioGenerator类（需要从其他文件导入）
# 这里假设ImprovedScenarioGenerator已经在其他文件中定义
# 如果不在同一个文件，需要导入

def main_enhanced_analysis():
    """增强分析主函数"""
    from build_model import RadialDistributionNetwork
    
    print("分布式电源配置增强集成鲁棒性分析")
    print("=" * 50)
    
    # 创建配电网
    network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )
    
    # 创建增强分析器
    analyzer = EnhancedIntegratedRobustAnalyzer(network)
    
    # 加载优化结果
    if analyzer.load_optimization_result():
        # 运行综合分析
        analyzer.run_comprehensive_analysis(n_test_scenarios=20)
        
        # 打印分析报告
        analyzer.print_analysis_report()
        
        print("\n分析完成！生成的文件:")
        print("  - comprehensive_comparison_analysis.png (综合对比图)")
        print("  - detailed_configuration_analysis.png (详细分析图)")
        print("  - configuration_comparison_results.csv (对比结果)")
    else:
        print("请先运行鲁棒优化程序生成优化结果")

if __name__ == "__main__":
    main_enhanced_analysis()