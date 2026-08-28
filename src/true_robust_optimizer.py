"""
真正的鲁棒优化器 - 在优化过程中直接考虑多场景评估
"""

import time
import warnings
import numpy as np
import pandas as pd
from improved_scenario_generator import ImprovedScenarioGenerator, RobustnessAnalyzer

warnings.filterwarnings('ignore')

class TrueRobustOptimizer:
    """真正的鲁棒优化器 - 在优化过程中直接考虑多场景评估"""
    
    def __init__(self, distribution_network, load_growth_rate=0.1, n_scenarios=15):
        """
        初始化鲁棒优化器
        distribution_network: 配电网对象
        load_growth_rate: 负荷增长率
        n_scenarios: 场景数量
        """
        self.dn = distribution_network
        self.network = distribution_network.net
        self.load_growth_rate = load_growth_rate
        self.n_scenarios = n_scenarios
        
        # 初始化组件
        self.scenario_generator = ImprovedScenarioGenerator(seed=42)
        self.robustness_analyzer = RobustnessAnalyzer()
        
        # 场景集合
        self.scenarios = self.scenario_generator.generate_scenario_set(n_scenarios, 'mixed')
        
        # 优化历史
        self.optimization_history = []
        self.robust_analysis_results = {}
        
        # 记录基础负载
        self._record_base_loads()
    
    def _record_base_loads(self):
        """记录基础负载值"""
        self.base_loads = {}
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            base_power = self.network.load.at[load_idx, 'p_mw']
            self.base_loads[bus_idx] = base_power
    
    def apply_load_growth(self, growth_rate=None):
        """应用负荷增长"""
        if growth_rate is None:
            growth_rate = self.load_growth_rate
            
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            if bus_idx in self.base_loads:
                base_power = self.base_loads[bus_idx]
                new_power = base_power * (1 + growth_rate)
                self.network.load.at[load_idx, 'p_mw'] = new_power
                self.network.load.at[load_idx, 'q_mvar'] = new_power * 0.6
    
    def run_power_flow(self):
        """运行潮流计算"""
        try:
            import pandapower as pp
            pp.runpp(self.network)
            return True
        except Exception as e:
            print(f"潮流计算错误: {e}")
            return False
    
    def get_performance_metrics(self):
        """获取性能指标"""
        try:
            if not hasattr(self.network, 'converged') or not self.network.converged:
                n_buses = len(self.dn.buses)
                return self._get_default_metrics(n_buses)
            
            voltage_profile = self.network.res_bus.vm_pu.values
            min_voltage = voltage_profile.min()
            max_voltage = voltage_profile.max()
            
            losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
            total_dg_capacity = self.network.sgen.p_mw.sum() if len(self.network.sgen) > 0 else 0
            
            return {
                'losses': losses,
                'min_voltage': min_voltage,
                'max_voltage': max_voltage,
                'avg_voltage': voltage_profile.mean(),
                'voltage_deviation': max_voltage - min_voltage,
                'total_dg_capacity': total_dg_capacity,
                'voltage_profile': voltage_profile.copy(),
                'converged': True
            }
            
        except Exception as e:
            print(f"获取性能指标错误: {e}")
            return self._get_default_metrics(len(self.dn.buses))
    
    def _get_default_metrics(self, n_buses):
        """获取默认性能指标"""
        return {
            'losses': 0.3,
            'min_voltage': 0.92,
            'max_voltage': 1.0,
            'avg_voltage': 0.96,
            'voltage_deviation': 0.08,
            'total_dg_capacity': 0,
            'voltage_profile': np.ones(n_buses) * 0.96,
            'converged': False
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
        
        # 权重设置
        weights = [0.45, 0.45, 0.1]  # [网损权重, 电压权重, 容量权重]
        
        # 综合评分
        comprehensive_score = (weights[0] * loss_score +
                              weights[1] * voltage_score +
                              weights[2] * capacity_score)
        
        return comprehensive_score
    
    def robust_objective_function(self, x, n_dg_units=2, hour_of_day=12):
        """
        鲁棒目标函数 - 在多场景下评估解的性能
        x: [location1, capacity1, location2, capacity2, ...]
        返回负的综合评分（用于最小化问题）
        """
        try:
            total_score = 0
            valid_scenarios = 0
            
            # 提取DG配置
            dg_configs = []
            for i in range(0, len(x), 2):
                location = int(round(x[i]))
                capacity = max(x[i + 1], 0.1)
                # 随机分配DG类型 (60%光伏, 40%风电)
                dg_type = 'pv' if np.random.random() < 0.6 else 'wind'
                dg_configs.append((location, capacity, dg_type))
            
            # 在所有场景下评估
            for scenario_id, scenario in self.scenarios.items():
                # 生成场景特定的DG出力
                dg_powers = self.scenario_generator.generate_dg_powers(
                    dg_configs, scenario, hour_of_day
                )
                
                # 评估当前场景
                scenario_score = self._evaluate_scenario(dg_configs, dg_powers)
                if scenario_score is not None:
                    total_score += scenario_score
                    valid_scenarios += 1
            
            # 计算平均分数（转换为最小化问题）
            if valid_scenarios > 0:
                average_score = total_score / valid_scenarios
                return -average_score  # 最小化负分数
            else:
                return 1000  # 惩罚无效解
                
        except Exception as e:
            print(f"鲁棒目标函数错误: {e}")
            return 1000
    
    def _evaluate_scenario(self, dg_configs, dg_powers):
        """评估单个场景"""
        try:
            # 清除现有DG
            self.network.sgen = self.network.sgen.iloc[0:0]
            
            # 添加场景特定的DG
            import pandapower as pp
            for dg_name, power_info in dg_powers.items():
                pp.create_sgen(
                    self.network,
                    bus=self.dn.buses[power_info['location']],
                    p_mw=power_info['actual_power'],
                    q_mvar=power_info['actual_power'] * 0.32868,  # 功率因数0.95
                    name=dg_name
                )
            
            # 运行潮流计算
            if self.run_power_flow():
                metrics = self.get_performance_metrics()
                score = self.fuzzy_comprehensive_evaluation(metrics)
                return score
            else:
                return None
                
        except Exception as e:
            print(f"场景评估错误: {e}")
            return None
    
    def robust_particle_swarm_optimization(self, n_dg_units=2, n_particles=30, max_iter=50):
        """
        鲁棒粒子群优化算法
        在优化过程中直接考虑多场景评估
        """
        print("开始鲁棒粒子群优化...")
        start_time = time.time()
        
        # PSO参数设置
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
            
            # 动态惯性权重
            w = w_max - (w_max - w_min) * (iteration / max_iter)
            
            # 评估所有粒子
            for i in range(n_particles):
                current_score = self.robust_objective_function(particles[i], n_dg_units)
                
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
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                                 c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                 c2 * r2 * (global_best_position - particles[i]))
                
                # 限制速度范围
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
            
            # 记录当前迭代信息
            iteration_history.append({
                'iteration': iteration + 1,
                'global_best_score': -global_best_score,  # 转换为正分数
                'global_best_position': global_best_position.copy(),
                'inertia_weight': w
            })
            
            # 提前终止检查
            if iteration > 10 and len(set([h['global_best_score'] for h in iteration_history[-10:]])) == 1:
                print(f"\n提前终止：连续10代没有改善")
                break
        
        # 记录优化结果
        optimization_time = time.time() - start_time
        optimization_result = {
            'algorithm': 'Robust_PSO',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'n_scenarios': self.n_scenarios,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,
            'iteration_history': iteration_history
        }
        
        self.optimization_history.append(optimization_result)
        
        # 创建结果对象
        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun
        
        return PSOResult(global_best_position, global_best_score)
    
    def analyze_solution_robustness(self, solution, n_dg_units=2, n_test_scenarios=20):
        """分析解的鲁棒性"""
        print("分析解的鲁棒性...")
        
        # 生成测试场景
        test_scenarios = self.scenario_generator.generate_scenario_set(n_test_scenarios, 'mixed')
        
        # 提取DG配置
        dg_configs = []
        for i in range(0, len(solution), 2):
            location = int(round(solution[i]))
            capacity = max(solution[i + 1], 0.1)
            dg_type = 'pv' if np.random.random() < 0.6 else 'wind'
            dg_configs.append((location, capacity, dg_type))
        
        # 在所有测试场景下评估
        solution_performance = {}
        for scenario_id, scenario in test_scenarios.items():
            dg_powers = self.scenario_generator.generate_dg_powers(dg_configs, scenario)
            
            # 评估场景
            self.network.sgen = self.network.sgen.iloc[0:0]
            import pandapower as pp
            for dg_name, power_info in dg_powers.items():
                pp.create_sgen(
                    self.network,
                    bus=self.dn.buses[power_info['location']],
                    p_mw=power_info['actual_power'],
                    q_mvar=power_info['actual_power'] * 0.32868,
                    name=dg_name
                )
            
            if self.run_power_flow():
                metrics = self.get_performance_metrics()
                score = self.fuzzy_comprehensive_evaluation(metrics)
                
                solution_performance[scenario_id] = {
                    'score': score,
                    'metrics': metrics,
                    'dg_powers': dg_powers,
                    'scenario_info': scenario
                }
        
        # 进行鲁棒性分析
        robustness_analysis = self.robustness_analyzer.analyze_solution_robustness(
            solution_performance, test_scenarios
        )
        
        # 存储分析结果
        self.robust_analysis_results = {
            'solution': solution,
            'dg_configs': dg_configs,
            'performance': solution_performance,
            'robustness_analysis': robustness_analysis
        }
        
        return robustness_analysis
    
    def apply_optimal_solution(self, solution, n_dg_units=2):
        """应用最优解（使用额定容量）"""
        # 清除现有DG
        self.network.sgen = self.network.sgen.iloc[0:0]
        
        optimal_locations = []
        optimal_capacities = []
        optimal_types = []
        
        import pandapower as pp
        for i in range(0, len(solution), 2):
            location = int(round(solution[i]))
            capacity = round(solution[i + 1], 2)
            dg_type = 'pv' if np.random.random() < 0.6 else 'wind'
            
            optimal_locations.append(location)
            optimal_capacities.append(capacity)
            optimal_types.append(dg_type)
            
            # 添加DG（使用额定容量）
            pp.create_sgen(self.network, bus=self.dn.buses[location],
                          p_mw=capacity, q_mvar=capacity * 0.32868,
                          name=f"Optimal_DG_{i // 2}_{dg_type}")
        
        # 运行最终潮流计算
        self.run_power_flow()
        
        return optimal_locations, optimal_capacities, optimal_types
    
    def generate_comprehensive_report(self, optimization_result, robustness_analysis):
        """生成综合分析报告"""
        report = {
            'optimization_summary': {
                'algorithm': optimization_result.algorithm if hasattr(optimization_result, 'algorithm') else 'Robust_PSO',
                'computation_time': self.optimization_history[-1]['computation_time'],
                'optimal_value': -optimization_result.fun,
                'n_scenarios': self.n_scenarios
            },
            'robustness_analysis': robustness_analysis,
            'recommendations': self._generate_comprehensive_recommendations(robustness_analysis)
        }
        
        return report
    
    def _generate_comprehensive_recommendations(self, robustness_analysis):
        """生成综合建议"""
        recommendations = []
        
        score_stats = robustness_analysis['score_statistics']
        voltage_stats = robustness_analysis['voltage_statistics']
        
        # 基于鲁棒性指数的建议
        robustness_index = robustness_analysis['robustness_index']
        if robustness_index >= 0.7:
            recommendations.append("✅ 当前配置具有优秀的鲁棒性，在各种场景下表现稳定")
        elif robustness_index >= 0.5:
            recommendations.append("✅ 当前配置具有良好的鲁棒性，可以接受")
        elif robustness_index >= 0.3:
            recommendations.append("⚠️ 当前配置鲁棒性一般，建议进一步优化")
        else:
            recommendations.append("❌ 当前配置鲁棒性较差，需要重新设计")
        
        # 基于电压约束的建议
        if voltage_stats['violation_count'] > 0:
            recommendations.append(f"⚠️ 在{voltage_stats['violation_count']}个场景中存在电压越限，建议加强电压支撑")
        else:
            recommendations.append("✅ 所有场景均满足电压约束")
        
        # 基于性能波动的建议
        if score_stats['cv'] > 0.25:
            recommendations.append("⚠️ 性能波动较大，建议增加配置的适应性")
        else:
            recommendations.append("✅ 性能表现稳定，波动性小")
        
        # 基于最坏情况的建议
        worst_case = robustness_analysis['worst_case_scenario']
        recommendations.append(f"📊 最坏场景: {worst_case['scenario']}, 评分: {worst_case['score']:.3f}")
        
        return recommendations
    
    def plot_convergence_curve(self):
        """绘制收敛曲线"""
        if not self.optimization_history or 'iteration_history' not in self.optimization_history[-1]:
            print("没有收敛历史数据可绘制")
            return
        
        import matplotlib.pyplot as plt
        
        history = self.optimization_history[-1]['iteration_history']
        iterations = [h['iteration'] for h in history]
        scores = [h['global_best_score'] for h in history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, scores, 'b-', linewidth=2)
        plt.xlabel('迭代次数')
        plt.ylabel('综合评分')
        plt.title('鲁棒粒子群优化算法收敛曲线')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('robust_pso_convergence.png', dpi=300)
        plt.show()