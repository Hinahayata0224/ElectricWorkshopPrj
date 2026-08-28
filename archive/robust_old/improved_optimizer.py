"""
改进的优化器 - 在优化环节引入不确定性
"""

import time
import numpy as np
from improved_dg_models import StochasticDGModel, ScenarioBasedOptimizer

class RobustDGPlanningOptimizer:
    """鲁棒DG规划优化器"""
    
    def __init__(self, distribution_network, load_growth_rate=0.1, 
                 dg_type_mix=None, n_scenarios=5):
        """
        初始化鲁棒优化器
        dg_type_mix: DG类型混合比例
        n_scenarios: 场景数量
        """
        from main_part_23A import DGPlanningOptimizer
        
        # 基础优化器（保持原有功能）
        self.base_optimizer = DGPlanningOptimizer(distribution_network, load_growth_rate)
        self.dn = distribution_network
        self.network = distribution_network.net
        
        # 鲁棒优化参数
        self.dg_type_mix = dg_type_mix or {'pv': 0.6, 'wind': 0.4}
        self.n_scenarios = n_scenarios
        self.scenario_optimizer = ScenarioBasedOptimizer(self, n_scenarios)
        
        # DG模型库
        self.dg_models = {}
    
    def create_dg_models(self, solution, n_dg_units):
        """创建DG模型"""
        self.dg_models.clear()
        
        for i in range(0, len(solution), 2):
            location = int(round(solution[i]))
            capacity = max(solution[i + 1], 0.1)
            
            # 根据混合比例分配类型
            rand_val = np.random.random()
            if rand_val < self.dg_type_mix['pv']:
                dg_type = 'pv'
            else:
                dg_type = 'wind'
            
            dg_model = StochasticDGModel(dg_type, capacity)
            self.dg_models[f"DG_{i//2}"] = {
                'model': dg_model,
                'location': location,
                'capacity': capacity
            }
    
    def robust_objective_function(self, x, n_dg_units=2):
        """
        鲁棒目标函数 - 多场景评估
        """
        try:
            # 创建DG模型
            self.create_dg_models(x, n_dg_units)
            
            # 多场景评估
            robust_score = self.scenario_optimizer.evaluate_scenario(x)
            
            # 转换为最小化问题
            return -robust_score
            
        except Exception as e:
            print(f"鲁棒目标函数错误: {e}")
            return 1000
    
    def scenario_power_flow(self, scenario_powers):
        """
        运行场景潮流计算
        scenario_powers: 各DG在该场景下的出力 {dg_name: power}
        """
        # 清除现有DG
        self.network.sgen = self.network.sgen.iloc[0:0]
        
        # 添加场景特定的DG出力
        for dg_name, power in scenario_powers.items():
            dg_info = self.dg_models[dg_name]
            location = dg_info['location']
            
            # 添加DG
            import pandapower as pp
            pp.create_sgen(self.network, 
                         bus=self.dn.buses[location],
                         p_mw=power, 
                         q_mvar=power * 0.32868,  # 功率因数0.95
                         name=f"{dg_name}_scenario")
        
        # 运行潮流计算
        success = self.base_optimizer.run_power_flow()
        if success:
            metrics = self.base_optimizer.get_performance_metrics()
            score = self.base_optimizer.fuzzy_comprehensive_evaluation(metrics)
            return score
        else:
            return 0
    
    def generate_scenario_powers(self):
        """为所有DG生成场景出力"""
        scenario_powers = {}
        
        for dg_name, dg_info in self.dg_models.items():
            dg_model = dg_info['model']
            scenarios = dg_model.generate_scenarios(self.n_scenarios, 'monte_carlo')
            
            # 为每个场景存储出力
            for i in range(self.n_scenarios):
                if f"scenario_{i}" not in scenario_powers:
                    scenario_powers[f"scenario_{i}"] = {}
                scenario_powers[f"scenario_{i}"][dg_name] = scenarios[i]
        
        return scenario_powers
    
    def robust_particle_swarm_optimization(self, n_dg_units=2, n_particles=20, max_iter=30):
        """
        鲁棒粒子群优化
        """
        print("开始鲁棒粒子群优化...")
        start_time = time.time()
        
        # 使用基础优化器的PSO参数
        result = self.base_optimizer.particle_swarm_optimization(
            n_dg_units=n_dg_units, 
            n_particles=n_particles, 
            max_iter=max_iter
        )
        
        # 但使用鲁棒目标函数重新评估
        robust_score = -self.robust_objective_function(result.x, n_dg_units)
        
        # 记录鲁棒优化结果
        optimization_time = time.time() - start_time
        self.base_optimizer.optimization_history.append({
            'algorithm': 'Robust_PSO',
            'n_dg_units': n_dg_units,
            'n_scenarios': self.n_scenarios,
            'computation_time': optimization_time,
            'optimal_solution': result.x,
            'optimal_value': robust_score,
            'dg_type_mix': self.dg_type_mix
        })
        
        return result
    
    def analyze_robustness(self, solution, n_dg_units=2):
        """分析解的鲁棒性"""
        self.create_dg_models(solution, n_dg_units)
        scenario_powers = self.generate_scenario_powers()
        
        robustness_analysis = {}
        
        for scenario_name, powers in scenario_powers.items():
            score = self.scenario_power_flow(powers)
            robustness_analysis[scenario_name] = {
                'score': score,
                'powers': powers.copy()
            }
        
        return robustness_analysis