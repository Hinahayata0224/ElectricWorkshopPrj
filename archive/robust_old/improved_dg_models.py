"""
改进的DG模型 - 只在优化环节使用
"""

import numpy as np
import pandas as pd
from scipy import stats

class StochasticDGModel:
    """随机DG模型 - 用于优化环节考虑不确定性"""
    
    def __init__(self, dg_type='pv', rated_capacity=1.0, power_factor=0.95):
        """
        随机DG模型
        dg_type: 'pv' 光伏, 'wind' 风电
        rated_capacity: 额定容量 (MW)
        """
        self.dg_type = dg_type
        self.rated_capacity = rated_capacity
        self.power_factor = power_factor
        
        if dg_type == 'pv':
            self._setup_pv_parameters()
        elif dg_type == 'wind':
            self._setup_wind_parameters()
    
    def _setup_pv_parameters(self):
        """设置光伏参数"""
        self.irradiance_mean = 800  # 平均辐照度 W/m²
        self.irradiance_std = 300   # 辐照度标准差
        self.efficiency = 0.18      # 转换效率
        self.capacity_factor_mean = 0.18  # 平均容量因数
        self.capacity_factor_std = 0.08   # 容量因数标准差
    
    def _setup_wind_parameters(self):
        """设置风电参数"""
        self.cut_in_speed = 3.0     # 切入风速 m/s
        self.rated_speed = 12.0     # 额定风速 m/s
        self.cut_out_speed = 25.0   # 切出风速 m/s
        self.capacity_factor_mean = 0.25  # 平均容量因数
        self.capacity_factor_std = 0.12   # 容量因数标准差
    
    def generate_scenarios(self, n_scenarios=10, method='monte_carlo'):
        """
        生成出力场景
        n_scenarios: 场景数量
        method: 'monte_carlo' 蒙特卡洛, 'typical_days' 典型日
        """
        if method == 'monte_carlo':
            return self._monte_carlo_scenarios(n_scenarios)
        elif method == 'typical_days':
            return self._typical_days_scenarios()
    
    def _monte_carlo_scenarios(self, n_scenarios):
        """蒙特卡洛场景生成"""
        scenarios = []
        
        for i in range(n_scenarios):
            if self.dg_type == 'pv':
                # 光伏：Beta分布模拟容量因数
                alpha = 2.0
                beta = (1 - self.capacity_factor_mean) / self.capacity_factor_mean * alpha
                capacity_factor = np.random.beta(alpha, beta)
                
            elif self.dg_type == 'wind':
                # 风电：Weibull分布模拟容量因数
                shape = 2.0
                scale = self.capacity_factor_mean * 1.5
                capacity_factor = np.random.weibull(shape) * scale
                capacity_factor = np.clip(capacity_factor, 0, 0.9)
            
            # 计算实际出力
            actual_power = self.rated_capacity * capacity_factor
            scenarios.append(actual_power)
        
        return scenarios
    
    def _typical_days_scenarios(self):
        """典型日场景生成"""
        if self.dg_type == 'pv':
            # 光伏典型日：晴天、多云、阴天
            return [
                self.rated_capacity * 0.85,  # 晴天
                self.rated_capacity * 0.45,  # 多云
                self.rated_capacity * 0.15   # 阴天
            ]
        elif self.dg_type == 'wind':
            # 风电典型日：大风、中风、小风
            return [
                self.rated_capacity * 0.90,  # 大风
                self.rated_capacity * 0.55,  # 中风
                self.rated_capacity * 0.20   # 小风
            ]
    
    def calculate_robust_metrics(self, scenarios):
        """计算鲁棒性指标"""
        powers = np.array(scenarios)
        
        metrics = {
            'mean_power': np.mean(powers),
            'std_power': np.std(powers),
            'cv_power': np.std(powers) / np.mean(powers) if np.mean(powers) > 0 else 0,  # 变异系数
            'min_power': np.min(powers),
            'max_power': np.max(powers),
            'reliability_index': np.mean(powers > 0.1 * self.rated_capacity),  # 可靠性指标
            'scenarios': scenarios
        }
        
        return metrics


class ScenarioBasedOptimizer:
    """基于场景的优化器"""
    
    def __init__(self, base_optimizer, n_scenarios=5):
        self.base_optimizer = base_optimizer
        self.n_scenarios = n_scenarios
        self.scenario_results = []
    
    def evaluate_scenario(self, solution, scenario_weights=None):
        """
        多场景评估
        scenario_weights: 各场景权重
        """
        if scenario_weights is None:
            scenario_weights = np.ones(self.n_scenarios) / self.n_scenarios
        
        scenario_scores = []
        
        for i in range(self.n_scenarios):
            # 为每个场景创建DG模型
            score = self._evaluate_single_scenario(solution, scenario_index=i)
            scenario_scores.append(score)
        
        # 加权平均得分
        weighted_score = np.average(scenario_scores, weights=scenario_weights)
        
        return weighted_score
    
    def _evaluate_single_scenario(self, solution, scenario_index=0):
        """评估单个场景"""
        # 使用基础优化器的目标函数，但传入场景索引
        # 这里需要修改基础优化器的目标函数以支持场景评估
        try:
            # 暂时使用基础评估，实际中需要根据场景调整DG出力
            score = -self.base_optimizer.objective_function(solution)  # 转换为正分数
            return max(score, 0)  # 确保非负
        except:
            return 0