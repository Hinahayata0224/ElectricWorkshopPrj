"""
改进的场景生成器 - 提供更真实的风光出力不确定性模拟
"""

import numpy as np
import pandas as pd
from scipy import stats

class ImprovedScenarioGenerator:
    """改进的场景生成器 - 提供更真实的风光出力不确定性模拟"""
    
    def __init__(self, seed=42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._setup_pv_parameters()
        self._setup_wind_parameters()
    
    def _setup_pv_parameters(self):
        """设置光伏参数 - 基于实际数据"""
        self.pv_params = {
            'clear_sky_mean': 0.85,    # 晴天平均容量因数
            'cloudy_mean': 0.45,       # 多云平均容量因数
            'overcast_mean': 0.15,     # 阴天平均容量因数
            'clear_sky_prob': 0.4,     # 晴天概率
            'cloudy_prob': 0.4,        # 多云概率
            'overcast_prob': 0.2,      # 阴天概率
            'daily_variation': True    # 是否考虑日变化
        }
    
    def _setup_wind_parameters(self):
        """设置风电参数 - 基于实际数据"""
        self.wind_params = {
            'weibull_shape': 2.0,      # Weibull分布形状参数
            'weibull_scale': 0.6,      # Weibull分布尺度参数
            'cut_in': 0.05,            # 切入容量因数
            'rated': 0.9,              # 额定容量因数
            'cut_out': 0.95,           # 切出容量因数
            'temporal_correlation': 0.7 # 时间相关性
        }
    
    def generate_scenario_set(self, n_scenarios=10, scenario_type='mixed'):
        """
        生成场景集合
        scenario_type: 'mixed'混合, 'pv_only'仅光伏, 'wind_only'仅风电
        """
        scenarios = {}
        
        for i in range(n_scenarios):
            scenario_id = f"scenario_{i:02d}"
            scenarios[scenario_id] = {
                'type': scenario_type,
                'weights': self._generate_scenario_weights(scenario_type),
                'description': self._get_scenario_description(scenario_type, i)
            }
        
        return scenarios
    
    def _generate_scenario_weights(self, scenario_type):
        """生成场景权重"""
        if scenario_type == 'pv_only':
            return {'pv': 1.0, 'wind': 0.0}
        elif scenario_type == 'wind_only':
            return {'pv': 0.0, 'wind': 1.0}
        else:  # mixed
            pv_weight = self.rng.uniform(0.3, 0.7)
            return {'pv': pv_weight, 'wind': 1.0 - pv_weight}
    
    def _get_scenario_description(self, scenario_type, index):
        """获取场景描述"""
        descriptions = {
            'mixed': ['典型混合场景', '高光伏场景', '高风电场景', '均衡场景', '波动场景'],
            'pv_only': ['晴天场景', '多云场景', '阴天场景', '部分云遮场景', '理想光照场景'],
            'wind_only': ['大风场景', '中风场景', '小风场景', '阵风场景', '稳定风场景']
        }
        
        desc_list = descriptions.get(scenario_type, ['通用场景'])
        return desc_list[index % len(desc_list)]
    
    def generate_dg_powers(self, dg_configs, scenario, hour_of_day=12):
        """
        为给定DG配置和场景生成实际出力
        dg_configs: [(位置, 额定容量, 类型), ...]
        scenario: 场景配置
        hour_of_day: 一天中的小时 (0-23)
        """
        powers = {}
        
        for i, (location, rated_capacity, dg_type) in enumerate(dg_configs):
            dg_name = f"DG_{i+1}"
            
            if dg_type.lower() == 'pv':
                actual_power = self._generate_pv_power(rated_capacity, scenario, hour_of_day)
            elif dg_type.lower() == 'wind':
                actual_power = self._generate_wind_power(rated_capacity, scenario, hour_of_day)
            else:
                # 默认类型，使用额定容量
                actual_power = rated_capacity
            
            powers[dg_name] = {
                'location': location,
                'rated_capacity': rated_capacity,
                'actual_power': actual_power,
                'capacity_factor': actual_power / rated_capacity if rated_capacity > 0 else 0,
                'type': dg_type
            }
        
        return powers
    
    def _generate_pv_power(self, rated_capacity, scenario, hour_of_day):
        """生成光伏实际出力"""
        # 基于小时的光照强度变化 (近似正弦曲线)
        solar_intensity = self._get_solar_intensity(hour_of_day)
        
        # 基于场景类型的容量因数
        if '高光伏' in scenario['description']:
            base_capacity = self.rng.uniform(0.7, 0.9)
        elif '阴天' in scenario['description']:
            base_capacity = self.rng.uniform(0.1, 0.3)
        elif '多云' in scenario['description']:
            base_capacity = self.rng.uniform(0.3, 0.6)
        else:  # 典型场景
            base_capacity = self.rng.uniform(0.5, 0.8)
        
        # 添加随机波动
        fluctuation = self.rng.normal(0, 0.05)
        capacity_factor = max(0, min(0.95, base_capacity * solar_intensity + fluctuation))
        
        return rated_capacity * capacity_factor
    
    def _generate_wind_power(self, rated_capacity, scenario, hour_of_day):
        """生成风电实际出力"""
        # 基于小时的风速变化 (夜间通常风速较高)
        wind_variation = 1.0 + 0.2 * np.sin((hour_of_day - 2) * np.pi / 12)
        
        # 基于场景类型的容量因数
        if '大风' in scenario['description']:
            base_capacity = self.rng.uniform(0.7, 0.95)
        elif '小风' in scenario['description']:
            base_capacity = self.rng.uniform(0.1, 0.3)
        elif '阵风' in scenario['description']:
            # 阵风场景有更大的波动
            base_capacity = self.rng.uniform(0.3, 0.8)
            wind_variation *= self.rng.uniform(0.8, 1.2)
        else:  # 典型场景
            base_capacity = self.rng.uniform(0.4, 0.7)
        
        # Weibull分布模拟风速变化
        weibull_factor = self.rng.weibull(self.wind_params['weibull_shape']) * self.wind_params['weibull_scale']
        capacity_factor = max(0, min(0.95, base_capacity * wind_variation * weibull_factor))
        
        # 应用切入切出限制
        if capacity_factor < self.wind_params['cut_in']:
            capacity_factor = 0
        elif capacity_factor > self.wind_params['cut_out']:
            capacity_factor = self.wind_params['rated']
        
        return rated_capacity * capacity_factor
    
    def _get_solar_intensity(self, hour_of_day):
        """获取太阳光照强度 (基于小时)"""
        # 近似正弦曲线，峰值在中午12点
        intensity = 0.1 + 0.9 * np.sin(max(0, (hour_of_day - 6) * np.pi / 12))
        return max(0, min(1, intensity))
    
    def generate_time_series_scenarios(self, dg_configs, n_days=3, points_per_day=24):
        """生成时间序列场景 (用于更详细的分析)"""
        time_series_data = {}
        
        for day in range(n_days):
            for hour in range(points_per_day):
                time_point = day * points_per_day + hour
                scenario = self.generate_scenario_set(1, 'mixed')['scenario_00']
                
                powers = self.generate_dg_powers(dg_configs, scenario, hour)
                time_series_data[time_point] = {
                    'timestamp': f"Day{day+1}_Hour{hour:02d}",
                    'scenario': scenario,
                    'powers': powers,
                    'total_power': sum(power['actual_power'] for power in powers.values())
                }
        
        return time_series_data

class RobustnessAnalyzer:
    """鲁棒性分析器"""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_solution_robustness(self, solution_performance, scenario_details):
        """分析解的鲁棒性"""
        scores = [result['score'] for result in solution_performance.values()]
        losses = [result['metrics']['losses'] for result in solution_performance.values()]
        min_voltages = [result['metrics']['min_voltage'] for result in solution_performance.values()]
        
        analysis = {
            'score_statistics': {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'cv': np.std(scores) / np.mean(scores) if np.mean(scores) > 0 else 0  # 变异系数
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
            'robustness_index': self._calculate_robustness_index(scores, min_voltages),
            'worst_case_scenario': self._identify_worst_case(solution_performance)
        }
        
        return analysis
    
    def _calculate_robustness_index(self, scores, min_voltages):
        """计算鲁棒性指数"""
        # 综合考虑性能均值和波动性
        score_mean = np.mean(scores)
        score_std = np.std(scores)
        
        # 电压约束满足程度
        voltage_safety = sum(1 for v in min_voltages if v >= 0.95) / len(min_voltages)
        
        # 鲁棒性指数 = 性能均值 * 电压安全度 / (1 + 波动性)
        if score_std > 0:
            robustness = (score_mean * voltage_safety) / (1 + score_std)
        else:
            robustness = score_mean * voltage_safety
        
        return robustness
    
    def _identify_worst_case(self, solution_performance):
        """识别最坏情况场景"""
        worst_score = float('inf')
        worst_scenario = None
        
        for scenario, result in solution_performance.items():
            if result['score'] < worst_score:
                worst_score = result['score']
                worst_scenario = {
                    'scenario': scenario,
                    'score': result['score'],
                    'losses': result['metrics']['losses'],
                    'min_voltage': result['metrics']['min_voltage']
                }
        
        return worst_scenario
    
    def generate_robustness_report(self, analysis, solution_info):
        """生成鲁棒性分析报告"""
        report = {
            'solution_info': solution_info,
            'robustness_analysis': analysis,
            'recommendations': self._generate_recommendations(analysis)
        }
        
        return report
    
    def _generate_recommendations(self, analysis):
        """基于分析结果生成建议"""
        recommendations = []
        
        score_stats = analysis['score_statistics']
        voltage_stats = analysis['voltage_statistics']
        
        if score_stats['cv'] > 0.2:
            recommendations.append("解对场景变化敏感，建议增加配置的鲁棒性")
        
        if voltage_stats['violation_count'] > 0:
            recommendations.append(f"{voltage_stats['violation_count']}个场景存在电压越限，需要加强电压支撑")
        
        if score_stats['std'] > 0.1:
            recommendations.append("性能波动较大，建议优化DG配置以提高稳定性")
        
        if analysis['robustness_index'] < 0.5:
            recommendations.append("鲁棒性指数较低，建议重新考虑DG选址定容方案")
        else:
            recommendations.append("当前配置具有较好的鲁棒性")
        
        return recommendations