"""
renewable_scenario_integration.py
新能源场景集成到粒子群优化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import beta, weibull_min
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class RenewableScenarioManager:
    def __init__(self, n_scenarios=200, time_steps=24, n_clusters=10):
        """
        新能源场景管理器
        n_scenarios: 初始场景数量
        time_steps: 时间步长
        n_clusters: 聚类数量（缩减后的场景数）
        """
        self.n_scenarios = n_scenarios
        self.time_steps = time_steps
        self.n_clusters = n_clusters
        self.scenarios = {}
        self.reduced_scenarios = {}
        
    def generate_combined_scenarios_percentage(self, wind_ratio=0.6, pv_ratio=0.4):
        """
        生成风光联合出力百分比场景
        返回：场景矩阵 [n_scenarios, time_steps]，每个值是总容量的百分比
        """
        print("生成风光联合出力百分比场景...")
        
        # 生成风电场景（百分比）
        wind_percentage = self._generate_wind_percentage_scenarios()
        
        # 生成光伏场景（百分比）  
        pv_percentage = self._generate_pv_percentage_scenarios()
        
        # 确保场景数量一致
        min_scenarios = min(len(wind_percentage), len(pv_percentage))
        wind_percentage = wind_percentage[:min_scenarios]
        pv_percentage = pv_percentage[:min_scenarios]
        
        # 计算联合出力百分比（加权平均）
        combined_percentage = (wind_ratio * wind_percentage + 
                             pv_ratio * pv_percentage)
        
        self.scenarios['combined_percentage'] = {
            'data': combined_percentage,
            'wind_ratio': wind_ratio,
            'pv_ratio': pv_ratio,
            'type': 'combined_percentage'
        }
        
        return combined_percentage
    
    def _generate_wind_percentage_scenarios(self):
        """生成风电出力百分比场景"""
        scenarios_per_season = self.n_scenarios // 4
        wind_scenarios = []
        
        # 不同季节的参数
        season_params = [
            {'mean_speed': 6.0, 'std_speed': 2.0},  # 春季
            {'mean_speed': 5.0, 'std_speed': 1.8},  # 夏季  
            {'mean_speed': 6.5, 'std_speed': 2.2},  # 秋季
            {'mean_speed': 7.0, 'std_speed': 2.5}   # 冬季
        ]
        
        for params in season_params:
            for _ in range(scenarios_per_season):
                # 生成风速序列
                speeds = self._generate_wind_speeds(params['mean_speed'], params['std_speed'])
                # 转换为出力百分比
                power_percentage = np.array([self._wind_power_curve_percentage(s) for s in speeds])
                wind_scenarios.append(power_percentage)
        
        return np.array(wind_scenarios)
    
    def _generate_pv_percentage_scenarios(self):
        """生成光伏出力百分比场景"""
        scenarios_per_season = self.n_scenarios // 4
        pv_scenarios = []
        
        seasons = [
            {'day': 80, 'weather_mean': 0.6},   # 春季
            {'day': 172, 'weather_mean': 0.7},  # 夏季
            {'day': 264, 'weather_mean': 0.65}, # 秋季
            {'day': 355, 'weather_mean': 0.5}   # 冬季
        ]
        
        for season in seasons:
            for _ in range(scenarios_per_season):
                daily_profile = self._generate_daily_pv_percentage(
                    season['day'], season['weather_mean']
                )
                pv_scenarios.append(daily_profile)
        
        return np.array(pv_scenarios)
    
    def _generate_wind_speeds(self, mean_speed, std_speed):
        """生成具有相关性的风速序列"""
        k = 2.0  # 威布尔形状参数
        lambda_param = mean_speed / (np.sqrt(np.pi/2))
        
        speeds = np.zeros(self.time_steps)
        speeds[0] = max(0, weibull_min.rvs(k, scale=lambda_param))
        
        # 时间相关性
        for t in range(1, self.time_steps):
            base_change = np.random.normal(0, std_speed * 0.3)
            speeds[t] = (0.8 * speeds[t-1] + 
                        0.2 * weibull_min.rvs(k, scale=lambda_param) + base_change)
            speeds[t] = max(0, speeds[t])
        
        return speeds
    
    def _wind_power_curve_percentage(self, wind_speed):
        """风电功率曲线（返回百分比）"""
        if wind_speed < 3 or wind_speed > 25:
            return 0
        elif wind_speed < 12:
            return ((wind_speed - 3) / 9) ** 3  # 百分比
        else:
            return 1.0  # 100%额定容量
    
    def _generate_daily_pv_percentage(self, day_of_year, weather_mean):
        """生成单日光伏出力百分比"""
        latitude = 32.0  # 默认纬度
        daily_power = np.zeros(self.time_steps)
        
        # 天气因子
        alpha = 2
        beta_param = alpha * (1 - weather_mean) / weather_mean
        weather_factor = beta.rvs(alpha, beta_param)
        
        for hour in range(self.time_steps):
            solar_altitude = self._calculate_solar_altitude(hour, latitude, day_of_year)
            
            if solar_altitude <= 0:
                power_pct = 0
            else:
                # 理论最大出力百分比
                max_power_pct = (solar_altitude / 90) ** 1.5
                # 应用天气影响
                cloud_effect = weather_factor + np.random.normal(0, 0.1)
                cloud_effect = max(0.1, min(1.0, cloud_effect))
                power_pct = max_power_pct * cloud_effect
            
            daily_power[hour] = max(0, min(1.0, power_pct))
        
        return daily_power
    
    def _calculate_solar_altitude(self, hour, latitude, day_of_year):
        """计算太阳高度角"""
        lat_rad = np.radians(latitude)
        declination_rad = 23.45 * np.sin(2 * np.pi * (284 + day_of_year) / 365) * np.pi / 180
        hour_angle_rad = np.radians(15 * (hour - 12))
        
        sin_altitude = (np.sin(lat_rad) * np.sin(declination_rad) + 
                       np.cos(lat_rad) * np.cos(declination_rad) * np.cos(hour_angle_rad))
        sin_altitude = max(-1.0, min(1.0, sin_altitude))
        
        solar_altitude_rad = np.arcsin(sin_altitude)
        return np.degrees(solar_altitude_rad)
    
    def reduce_scenarios_kmeans(self, scenario_data):
        """
        使用k-means聚类进行场景缩减
        scenario_data: [n_scenarios, time_steps] 场景数据
        """
        print(f"使用k-means进行场景缩减: {len(scenario_data)} -> {self.n_clusters}")
        
        # 标准化数据
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(scenario_data)
        
        # k-means聚类
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_data)
        cluster_centers = kmeans.cluster_centers_
        
        # 反标准化得到代表性场景
        representative_scenarios = scaler.inverse_transform(cluster_centers)
        
        # 计算每个聚类的权重（场景数量比例）
        unique, counts = np.unique(labels, return_counts=True)
        weights = counts / len(scenario_data)
        
        # 确保场景在合理范围内 [0, 1]
        representative_scenarios = np.clip(representative_scenarios, 0, 1)
        
        self.reduced_scenarios = {
            'scenarios': representative_scenarios,
            'weights': weights,
            'labels': labels,
            'cluster_centers': cluster_centers
        }
        
        print("场景缩减完成！")
        print(f"各场景权重: {weights}")
        
        return representative_scenarios, weights
    
    def plot_scenario_reduction(self, original_scenarios, reduced_scenarios, weights):
        """绘制场景缩减结果"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 原始场景样本
        time_hours = range(self.time_steps)
        for i in range(min(50, len(original_scenarios))):
            ax1.plot(time_hours, original_scenarios[i], 'b-', alpha=0.1, linewidth=0.5)
        
        ax1.set_title(f'原始场景 ({len(original_scenarios)}个)')
        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('出力百分比')
        ax1.grid(True, alpha=0.3)
        
        # 缩减后的代表性场景
        colors = plt.cm.tab10(np.linspace(0, 1, len(reduced_scenarios)))
        for i, (scenario, weight) in enumerate(zip(reduced_scenarios, weights)):
            ax2.plot(time_hours, scenario, color=colors[i], 
                    linewidth=2, label=f'场景 {i+1} (权重: {weight:.3f})')
        
        ax2.set_title(f'缩减后场景 ({len(reduced_scenarios)}个)')
        ax2.set_xlabel('时间 (小时)')
        ax2.set_ylabel('出力百分比')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('scenario_reduction.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印缩减信息
        self._print_reduction_stats(original_scenarios, reduced_scenarios, weights)
    
    def _print_reduction_stats(self, original, reduced, weights):
        """打印场景缩减统计信息"""
        print("\n场景缩减统计:")
        print("=" * 50)
        print(f"原始场景数: {len(original)}")
        print(f"缩减后场景数: {len(reduced)}")
        print(f"压缩比: {len(original)/len(reduced):.1f}:1")
        
        # 计算统计特性保持情况
        orig_mean = np.mean(original, axis=0)
        redu_mean = np.average(reduced, axis=0, weights=weights)
        
        orig_std = np.std(original, axis=0)
        redu_std = np.sqrt(np.average((reduced - orig_mean)**2, axis=0, weights=weights))
        
        mean_error = np.mean(np.abs(orig_mean - redu_mean))
        std_error = np.mean(np.abs(orig_std - redu_std))
        
        print(f"平均曲线误差: {mean_error:.4f}")
        print(f"标准差误差: {std_error:.4f}")
        
        # 各场景详细信息
        print("\n代表性场景详情:")
        for i, (scenario, weight) in enumerate(zip(reduced, weights)):
            avg_output = np.mean(scenario)
            max_output = np.max(scenario)
            print(f"  场景 {i+1}: 权重={weight:.3f}, 平均出力={avg_output:.3f}, 最大出力={max_output:.3f}")
    
    def save_reduced_scenarios(self, filename='reduced_scenarios.csv'):
        """保存缩减后的场景"""
        if not self.reduced_scenarios:
            print("没有缩减后的场景数据")
            return
        
        scenarios = self.reduced_scenarios['scenarios']
        weights = self.reduced_scenarios['weights']
        
        # 创建DataFrame
        columns = [f'hour_{i:02d}' for i in range(self.time_steps)]
        scenario_df = pd.DataFrame(scenarios, columns=columns)
        scenario_df['weight'] = weights
        scenario_df['scenario_id'] = range(len(scenarios))
        
        # 重新排列列顺序
        cols = ['scenario_id', 'weight'] + columns
        scenario_df = scenario_df[cols]
        
        scenario_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"缩减后场景已保存到: {filename}")
        
        return scenario_df

# 测试场景管理器的使用
def test_scenario_manager():
    """测试场景管理器"""
    print("测试场景管理器...")
    
    # 创建场景管理器
    scenario_mgr = RenewableScenarioManager(
        n_scenarios=200,    # 初始生成200个场景
        time_steps=24,      # 24小时
        n_clusters=10       # 缩减到10个场景
    )
    
    # 生成联合出力百分比场景
    combined_scenarios = scenario_mgr.generate_combined_scenarios_percentage(
        wind_ratio=0.6,  # 风电占比60%
        pv_ratio=0.4     # 光伏占比40%
    )
    
    # 场景缩减
    reduced_scenarios, weights = scenario_mgr.reduce_scenarios_kmeans(combined_scenarios)
    
    # 可视化
    scenario_mgr.plot_scenario_reduction(combined_scenarios, reduced_scenarios, weights)
    
    # 保存场景
    scenario_mgr.save_reduced_scenarios()
    
    return scenario_mgr

if __name__ == "__main__":
    test_scenario_manager()