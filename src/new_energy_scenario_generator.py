"""
new_energy_scenario_generator.py

"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import beta, weibull_min, norm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class RenewableScenarioGenerator:
    def __init__(self, n_scenarios=2000, time_steps=24):
        """
        初始化新能源场景生成器
        n_scenarios: 场景数量
        time_steps: 时间步长（24小时）
        """
        self.n_scenarios = n_scenarios
        self.time_steps = time_steps
        self.scenarios = {}
        
    def generate_wind_scenarios(self, rated_capacity, location_params=None):
        """
        生成风电出力场景 - 考虑季节变化
        
        Parameters:
        rated_capacity: 额定容量 (MW)
        location_params: 地理位置参数，包含不同季节的风速特性
        """
        print("生成风电出力场景（考虑季节变化）...")
        
        if location_params is None:
            # 默认参数（中国典型地区）
            location_params = {
                'spring': {'mean_speed': 8.0, 'std_speed': 4.0, 'weibull_k': 2.5},
                'summer': {'mean_speed': 6.0, 'std_speed': 5.8, 'weibull_k': 2.3},
                'autumn': {'mean_speed': 7.5, 'std_speed': 4.2, 'weibull_k': 2.6},
                'winter': {'mean_speed': 10.0, 'std_speed': 4.5, 'weibull_k': 2.7}
            }
        
        # 为每个季节生成场景
        seasons = ['spring', 'summer', 'autumn', 'winter']
        scenarios_per_season = self.n_scenarios // 4
        
        wind_scenarios = []
        
        for season in seasons:
            params = location_params[season]
            k = params['weibull_k']
            lambda_param = params['mean_speed'] / (np.sqrt(np.pi/2))  # 威布尔尺度参数
            
            for scenario in range(scenarios_per_season):
                # 生成具有时间相关性的风速序列
                speeds = self._generate_correlated_wind_speeds(
                    k, lambda_param, params['std_speed']
                )
                
                # 转换为出力
                power_curve = [self._wind_power_curve(speed, rated_capacity) for speed in speeds]
                wind_scenarios.append(power_curve)
        
        # 转换为numpy数组
        wind_scenarios = np.array(wind_scenarios)
        
        self.scenarios['wind'] = {
            'power': wind_scenarios,
            'rated_capacity': rated_capacity,
            'type': 'wind',
            'seasons': seasons
        }
        
        return wind_scenarios
    
    def generate_pv_scenarios(self, rated_capacity, latitude=23.0, longitude=118.0):
        """
        生成光伏出力场景 - 修复版本，考虑全年变化
        
        Parameters:
        rated_capacity: 额定容量 (MW)
        latitude: 纬度（度）
        longitude: 经度（度）
        """
        print("生成光伏出力场景（全年扫描）...")
        
        # 为不同季节生成场景
        seasons = [
            {'name': 'spring', 'day': 80, 'weather_factor_mean': 0.6},
            {'name': 'summer', 'day': 172, 'weather_factor_mean': 0.7},
            {'name': 'autumn', 'day': 264, 'weather_factor_mean': 0.65},
            {'name': 'winter', 'day': 355, 'weather_factor_mean': 0.5}
        ]
        
        scenarios_per_season = self.n_scenarios // 4
        pv_scenarios = []
        
        for season in seasons:
            for scenario in range(scenarios_per_season):
                daily_profile = self._generate_daily_pv_profile(
                    rated_capacity, latitude, season['day'], season['weather_factor_mean']
                )
                pv_scenarios.append(daily_profile)
        
        # 转换为numpy数组
        pv_scenarios = np.array(pv_scenarios)
        
        self.scenarios['pv'] = {
            'power': pv_scenarios,
            'rated_capacity': rated_capacity,
            'type': 'pv',
            'seasons': [s['name'] for s in seasons]
        }
        
        return pv_scenarios
    
    def _generate_correlated_wind_speeds(self, k, lambda_param, std_speed):
        """生成具有时间相关性的风速序列"""
        speeds = np.zeros(self.time_steps)
        
        # 初始风速
        speeds[0] = max(0, weibull_min.rvs(k, scale=lambda_param))
        
        # 马尔可夫过程生成后续风速
        for t in range(1, self.time_steps):
            # 自回归模型 + 随机波动
            base_change = np.random.normal(0, std_speed * 0.3)
            speeds[t] = 0.8 * speeds[t-1] + 0.2 * weibull_min.rvs(k, scale=lambda_param) + base_change
            speeds[t] = max(0, speeds[t])  # 风速不能为负
        
        return speeds
    
    def _generate_daily_pv_profile(self, rated_capacity, latitude, day_of_year, weather_factor_mean):
        """生成单日光伏出力曲线 - 修复版本"""
        # 计算日照参数
        daylight_hours, sunrise, sunset, solar_noon = self._calculate_solar_parameters(latitude, day_of_year)
        
        daily_power = np.zeros(self.time_steps)
        
        # 生成天气因子（Beta分布）
        alpha = 2
        beta_param = alpha * (1 - weather_factor_mean) / weather_factor_mean
        weather_factor = beta.rvs(alpha, beta_param)
        
        for hour in range(self.time_steps):
            # 计算太阳高度角
            solar_altitude = self._calculate_solar_altitude(hour, latitude, day_of_year)
            
            if solar_altitude <= 0:
                # 夜间或无日照
                power = 0
            else:
                # 计算理论最大出力（考虑太阳高度角）
                max_power = 1.2 * rated_capacity * (solar_altitude / 90) ** 1.5  # 非线性关系
                
                # 应用天气因子和随机波动
                cloud_effect = weather_factor + np.random.normal(0, 0.1)
                cloud_effect = max(0.1, min(1.0, cloud_effect))  # 限制在合理范围
                
                power = max_power * cloud_effect
                power = min(rated_capacity, power)  # 不超过额定容量
            
            daily_power[hour] = max(0, power)
        
        return daily_power
    
    def _calculate_solar_parameters(self, latitude, day_of_year):
        """计算太阳能参数 - 修复版本"""
        # 计算太阳赤纬（弧度）
        declination_rad = 23.45 * np.sin(2 * np.pi * (284 + day_of_year) / 365) * np.pi / 180
        
        # 计算日照时长（小时）
        lat_rad = np.radians(latitude)
        cos_omega = -np.tan(lat_rad) * np.tan(declination_rad)
        cos_omega = max(-1.0, min(1.0, cos_omega))  # 防止数值误差
        
        omega = np.arccos(cos_omega)  # 日落时角
        daylight_hours = 2 * omega * 12 / np.pi  # 转换为小时
        
        # 日出日落时间
        sunrise = 12 - daylight_hours / 2
        sunset = 12 + daylight_hours / 2
        solar_noon = 12
        
        return daylight_hours, sunrise, sunset, solar_noon
    
    def _calculate_solar_altitude(self, hour, latitude, day_of_year):
        """计算太阳高度角（度）"""
        lat_rad = np.radians(latitude)
        
        # 太阳赤纬（弧度）
        declination_rad = 23.45 * np.sin(2 * np.pi * (284 + day_of_year) / 365) * np.pi / 180
        
        # 时角（弧度）- 正午为0，每小时15度
        hour_angle_rad = np.radians(15 * (hour - 12))
        
        # 太阳高度角计算
        sin_altitude = (np.sin(lat_rad) * np.sin(declination_rad) + 
                       np.cos(lat_rad) * np.cos(declination_rad) * np.cos(hour_angle_rad))
        sin_altitude = max(-1.0, min(1.0, sin_altitude))  # 防止数值误差
        
        solar_altitude_rad = np.arcsin(sin_altitude)
        solar_altitude_deg = np.degrees(solar_altitude_rad)
        
        return max(0, solar_altitude_deg)  # 确保非负
    
    def _wind_power_curve(self, wind_speed, rated_capacity):
        """
        风电功率曲线
        cut-in: 3m/s, rated: 12m/s, cut-out: 25m/s
        """
        if wind_speed < 3 or wind_speed > 25:
            return 0
        elif wind_speed < 12:
            # 立方关系
            return rated_capacity * ((wind_speed - 3) / 9) ** 3
        else:
            return rated_capacity
    
    def plot_scenarios(self, scenario_type='wind', show_seasonal=True):
        """可视化场景集 - 增强版本"""
        if scenario_type not in self.scenarios:
            print(f"未找到{scenario_type}类型的场景")
            return
        
        data = self.scenarios[scenario_type]
        power_scenarios = data['power']
        if scenario_type == 'combined':
            rated_capacity = data['total_capacity']
        else:
            rated_capacity = data['rated_capacity']
        
        if show_seasonal and 'seasons' in data:
            # 按季节绘制子图
            seasons = data['seasons']
            n_seasons = len(seasons)
            scenarios_per_season = len(power_scenarios) // n_seasons
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
            
            for i, season in enumerate(seasons):
                if i < len(axes):
                    start_idx = i * scenarios_per_season
                    end_idx = (i + 1) * scenarios_per_season
                    seasonal_scenarios = power_scenarios[start_idx:end_idx]
                    
                    # 绘制该季节的场景
                    time_hours = range(self.time_steps)
                    for j in range(min(50, len(seasonal_scenarios))):
                        axes[i].plot(time_hours, seasonal_scenarios[j], 
                                   alpha=0.4, linewidth=1, color=f'C{i}')
                    
                    # 计算季节平均
                    seasonal_mean = np.mean(seasonal_scenarios, axis=0)
                    axes[i].plot(time_hours, seasonal_mean, 'k-', linewidth=2, label='平均曲线')
                    
                    axes[i].set_title(f'{season.capitalize()} - {scenario_type.upper()}出力')
                    axes[i].set_xlabel('时间 (小时)')
                    axes[i].set_ylabel('出力 (MW)')
                    axes[i].grid(True, alpha=0.3)
                    axes[i].legend()
                    axes[i].set_ylim(0, rated_capacity * 1.1)
            
            plt.tight_layout()
            plt.savefig(f'{scenario_type}_seasonal_scenarios.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 总体统计图
        self._plot_overall_statistics(scenario_type, power_scenarios, rated_capacity)
        
        # 打印详细统计信息
        self._print_detailed_statistics(scenario_type)
    
    def _plot_overall_statistics(self, scenario_type, power_scenarios, rated_capacity):
        """绘制总体统计图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 所有场景曲线
        time_hours = range(self.time_steps)
        for i in range(min(100, len(power_scenarios))):
            ax1.plot(time_hours, power_scenarios[i], alpha=0.2, linewidth=0.8, color='blue')
        
        # 总体平均和标准差
        overall_mean = np.mean(power_scenarios, axis=0)
        overall_std = np.std(power_scenarios, axis=0)
        
        ax1.plot(time_hours, overall_mean, 'r-', linewidth=2, label='总体平均')
        ax1.fill_between(time_hours, 
                        overall_mean - overall_std,
                        overall_mean + overall_std,
                        alpha=0.3, color='red', label='±1标准差')
        
        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('出力 (MW)')
        ax1.set_title(f'{scenario_type.upper()} 全部场景出力曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 出力分布直方图
        all_powers = power_scenarios.flatten()
        ax2.hist(all_powers, bins=50, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(np.mean(all_powers), color='red', linestyle='--', linewidth=2, 
                   label=f'平均: {np.mean(all_powers):.2f} MW')
        ax2.set_xlabel('出力 (MW)')
        ax2.set_ylabel('频率')
        ax2.set_title(f'{scenario_type.upper()} 出力概率分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{scenario_type}_overall_statistics.png', dpi=300, bbox_inches='tight')
        plt.show()

    def _print_detailed_statistics(self, scenario_type):
        """打印详细统计信息"""
        data = self.scenarios[scenario_type]
        power_scenarios = data['power']

        print(f"\n{scenario_type.upper()} 详细统计信息:")
        print("=" * 60)
        print(f"总场景数量: {len(power_scenarios)}")
        print(f"平均出力: {np.mean(power_scenarios):.3f} MW")
        print(f"出力标准差: {np.std(power_scenarios):.3f} MW")
        print(f"最小出力: {np.min(power_scenarios):.3f} MW")
        print(f"最大出力: {np.max(power_scenarios):.3f} MW")

        # 零出力概率
        zero_power_prob = np.sum(power_scenarios == 0) / power_scenarios.size * 100
        print(f"零出力概率: {zero_power_prob:.2f}%")

        # 分季节统计（如果有）
        if 'seasons' in data:
            seasons = data['seasons']
            scenarios_per_season = len(power_scenarios) // len(seasons)

            print(f"\n分季节统计:")
            for i, season in enumerate(seasons):
                start_idx = i * scenarios_per_season
                end_idx = (i + 1) * scenarios_per_season
                seasonal_data = power_scenarios[start_idx:end_idx]

                avg_power = np.mean(seasonal_data)
                print(f"  {season.capitalize()}: 平均出力 {avg_power:.3f} MW")

    def generate_annual_scenarios(self, wind_capacity=2.0, pv_capacity=1.5, 
                                latitude=32.0, longitude=118.0):
        """生成全年风光联合场景"""
        print("生成全年风光联合出力场景...")
        
        # 生成风电场景
        wind_scenarios = self.generate_wind_scenarios(wind_capacity)
        
        # 生成光伏场景  
        pv_scenarios = self.generate_pv_scenarios(pv_capacity, latitude, longitude)
        
        # 确保场景数量一致
        min_scenarios = min(len(wind_scenarios), len(pv_scenarios))
        wind_scenarios = wind_scenarios[:min_scenarios]
        pv_scenarios = pv_scenarios[:min_scenarios]
        
        # 计算联合出力
        combined_scenarios = wind_scenarios + pv_scenarios
        
        self.scenarios['combined'] = {
            'power': combined_scenarios,
            'wind_capacity': wind_capacity,
            'pv_capacity': pv_capacity,
            'total_capacity': wind_capacity + pv_capacity,
            'type': 'combined'
        }
        
        return combined_scenarios
    
    def save_scenarios(self, filename_prefix='renewable_scenarios'):
        """保存场景数据到文件"""
        for scenario_type, data in self.scenarios.items():
            filename = f"{filename_prefix}_{scenario_type}.csv"
            power_data = data['power']
            
            # 创建DataFrame
            columns = [f'hour_{i:02d}' for i in range(self.time_steps)]
            scenario_df = pd.DataFrame(power_data, columns=columns)
            
            # 添加元数据
            scenario_df['scenario_id'] = range(len(power_data))
            scenario_df['rated_capacity'] = data.get('rated_capacity', 
                                                   data.get('total_capacity', 0))
            scenario_df['type'] = data['type']
            
            # 如果是分季节的，添加季节信息
            if 'seasons' in data:
                seasons = data['seasons']
                scenarios_per_season = len(power_data) // len(seasons)
                season_col = []
                for i, season in enumerate(seasons):
                    season_col.extend([season] * scenarios_per_season)
                # 确保长度匹配
                scenario_df['season'] = season_col[:len(power_data)]
            
            # 重新排列列顺序
            meta_cols = ['scenario_id', 'rated_capacity', 'type']
            if 'season' in scenario_df.columns:
                meta_cols.append('season')
            
            scenario_df = scenario_df[meta_cols + columns]
            
            scenario_df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"{scenario_type.upper()}场景已保存到: {filename}")

# 使用示例和测试
def main():
    """主函数 - 测试修复后的场景生成"""
    print("新能源出力场景生成测试（修复版本）")
    print("=" * 60)
    
    # 创建场景生成器
    generator = RenewableScenarioGenerator(n_scenarios=100, time_steps=24)
    
    # 生成风电场景（考虑季节变化）
    print("\n1. 生成风电场景...")
    wind_scenarios = generator.generate_wind_scenarios(rated_capacity=2.0)
    
    # 生成光伏场景（全年扫描）
    print("\n2. 生成光伏场景...")
    pv_scenarios = generator.generate_pv_scenarios(
        rated_capacity=1.5, 
        latitude=32.0,  # 南京纬度
        longitude=118.0
    )
    
    # 生成风光联合场景
    print("\n3. 生成风光联合场景...")
    combined_scenarios = generator.generate_annual_scenarios(
        wind_capacity=2.0,
        pv_capacity=1.5,
        latitude=32.0
    )
    
    # 可视化所有场景
    print("\n4. 可视化场景...")
    generator.plot_scenarios('wind', show_seasonal=True)
    generator.plot_scenarios('pv', show_seasonal=True)
    generator.plot_scenarios('combined', show_seasonal=False)
    
    # 保存场景数据
    print("\n5. 保存场景数据...")
    generator.save_scenarios()
    
    print("\n场景生成完成！")
    print("生成的文件包括:")
    print("  - 风电场景曲线和统计图")
    print("  - 光伏场景曲线和统计图") 
    print("  - 风光联合场景曲线和统计图")
    print("  - 所有场景的CSV数据文件")

if __name__ == "__main__":
    main()