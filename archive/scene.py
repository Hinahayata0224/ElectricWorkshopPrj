"""
new_energy_scenario_generator.py
新能源出力波动场景生成模块
基于概率模型生成风光出力场景集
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
    def __init__(self, n_scenarios=300, time_steps=24):
        """
        初始化新能源场景生成器
        n_scenarios: 场景数量
        time_steps: 时间步长（24小时）
        """
        self.n_scenarios = n_scenarios
        self.time_steps = time_steps
        self.scenarios = {}
        
    def generate_wind_scenarios(self, rated_capacity, mean_speed=6.0, std_speed=2.0):
        """
        生成风电出力场景
        基于威布尔分布模拟风速，通过功率曲线转换为出力
        
        Parameters:
        rated_capacity: 额定容量 (MW)
        mean_speed: 平均风速 (m/s)
        std_speed: 风速标准差
        """
        print("生成风电出力场景...")
        
        # 威布尔分布参数（形状参数k=2，尺度参数λ基于平均风速）
        k = 10.0  # 形状参数
        lambda_param = mean_speed / np.sqrt(np.pi/2)  # 尺度参数
        
        wind_scenarios = np.zeros((self.n_scenarios, self.time_steps))
        
        for scenario in range(self.n_scenarios):
            # 生成风速序列（考虑时间相关性）
            base_speeds = weibull_min.rvs(k, scale=lambda_param, size=self.time_steps)
            
            # 添加时间相关性（马尔可夫过程）
            speeds = np.zeros(self.time_steps)
            speeds[0] = base_speeds[0]
            for t in range(1, self.time_steps):
                # 简单的自回归模型
                speeds[t] = 0.7 * speeds[t-1] + 0.3 * base_speeds[t] + np.random.normal(0, 0.5)
                speeds[t] = max(0, speeds[t])  # 风速不能为负
            
            # 通过功率曲线转换为出力
            for t in range(self.time_steps):
                wind_scenarios[scenario, t] = self._wind_power_curve(speeds[t], rated_capacity)
        
        self.scenarios['wind'] = {
            'power': wind_scenarios,
            'rated_capacity': rated_capacity,
            'type': 'wind'
        }
        
        return wind_scenarios
    
    def generate_pv_scenarios(self, rated_capacity, latitude=22.0, day_of_year=180):
        """
        生成光伏出力场景
        基于Beta分布模拟光照强度，考虑日变化和天气波动
        
        Parameters:
        rated_capacity: 额定容量 (MW)
        latitude: 纬度（度）
        day_of_year: 年中的第几天
        """
        print("生成光伏出力场景...")
        
        pv_scenarios = np.zeros((self.n_scenarios, self.time_steps))
        
        # 计算日照时长和太阳高度角
        daylight_hours, solar_noon = self._calculate_solar_parameters(latitude, day_of_year)
        
        for scenario in range(self.n_scenarios):
            # 生成天气因子（Beta分布模拟光照强度）
            weather_factor = beta.rvs(2, 5)  # 偏向较低值的分布
            
            for t in range(self.time_steps):
                hour = t
                # 计算太阳高度角影响
                solar_factor = self._solar_profile(hour, daylight_hours, solar_noon)
                
                # 组合影响因素
                clear_sky_power = solar_factor * rated_capacity
                
                # 添加随机波动
                noise = np.random.normal(0, 0.05 * rated_capacity)
                pv_power = weather_factor * clear_sky_power + noise
                pv_power = max(0, min(rated_capacity, pv_power))  # 限制在[0, 额定容量]
                
                pv_scenarios[scenario, t] = pv_power
        
        self.scenarios['pv'] = {
            'power': pv_scenarios,
            'rated_capacity': rated_capacity,
            'type': 'pv'
        }
        
        return pv_scenarios
    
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
    
    def _calculate_solar_parameters(self, latitude, day_of_year):
        """计算太阳能参数"""
        # 简化的日照计算
        declination = 23.45 * np.sin(2 * np.pi * (284 + day_of_year) / 365)
        daylight_hours = 12 + 2 * np.arcsin(np.tan(np.radians(latitude)) *
                                           np.tan(np.radians(declination))) / (15 * np.pi/180)
        # daylight_hours = max(6, min(18, daylight_hours))  # 限制在6-18小时
        
        solar_noon = 12  # 正午12点
        
        return daylight_hours, solar_noon
    
    def _solar_profile(self, hour, daylight_hours, solar_noon):
        """太阳光照强度日分布"""
        if hour < (solar_noon - daylight_hours/2) or hour > (solar_noon + daylight_hours/2):
            return 0
        
        # 余弦形状的日分布
        relative_hour = hour - solar_noon
        max_angle = daylight_hours / 2 * 15 * np.pi / 180  # 最大太阳角度
        current_angle = abs(relative_hour) * 15 * np.pi / 180
        
        if current_angle > max_angle:
            return 0
        
        return np.cos(current_angle) / np.cos(max_angle)
    
    def plot_scenarios(self, scenario_type='wind', show_statistics=True):
        """可视化场景集"""
        if scenario_type not in self.scenarios:
            print(f"未找到{scenario_type}类型的场景")
            return
        
        data = self.scenarios[scenario_type]
        power_scenarios = data['power']
        rated_capacity = data['rated_capacity']
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 绘制所有场景
        time_hours = range(self.time_steps)
        for i in range(min(20, self.n_scenarios)):  # 最多显示20个场景
            ax1.plot(time_hours, power_scenarios[i, :], 
                    alpha=0.3, linewidth=0.8, color='blue')
        
        # 计算并绘制平均场景
        mean_scenario = np.mean(power_scenarios, axis=0)
        std_scenario = np.std(power_scenarios, axis=0)
        
        ax1.plot(time_hours, mean_scenario, 'r-', linewidth=2, label='平均场景')
        ax1.fill_between(time_hours, 
                        mean_scenario - std_scenario,
                        mean_scenario + std_scenario,
                        alpha=0.2, color='red', label='标准差范围')
        
        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('出力 (MW)')
        ax1.set_title(f'{scenario_type.upper()} 出力场景集 (额定容量: {rated_capacity}MW)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(range(0, self.time_steps, 2))
        
        # 绘制概率分布
        if show_statistics:
            # 选择几个关键时间点展示分布
            key_times = [6, 12, 18]
            colors = ['blue', 'green', 'red']
            
            for i, time_point in enumerate(key_times):
                if time_point < self.time_steps:
                    power_at_time = power_scenarios[:, time_point]
                    ax2.hist(power_at_time, bins=20, alpha=0.6, 
                            color=colors[i], label=f'第{time_point}小时')
            
            ax2.set_xlabel('出力 (MW)')
            ax2.set_ylabel('频率')
            ax2.set_title('关键时间点出力概率分布')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{scenario_type}_scenarios.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印统计信息
        self._print_scenario_statistics(scenario_type)
    
    def _print_scenario_statistics(self, scenario_type):
        """打印场景统计信息"""
        data = self.scenarios[scenario_type]
        power_scenarios = data['power']
        rated_capacity = data['rated_capacity']
        
        print(f"\n{scenario_type.upper()} 场景统计信息:")
        print("=" * 50)
        print(f"场景数量: {self.n_scenarios}")
        print(f"额定容量: {rated_capacity} MW")
        print(f"平均出力: {np.mean(power_scenarios):.2f} MW")
        print(f"出力标准差: {np.std(power_scenarios):.2f} MW")
        print(f"最小出力: {np.min(power_scenarios):.2f} MW")
        print(f"最大出力: {np.max(power_scenarios):.2f} MW")
        print(f"容量因子: {np.mean(power_scenarios)/rated_capacity*100:.1f}%")
        
        # 计算每个时间点的变异系数
        hourly_cv = np.std(power_scenarios, axis=0) / np.mean(power_scenarios, axis=0)
        print(f"平均变异系数: {np.mean(hourly_cv):.3f}")
    
    def save_scenarios(self, filename_prefix='renewable_scenarios'):
        """保存场景数据到文件"""
        for scenario_type, data in self.scenarios.items():
            filename = f"{filename_prefix}_{scenario_type}.csv"
            power_data = data['power']
            
            # 创建DataFrame
            columns = [f'hour_{i}' for i in range(self.time_steps)]
            scenario_df = pd.DataFrame(power_data, columns=columns)
            scenario_df['scenario_id'] = range(self.n_scenarios)
            scenario_df['rated_capacity'] = data['rated_capacity']
            scenario_df['type'] = data['type']
            
            # 重新排列列顺序
            cols = ['scenario_id', 'rated_capacity', 'type'] + columns
            scenario_df = scenario_df[cols]
            
            scenario_df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"{scenario_type.upper()}场景已保存到: {filename}")
    
    def get_scenario_weights(self, method='equal'):
        """
        获取场景权重
        method: 'equal' - 等权重, 'probability' - 基于概率的权重
        """
        if method == 'equal':
            return np.ones(self.n_scenarios) / self.n_scenarios
        else:
            # 这里可以实现基于概率的权重分配
            # 暂时返回等权重
            return np.ones(self.n_scenarios) / self.n_scenarios

# 使用示例
def main():
    """主函数 - 测试场景生成"""
    print("新能源出力场景生成测试")
    print("=" * 50)
    
    # 创建场景生成器
    generator = RenewableScenarioGenerator(n_scenarios=100, time_steps=24)
    
    # 生成风电场景
    wind_scenarios = generator.generate_wind_scenarios(
        rated_capacity=2.0,  # 2MW风机
        mean_speed=6.0,      # 平均风速6m/s
        std_speed=2.0        # 风速标准差
    )
    
    # 生成光伏场景
    pv_scenarios = generator.generate_pv_scenarios(
        rated_capacity=1.5,  # 1.5MW光伏
        latitude=32.0,       # 纬度32度
        day_of_year=180      # 年中第180天（夏季）
    )
    
    # 可视化场景
    generator.plot_scenarios('wind')
    generator.plot_scenarios('pv')
    
    # 保存场景数据
    generator.save_scenarios()
    
    print("\n场景生成完成！")

if __name__ == "__main__":
    main()