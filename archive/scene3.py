"""
new_energy_scenario_generator_percentage.py
新能源出力波动场景生成模块 - 容量百分比版本 + 场景缩减
支持全年扫描和正确的光伏出力计算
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

    def generate_wind_scenarios(self, location_params=None):
        """
        生成风电出力场景 - 容量百分比形式

        Parameters:
        location_params: 地理位置参数，包含不同季节的风速特性
        """
        print("生成风电出力场景（容量百分比）...")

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
            lambda_param = params['mean_speed'] / (np.sqrt(np.pi / 2))  # 威布尔尺度参数

            for scenario in range(scenarios_per_season):
                # 生成具有时间相关性的风速序列
                speeds = self._generate_correlated_wind_speeds(
                    k, lambda_param, params['std_speed']
                )

                # 转换为出力百分比
                power_ratios = [self._wind_power_curve_ratio(speed) for speed in speeds]
                wind_scenarios.append(power_ratios)

        # 转换为numpy数组
        wind_scenarios = np.array(wind_scenarios)

        self.scenarios['wind'] = {
            'power': wind_scenarios,
            'type': 'wind',
            'seasons': seasons,
            'capacity_form': 'percentage'  # 标识为百分比形式
        }

        return wind_scenarios

    def generate_pv_scenarios(self, latitude=23.0, longitude=118.0):
        """
        生成光伏出力场景 - 容量百分比形式

        Parameters:
        latitude: 纬度（度）
        longitude: 经度（度）
        """
        print("生成光伏出力场景（容量百分比）...")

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
                daily_profile = self._generate_daily_pv_profile_ratio(
                    latitude, season['day'], season['weather_factor_mean']
                )
                pv_scenarios.append(daily_profile)

        # 转换为numpy数组
        pv_scenarios = np.array(pv_scenarios)

        self.scenarios['pv'] = {
            'power': pv_scenarios,
            'type': 'pv',
            'seasons': [s['name'] for s in seasons],
            'capacity_form': 'percentage'
        }

        return pv_scenarios

    def generate_annual_scenarios(self, wind_capacity=2.0, pv_capacity=1.5,
                                  latitude=32.0, longitude=118.0):
        """
        生成全年风光联合场景
        返回值为相对于总容量的百分比
        """
        print("生成全年风光联合出力场景...")

        # 生成风电场景（百分比）
        wind_scenarios = self.generate_wind_scenarios()

        # 生成光伏场景（百分比）
        pv_scenarios = self.generate_pv_scenarios(latitude, longitude)

        # 确保场景数量一致
        min_scenarios = min(len(wind_scenarios), len(pv_scenarios))
        wind_scenarios = wind_scenarios[:min_scenarios]
        pv_scenarios = pv_scenarios[:min_scenarios]

        # 计算联合出力（转换为绝对功率后相加，再转换为总容量百分比）
        total_capacity = wind_capacity + pv_capacity
        wind_abs = wind_scenarios * wind_capacity
        pv_abs = pv_scenarios * pv_capacity

        # 联合出力百分比 = (风电绝对功率 + 光伏绝对功率) / 总容量
        combined_scenarios = (wind_abs + pv_abs) / total_capacity

        self.scenarios['combined'] = {
            'power': combined_scenarios,
            'wind_capacity': wind_capacity,
            'pv_capacity': pv_capacity,
            'total_capacity': total_capacity,
            'type': 'combined',
            'capacity_form': 'percentage'
        }

        return combined_scenarios

    def _generate_correlated_wind_speeds(self, k, lambda_param, std_speed):
        """生成具有时间相关性的风速序列"""
        speeds = np.zeros(self.time_steps)

        # 初始风速
        speeds[0] = max(0, weibull_min.rvs(k, scale=lambda_param))

        # 马尔可夫过程生成后续风速
        for t in range(1, self.time_steps):
            # 自回归模型 + 随机波动
            base_change = np.random.normal(0, std_speed * 0.3)
            speeds[t] = 0.8 * speeds[t - 1] + 0.2 * weibull_min.rvs(k, scale=lambda_param) + base_change
            speeds[t] = max(0, speeds[t])  # 风速不能为负

        return speeds

    def _generate_daily_pv_profile_ratio(self, latitude, day_of_year, weather_factor_mean):
        """生成单日光伏出力曲线 - 返回容量百分比"""
        # 计算日照参数
        daylight_hours, sunrise, sunset, solar_noon = self._calculate_solar_parameters(latitude, day_of_year)

        daily_power_ratio = np.zeros(self.time_steps)

        # 生成天气因子（Beta分布）
        alpha = 2
        beta_param = alpha * (1 - weather_factor_mean) / weather_factor_mean
        weather_factor = beta.rvs(alpha, beta_param)

        for hour in range(self.time_steps):
            # 计算太阳高度角
            solar_altitude = self._calculate_solar_altitude(hour, latitude, day_of_year)

            if solar_altitude <= 0:
                # 夜间
                power_ratio = 0
            else:
                # 计算理论最大出力比例（考虑太阳高度角）
                max_power_ratio = 1.2 * (solar_altitude / 90) ** 1.5
                max_power_ratio = min(1.0, max_power_ratio)  # 限制不超过100%

                # 应用天气因子和随机波动
                cloud_effect = weather_factor + np.random.normal(0, 0.1)
                cloud_effect = max(0.1, min(1.0, cloud_effect))

                power_ratio = max_power_ratio * cloud_effect
                power_ratio = min(1.0, power_ratio)  # 再次限制

            daily_power_ratio[hour] = max(0, power_ratio)

        return daily_power_ratio

    def _calculate_solar_parameters(self, latitude, day_of_year):
        """计算太阳能参数"""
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

    def _wind_power_curve_ratio(self, wind_speed):
        """
        风电功率曲线 - 返回额定容量的比例
        cut-in: 3m/s, rated: 12m/s, cut-out: 25m/s
        """
        if wind_speed < 3 or wind_speed > 25:
            return 0.0
        elif wind_speed < 12:
            # 立方关系
            return ((wind_speed - 3) / 9) ** 3
        else:
            return 1.0

    def reduce_scenarios(self, scenario_type, n_reduced, method='kmeans', **kwargs):
        """
        场景缩减主方法

        Parameters:
        scenario_type: 场景类型 ('wind', 'pv', 'combined')
        n_reduced: 缩减后的场景数量
        method: 缩减方法 ('kmeans', 'forward_selection', 'backward_reduction')
        """
        if scenario_type not in self.scenarios:
            print(f"未找到{scenario_type}类型的场景")
            return None

        print(f"正在对 {scenario_type} 场景进行缩减，方法: {method}...")

        if method == 'kmeans':
            return self._reduce_scenarios_kmeans(scenario_type, n_reduced, **kwargs)
        elif method == 'forward_selection':
            return self._reduce_scenarios_forward(scenario_type, n_reduced, **kwargs)
        elif method == 'backward_reduction':
            return self._reduce_scenarios_backward(scenario_type, n_reduced, **kwargs)
        else:
            raise ValueError(f"不支持的缩减方法: {method}")

    def _reduce_scenarios_kmeans(self, scenario_type, n_clusters, random_state=42):
        """
        基于K-means聚类的场景缩减
        选择每个聚类中距离中心最近的实际场景
        """
        from sklearn.cluster import KMeans

        data = self.scenarios[scenario_type]['power'].copy()

        # 执行K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        kmeans.fit(data)

        # 找到每个聚类中最近的实际场景
        reduced_scenarios = []
        selected_indices = []

        for i in range(n_clusters):
            cluster_mask = kmeans.labels_ == i
            cluster_data = data[cluster_mask]
            center = kmeans.cluster_centers_[i]

            # 计算欧氏距离
            distances = np.linalg.norm(cluster_data - center, axis=1)
            nearest_idx = np.argmin(distances)

            # 添加选中的场景
            reduced_scenarios.append(cluster_data[nearest_idx])

            # 记录原始索引
            original_idx = np.where(cluster_mask)[0][nearest_idx]
            selected_indices.append(original_idx)

        reduced_scenarios = np.array(reduced_scenarios)

        # 保存缩减后的场景
        reduced_key = f'{scenario_type}_reduced'
        self.scenarios[reduced_key] = {
            'power': reduced_scenarios,
            'original_type': scenario_type,
            'n_original': len(data),
            'n_reduced': n_clusters,
            'selected_indices': selected_indices,
            'method': 'kmeans',
            **{k: v for k, v in self.scenarios[scenario_type].items() if k != 'power'}
        }

        print(f"  从 {len(data)} 个场景缩减到 {n_clusters} 个场景")
        print(f"  选中场景索引: {selected_indices}")

        return reduced_scenarios, selected_indices

    def _reduce_scenarios_forward(self, scenario_type, n_reduced, distance_metric='euclidean'):
        """
        前向场景选择法
        逐步选择能最好代表整体场景集的场景
        """
        from scipy.spatial.distance import cdist

        data = self.scenarios[scenario_type]['power'].copy()
        n_original = len(data)

        # 初始化：选择与其他场景平均距离最大的场景作为第一个
        distances = cdist(data, data, metric=distance_metric)
        avg_distances = distances.sum(axis=1) / (n_original - 1)
        first_idx = np.argmax(avg_distances)

        selected_indices = [first_idx]
        remaining_indices = list(set(range(n_original)) - {first_idx})

        # 前向选择
        while len(selected_indices) < n_reduced:
            min_distances = np.full(len(remaining_indices), np.inf)

            for i, idx in enumerate(remaining_indices):
                # 计算该场景到已选场景的最小距离
                dist_to_selected = cdist([data[idx]], data[selected_indices], metric=distance_metric)
                min_distances[i] = dist_to_selected.min()

            # 选择最小距离最大的场景（最能补充已有场景集）
            next_idx_pos = np.argmax(min_distances)
            next_idx = remaining_indices[next_idx_pos]

            selected_indices.append(next_idx)
            remaining_indices.pop(next_idx_pos)

        reduced_scenarios = data[selected_indices]

        # 保存缩减后的场景
        reduced_key = f'{scenario_type}_reduced'
        self.scenarios[reduced_key] = {
            'power': reduced_scenarios,
            'original_type': scenario_type,
            'n_original': n_original,
            'n_reduced': n_reduced,
            'selected_indices': selected_indices,
            'method': 'forward_selection',
            **{k: v for k, v in self.scenarios[scenario_type].items() if k != 'power'}
        }

        print(f"  从 {n_original} 个场景缩减到 {n_reduced} 个场景")
        print(f"  选中场景索引: {selected_indices}")

        return reduced_scenarios, selected_indices

    def _reduce_scenarios_backward(self, scenario_type, n_reduced, distance_metric='euclidean'):
        """
        后向场景缩减法
        逐步删除对场景集影响最小的场景
        """
        from scipy.spatial.distance import cdist

        data = self.scenarios[scenario_type]['power'].copy()
        n_original = len(data)

        # 初始化距离矩阵
        distances = cdist(data, data, metric=distance_metric)
        current_indices = list(range(n_original))

        # 后向删除
        while len(current_indices) > n_reduced:
            # 计算每个场景被删除后对其他场景的影响
            deletion_impact = np.zeros(len(current_indices))

            for i, idx in enumerate(current_indices):
                # 模拟删除该索引
                temp_indices = current_indices.copy()
                temp_indices.pop(i)

                # 计算剩余场景到其最近场景的最大距离（覆盖范围）
                temp_distances = distances[np.ix_(temp_indices, temp_indices)]
                max_min_dist = np.max(np.min(temp_distances, axis=1))
                deletion_impact[i] = max_min_dist

            # 删除影响最小的场景（即删除后对其他场景的影响最小）
            idx_to_remove = np.argmin(deletion_impact)
            current_indices.pop(idx_to_remove)

        selected_indices = current_indices
        reduced_scenarios = data[selected_indices]

        # 保存缩减后的场景
        reduced_key = f'{scenario_type}_reduced'
        self.scenarios[reduced_key] = {
            'power': reduced_scenarios,
            'original_type': scenario_type,
            'n_original': n_original,
            'n_reduced': n_reduced,
            'selected_indices': selected_indices,
            'method': 'backward_reduction',
            **{k: v for k, v in self.scenarios[scenario_type].items() if k != 'power'}
        }

        print(f"  从 {n_original} 个场景缩减到 {n_reduced} 个场景")
        print(f"  保留场景索引: {selected_indices}")

        return reduced_scenarios, selected_indices

    def evaluate_reduction_quality(self, original_type, reduced_type=None):
        """
        评估场景缩减质量
        比较原始场景集和缩减后场景集的统计特性
        """
        if reduced_type is None:
            reduced_type = f'{original_type}_reduced'

        if original_type not in self.scenarios or reduced_type not in self.scenarios:
            print("场景类型不存在")
            return

        original_data = self.scenarios[original_type]['power']
        reduced_data = self.scenarios[reduced_type]['power']

        print(f"\n场景缩减质量评估 ({original_type}):")
        print("=" * 60)

        # 基本统计量
        stats = {
            '均值': (np.mean(original_data, axis=0), np.mean(reduced_data, axis=0)),
            '标准差': (np.std(original_data, axis=0), np.std(reduced_data, axis=0)),
            '最小值': (np.min(original_data), np.min(reduced_data)),
            '最大值': (np.max(original_data), np.max(reduced_data)),
        }

        for name, (orig, red) in stats.items():
            orig_mean = np.mean(orig)
            red_mean = np.mean(red)
            error = abs((red_mean - orig_mean) / orig_mean * 100) if orig_mean != 0 else 0
            print(f"  {name}: 原始={orig_mean:.4f}, 缩减={red_mean:.4f}, 误差={error:.2f}%")

        # 零出力概率
        orig_zero_prob = np.sum(original_data == 0) / original_data.size * 100
        red_zero_prob = np.sum(reduced_data == 0) / reduced_data.size * 100
        print(f"  零出力概率: 原始={orig_zero_prob:.2f}%, 缩减={red_zero_prob:.2f}%")

        return stats

    def plot_scenarios(self, scenario_type='wind', show_seasonal=True, show_percentage=True):
        """可视化场景集 - 支持百分比显示"""
        if scenario_type not in self.scenarios:
            print(f"未找到{scenario_type}类型的场景")
            return

        data = self.scenarios[scenario_type]
        power_scenarios = data['power']
        is_percentage = data.get('capacity_form', 'percentage') == 'percentage'

        # 确定y轴范围
        if is_percentage and show_percentage:
            y_max = 110  # 百分比形式最大110%
            y_label = '出力 (%)'
        else:
            y_max = 1.1
            y_label = '出力 (%)'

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
                        values = seasonal_scenarios[j] * 100 if is_percentage and show_percentage else \
                        seasonal_scenarios[j]
                        axes[i].plot(time_hours, values,
                                     alpha=0.4, linewidth=1, color=f'C{i}')

                    # 计算季节平均
                    seasonal_mean = np.mean(seasonal_scenarios, axis=0)
                    mean_values = seasonal_mean * 100 if is_percentage and show_percentage else seasonal_mean
                    axes[i].plot(time_hours, mean_values, 'k-', linewidth=2, label='平均曲线')

                    axes[i].set_title(f'{season.capitalize()} - {scenario_type.upper()}出力')
                    axes[i].set_xlabel('时间 (小时)')
                    axes[i].set_ylabel(y_label)
                    axes[i].grid(True, alpha=0.3)
                    axes[i].legend()
                    axes[i].set_ylim(0, y_max)

            plt.tight_layout()
            plt.savefig(f'{scenario_type}_seasonal_scenarios.png', dpi=300, bbox_inches='tight')
            plt.show()

        # 总体统计图
        self._plot_overall_statistics(scenario_type, power_scenarios, y_max, y_label, show_percentage)

        # 打印详细统计信息
        self._print_detailed_statistics(scenario_type)

    def _plot_overall_statistics(self, scenario_type, power_scenarios, y_max, y_label, show_percentage=True):
        """绘制总体统计图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        is_percentage = self.scenarios[scenario_type].get('capacity_form', 'percentage') == 'percentage'

        # 所有场景曲线
        time_hours = range(self.time_steps)
        for i in range(min(100, len(power_scenarios))):
            values = power_scenarios[i] * 100 if is_percentage and show_percentage else power_scenarios[i]
            ax1.plot(time_hours, values, alpha=1.0, linewidth=0.8, color='blue')

        # 总体平均和标准差
        overall_mean = np.mean(power_scenarios, axis=0)
        overall_std = np.std(power_scenarios, axis=0)

        mean_values = overall_mean * 100 if is_percentage and show_percentage else overall_mean
        std_values = overall_std * 100 if is_percentage and show_percentage else overall_std

        ax1.plot(time_hours, mean_values, 'r-', linewidth=1, label='总体平均')
        ax1.fill_between(time_hours,
                         mean_values - std_values,
                         mean_values + std_values,
                         alpha=0.3, color='red', label='±1标准差')

        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel(y_label)
        ax1.set_title(f'{scenario_type.upper()} 全部场景出力曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 出力分布直方图
        all_powers = power_scenarios.flatten()
        all_values = all_powers * 100 if is_percentage and show_percentage else all_powers

        ax2.hist(all_values, bins=50, alpha=0.7, color='green', edgecolor='black')
        mean_val = np.mean(all_values)
        ax2.axvline(mean_val, color='red', linestyle='--', linewidth=2,
                    label=f'平均: {mean_val:.2f} {y_label.split()[-1].strip("()")}')
        ax2.set_xlabel(y_label)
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
        is_percentage = data.get('capacity_form', 'percentage') == 'percentage'
        unit = '%' if is_percentage else 'MW'

        print(f"\n{scenario_type.upper()} 详细统计信息:")
        print("=" * 60)
        print(f"总场景数量: {len(power_scenarios)}")
        print(f"平均出力: {np.mean(power_scenarios):.3f} {unit}")
        print(f"出力标准差: {np.std(power_scenarios):.3f} {unit}")
        print(f"最小出力: {np.min(power_scenarios):.3f} {unit}")
        print(f"最大出力: {np.max(power_scenarios):.3f} {unit}")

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
                print(f"  {season.capitalize()}: 平均出力 {avg_power:.3f} {unit}")

    def save_scenarios(self, filename_prefix='renewable_scenarios',
                       save_absolute=False, capacities=None):
        """
        保存场景数据到文件

        Parameters:
        save_absolute: 是否同时保存绝对功率值
        capacities: 容量字典，如 {'wind': 2.0, 'pv': 1.5, 'combined': 3.5}
        """
        for scenario_type, data in self.scenarios.items():
            filename = f"{filename_prefix}_{scenario_type}.csv"
            power_data = data['power']

            # 创建DataFrame
            columns = [f'hour_{i:02d}' for i in range(self.time_steps)]

            # 是否转换为绝对功率
            if save_absolute and capacities and scenario_type in capacities:
                save_data = power_data * capacities[scenario_type]
                unit = 'MW'
            else:
                save_data = power_data
                unit = 'percentage'

            scenario_df = pd.DataFrame(save_data, columns=columns)

            # 添加元数据
            scenario_df['scenario_id'] = range(len(power_data))
            scenario_df['type'] = data['type']
            scenario_df['unit'] = unit

            # 如果是分季节的，添加季节信息
            if 'seasons' in data:
                seasons = data['seasons']
                scenarios_per_season = len(power_data) // len(seasons)
                season_col = []
                for i, season in enumerate(seasons):
                    season_col.extend([season] * scenarios_per_season)
                # 确保长度匹配
                scenario_df['season'] = season_col[:len(power_data)]

            # 如果是缩减场景，添加相关信息
            if 'method' in data:
                scenario_df['method'] = data['method']
                scenario_df['n_original'] = data['n_original']
                scenario_df['original_indices'] = data['selected_indices']

            # 重新排列列顺序
            meta_cols = ['scenario_id', 'type', 'unit']
            if 'season' in scenario_df.columns:
                meta_cols.append('season')
            if 'method' in scenario_df.columns:
                meta_cols.extend(['method', 'n_original', 'original_indices'])

            scenario_df = scenario_df[meta_cols + columns]

            scenario_df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"{scenario_type.upper()}场景已保存到: {filename} (单位: {unit})")


# 使用示例和测试
def main():
    """主函数 - 测试容量百分比版本和场景缩减"""
    print("新能源出力场景生成测试（容量百分比 + 场景缩减）")
    print("=" * 60)

    # 创建场景生成器
    generator = RenewableScenarioGenerator(n_scenarios=200, time_steps=24)

    # 生成风光联合场景（百分比形式）
    print("\n1. 生成风光联合场景（百分比形式）...")
    combined_scenarios = generator.generate_annual_scenarios(
        wind_capacity=2.0,
        pv_capacity=1.5,
        latitude=32.0
    )

    # 可视化原始场景
    print("\n2. 可视化原始场景...")
    generator.plot_scenarios('combined', show_seasonal=False)

    # 场景缩减示例1：K-means
    print("\n3. 场景缩减 (K-means, 20个场景)...")
    reduced_kmeans, idx_kmeans = generator.reduce_scenarios(
        'combined', n_reduced=20, method='kmeans'
    )
    generator.plot_scenarios('combined_reduced', show_seasonal=False)

    # 评估缩减质量
    generator.evaluate_reduction_quality('combined', 'combined_reduced')

    # 场景缩减示例2：前向选择
    print("\n4. 场景缩减 (前向选择, 15个场景)...")
    reduced_forward, idx_forward = generator.reduce_scenarios(
        'combined', n_reduced=20, method='forward_selection'
    )
    generator.plot_scenarios('combined_reduced', show_seasonal=False)
    generator.evaluate_reduction_quality('combined', 'combined_reduced')

    # 场景缩减示例3：后向缩减
    print("\n5. 场景缩减 (后向缩减, 10个场景)...")
    reduced_backward, idx_backward = generator.reduce_scenarios(
        'combined', n_reduced=20, method='backward_reduction'
    )
    generator.plot_scenarios('combined_reduced', show_seasonal=False)
    generator.evaluate_reduction_quality('combined', 'combined_reduced')

    # 保存所有场景数据（包含原始和缩减后的）
    print("\n6. 保存场景数据...")
    capacities = {
        'wind': 2.0,
        'pv': 1.5,
        'combined': 3.5,
        'combined_reduced': 3.5
    }
    generator.save_scenarios(save_absolute=True, capacities=capacities)

    print("\n场景生成和缩减完成！")
    print("生成的文件包括:")
    print("  - 原始风光联合场景曲线和统计图")
    print("  - 缩减后场景曲线和统计图")
    print("  - 所有场景的CSV数据文件（包含绝对功率和百分比）")


if __name__ == "__main__":
    main()