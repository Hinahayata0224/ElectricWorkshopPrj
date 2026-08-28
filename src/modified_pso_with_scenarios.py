"""
modified_pso_with_scenarios.py
集成场景的粒子群优化
"""

import time
import numpy as np
import pandapower as pp
from build_model import RadialDistributionNetwork
from renewable_scenario_integration import RenewableScenarioManager


class ScenarioBasedPSO:
    def __init__(self, distribution_network, scenario_manager, load_growth_rate=0.1):
        """
        基于场景的粒子群优化
        """
        self.dn = distribution_network
        self.network = distribution_network.net
        self.scenario_mgr = scenario_manager
        self.load_growth_rate = load_growth_rate
        
        # 获取缩减后的场景
        self.representative_scenarios = scenario_manager.reduced_scenarios['scenarios']
        self.scenario_weights = scenario_manager.reduced_scenarios['weights']
        self.n_scenarios = len(self.representative_scenarios)
        
        print(f"PSO初始化: 使用{self.n_scenarios}个代表性场景")
        
        self.base_loads = {}
        self.optimization_history = []
        
        # 记录基础负载
        self._record_base_loads()
    
    def _record_base_loads(self):
        """记录基础负载值"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            base_power = self.network.load.at[load_idx, 'p_mw']
            self.base_loads[bus_idx] = base_power
    
    def apply_load_growth(self):
        """应用负荷增长"""
        for load_idx in self.dn.loads:
            bus_idx = self.network.load.at[load_idx, 'bus']
            if bus_idx in self.base_loads:
                base_power = self.base_loads[bus_idx]
                new_power = base_power * (1 + self.load_growth_rate)
                self.network.load.at[load_idx, 'p_mw'] = new_power
                self.network.load.at[load_idx, 'q_mvar'] = new_power * 0.6
    
    def run_power_flow(self):
        """运行潮流计算"""
        try:
            pp.runpp(self.network)
            return True
        except Exception as e:
            print(f"潮流计算错误: {e}")
            return False
    
    def evaluate_scenario_performance(self, dg_locations, dg_capacities, scenario):
        """
        评估单个场景下的24小时性能
        返回：平均网损, 平均最低电压, 平均电压偏差
        """
        total_losses = 0
        min_voltages = []
        voltage_deviations = []
        
        # 清除现有DG
        self.network.sgen = self.network.sgen.iloc[0:0]
        
        # 创建DG单元（但不设置具体出力，后面每个时段单独设置）
        dg_indices = []
        for i, (location, capacity) in enumerate(zip(dg_locations, dg_capacities)):
            dg_idx = pp.create_sgen(self.network, bus=self.dn.buses[location],
                                  p_mw=0,  # 初始为0，每个时段会更新
                                  q_mvar=0,
                                  name=f"DG_{i}")
            dg_indices.append(dg_idx)
        
        # 24小时序列计算
        for hour in range(24):
            # 设置该小时各DG的出力
            scenario_pct = scenario[hour]  # 该小时的出力百分比
            
            for dg_idx, capacity in zip(dg_indices, dg_capacities):
                p_mw = capacity * scenario_pct
                q_mvar = p_mw * 0.32868  # 功率因数0.95
                self.network.sgen.at[dg_idx, 'p_mw'] = p_mw
                self.network.sgen.at[dg_idx, 'q_mvar'] = q_mvar
            
            # 运行该小时的潮流计算
            if not self.run_power_flow():
                # 如果潮流计算失败，返回惩罚值
                return 1000, 0.8, 0.2
            
            # 获取性能指标
            voltage_profile = self.network.res_bus.vm_pu.values
            losses = self.network.res_line.pl_mw.sum() if len(self.network.line) > 0 else 0
            
            total_losses += losses
            min_voltages.append(voltage_profile.min())
            voltage_deviations.append(voltage_profile.max() - voltage_profile.min())
        
        # 计算24小时平均值
        avg_losses = total_losses / 24
        avg_min_voltage = np.mean(min_voltages)
        avg_voltage_deviation = np.mean(voltage_deviations)
        
        return avg_losses, avg_min_voltage, avg_voltage_deviation
    
    def fuzzy_comprehensive_evaluation(self, metrics):
        """
        模糊综合评价函数（适应多场景）
        metrics: 包含多个场景评价指标的字典
        """
        # 计算加权平均指标
        weighted_losses = np.average(metrics['losses'], weights=self.scenario_weights)
        weighted_min_voltage = np.average(metrics['min_voltages'], weights=self.scenario_weights)
        total_capacity = metrics['total_capacity']
        
        # 1. 网损指标（越小越好）
        if weighted_losses < 0.05:
            loss_score = 1.0
        elif weighted_losses < 0.2:
            loss_score = 0.8 - (weighted_losses - 0.05) / 0.15 * 0.3
        elif weighted_losses < 0.5:
            loss_score = 0.5 - (weighted_losses - 0.2) / 0.3 * 0.4
        else:
            loss_score = 0.1
        
        # 2. 电压质量指标（越接近1.0越好）
        voltage_deviation = abs(1.0 - weighted_min_voltage)
        if voltage_deviation < 0.02:
            voltage_score = 1.0
        elif voltage_deviation < 0.05:
            voltage_score = 0.9 - (voltage_deviation - 0.02) / 0.03 * 0.2
        elif voltage_deviation < 0.1:
            voltage_score = 0.7 - (voltage_deviation - 0.05) / 0.05 * 0.4
        else:
            voltage_score = 0.3
        
        # 3. 容量指标（适中为好）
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
        
        comprehensive_score = (weights[0] * loss_score +
                             weights[1] * voltage_score +
                             weights[2] * capacity_score)
        
        return comprehensive_score
    
    def objective_function(self, x, n_dg_units=2):
        """
        目标函数 - 考虑所有代表性场景
        x: [location1, capacity1, location2, capacity2, ...]
        """
        try:
            # 解析决策变量
            dg_locations = []
            dg_capacities = []
            total_capacity = 0
            
            for i in range(0, len(x), 2):
                location = int(round(x[i]))
                capacity = max(x[i + 1], 0.1)
                
                if location < 1 or location >= len(self.dn.buses):
                    return 1000  # 惩罚无效位置
                
                dg_locations.append(location)
                dg_capacities.append(capacity)
                total_capacity += capacity
            
            # 评估每个场景
            scenario_losses = []
            scenario_min_voltages = []
            
            for i, scenario in enumerate(self.representative_scenarios):
                losses, min_voltage, _ = self.evaluate_scenario_performance(
                    dg_locations, dg_capacities, scenario
                )
                scenario_losses.append(losses)
                scenario_min_voltages.append(min_voltage)
            
            # 综合评估
            metrics = {
                'losses': scenario_losses,
                'min_voltages': scenario_min_voltages,
                'total_capacity': total_capacity
            }
            
            score = self.fuzzy_comprehensive_evaluation(metrics)
            return -score  # 最小化负分数
            
        except Exception as e:
            print(f"目标函数计算错误: {e}")
            return 1000
    
    def particle_swarm_optimization(self, n_dg_units=2, n_particles=20, max_iter=30):
        """
        粒子群优化主函数
        """
        print("开始基于场景的粒子群优化...")
        start_time = time.time()
        
        # PSO参数
        c1, c2 = 2.0, 2.0
        w_max, w_min = 0.9, 0.4
        
        # 定义搜索空间
        bounds = []
        for i in range(n_dg_units):
            bounds.append((1, len(self.dn.buses) - 1))  # 位置边界
            bounds.append((0.1, 3.0))  # 容量边界
        
        n_dim = 2 * n_dg_units
        
        # 初始化粒子群
        particles = np.random.uniform(
            low=[b[0] for b in bounds],
            high=[b[1] for b in bounds],
            size=(n_particles, n_dim)
        )
        
        velocities = np.zeros((n_particles, n_dim))
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(n_particles, np.inf)
        global_best_position = None
        global_best_score = np.inf
        
        iteration_history = []
        
        # PSO主循环
        for iteration in range(max_iter):
            print(f"迭代 {iteration + 1}/{max_iter}", end="\r")
            
            w = w_max - (w_max - w_min) * (iteration / max_iter)
            
            for i in range(n_particles):
                current_score = self.objective_function(particles[i], n_dg_units)
                
                if current_score < personal_best_scores[i]:
                    personal_best_scores[i] = current_score
                    personal_best_positions[i] = particles[i].copy()
                
                if current_score < global_best_score:
                    global_best_score = current_score
                    global_best_position = particles[i].copy()
            
            # 更新粒子位置和速度
            for i in range(n_particles):
                r1, r2 = np.random.random(2)
                velocities[i] = (w * velocities[i] +
                               c1 * r1 * (personal_best_positions[i] - particles[i]) +
                               c2 * r2 * (global_best_position - particles[i]))
                
                # 边界处理
                max_velocity = 0.2 * (np.array([b[1] for b in bounds]) - np.array([b[0] for b in bounds]))
                velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)
                particles[i] += velocities[i]
                
                for d in range(n_dim):
                    if particles[i, d] < bounds[d][0]:
                        particles[i, d] = bounds[d][0]
                        velocities[i, d] *= -0.5
                    elif particles[i, d] > bounds[d][1]:
                        particles[i, d] = bounds[d][1]
                        velocities[i, d] *= -0.5
            
            iteration_history.append({
                'iteration': iteration + 1,
                'global_best_score': -global_best_score,
                'global_best_position': global_best_position.copy()
            })
            
            # 提前终止检查
            if iteration > 10 and len(set([h['global_best_score'] for h in iteration_history[-10:]])) == 1:
                print(f"\n提前终止：连续10代没有改善")
                break
        
        optimization_time = time.time() - start_time
        self.optimization_history.append({
            'algorithm': 'Scenario_PSO',
            'n_dg_units': n_dg_units,
            'n_particles': n_particles,
            'max_iter': max_iter,
            'computation_time': optimization_time,
            'optimal_solution': global_best_position,
            'optimal_value': -global_best_score,
            'iteration_history': iteration_history
        })
        
        # 创建结果对象
        class PSOResult:
            def __init__(self, x, fun):
                self.x = x
                self.fun = fun
        
        return PSOResult(global_best_position, global_best_score)

# 主函数集成
def main_with_scenarios():
    """主函数 - 集成场景的优化"""
    print("基于场景的分布式电源选址定容优化")
    print("=" * 60)
    
    # 1. 创建配电网
    from build_model import RadialDistributionNetwork
    print("创建配电网...")
    distribution_network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )
    
    # 2. 生成并缩减场景
    print("生成新能源场景...")
    scenario_mgr = RenewableScenarioManager(
        n_scenarios=500,
        time_steps=24,
        n_clusters=1
    )
    
    combined_scenarios = scenario_mgr.generate_combined_scenarios_percentage(
        wind_ratio=0.6,
        pv_ratio=0.4
    )
    
    reduced_scenarios, weights = scenario_mgr.reduce_scenarios_kmeans(combined_scenarios)
    
    # 3. 创建基于场景的优化器
    print("创建优化器...")
    optimizer = ScenarioBasedPSO(distribution_network, scenario_mgr, load_growth_rate=0.1)
    
    # 应用负荷增长
    optimizer.apply_load_growth()
    
    # 4. 运行优化
    print("开始优化...")
    result = optimizer.particle_swarm_optimization(n_dg_units=3, n_particles=15, max_iter=20)
    
    # 5. 输出结果
    print(f"\n优化完成！最优解: {result.x}")
    print(f"最优值: {-result.fun:.4f}")
    
    # 应用最优解并分析
    optimal_locations = []
    optimal_capacities = []
    
    for i in range(0, len(result.x), 2):
        location = int(round(result.x[i]))
        capacity = round(result.x[i + 1], 2)
        optimal_locations.append(location)
        optimal_capacities.append(capacity)
    
    print(f"\n最优DG配置:")
    for i, (loc, cap) in enumerate(zip(optimal_locations, optimal_capacities)):
        print(f"  DG{i+1}: 总线{loc}, 容量{cap}MW")
    
    return optimizer, scenario_mgr

if __name__ == "__main__":
    optimizer, scenario_mgr = main_with_scenarios()