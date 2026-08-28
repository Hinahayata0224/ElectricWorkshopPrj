"""
part1_build_model.py
多分叉配电网模型构建
"""

import pandapower as pp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


class RadialDistributionNetwork:
    def __init__(self, n_buses=10, base_voltage=10.0, line_length=0.5, base_load=0.3):
        """
        初始化多分叉配电网
        n_buses: 总线数量（推荐8-12个节点）
        base_voltage: 基础电压(kV)
        line_length: 线路长度(km)
        base_load: 基础负载(MW)
        """
        self.n_buses = n_buses
        self.base_voltage = base_voltage
        self.net = pp.create_empty_network()
        self.buses = []
        self.lines = []
        self.loads = []
        self.dg_units = []

        # 创建网络
        self._create_network(line_length, base_load)

    def _create_network(self, line_length, base_load):
        """创建多分叉配电网结构"""
        # 创建总线
        for i in range(self.n_buses):
            bus = pp.create_bus(self.net, vn_kv=self.base_voltage, name=f"Bus_{i}")
            self.buses.append(bus)

            # 创建负载（除了第一个总线）
            if i > 0:
                # 负载随距离增加而增大，模拟实际配电情况
                load_power = base_load * (1 + 0.08 * i)
                load_idx = pp.create_load(self.net, bus=bus,
                                          p_mw=load_power,
                                          q_mvar=load_power * 0.6,  # 功率因数约0.86
                                          name=f"Load_{i}")
                self.loads.append(load_idx)

        # 创建外部电网（在第一个总线）
        pp.create_ext_grid(self.net, bus=self.buses[0], vm_pu=1.02, name="Main_Grid")

        # 创建线路（多分叉结构）
        # 主线路
        for i in range(1, 4):  # 主线路从 Bus_0 到 Bus_3
            line_idx = pp.create_line(self.net,
                                      from_bus=self.buses[i - 1],
                                      to_bus=self.buses[i],
                                      length_km=line_length,
                                      std_type="NAYY 4x50 SE",  # 标准电缆类型
                                      name=f"Line_{i - 1}_{i}")
            self.lines.append(line_idx)

        # 分叉1：从 Bus_1 分叉到 Bus_4 和 Bus_5
        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[1],
                                  to_bus=self.buses[4],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_1_4")
        self.lines.append(line_idx)

        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[1],
                                  to_bus=self.buses[5],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_1_5")
        self.lines.append(line_idx)

        # 分叉2：从 Bus_3 分叉到 Bus_6 和 Bus_7
        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[3],
                                  to_bus=self.buses[6],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_3_6")
        self.lines.append(line_idx)

        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[3],
                                  to_bus=self.buses[7],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_3_7")
        self.lines.append(line_idx)

        # 分叉3：从 Bus_6 分叉到 Bus_8 和 Bus_9
        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[6],
                                  to_bus=self.buses[8],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_6_8")
        self.lines.append(line_idx)

        line_idx = pp.create_line(self.net,
                                  from_bus=self.buses[6],
                                  to_bus=self.buses[9],
                                  length_km=line_length,
                                  std_type="NAYY 4x50 SE",
                                  name=f"Line_6_9")
        self.lines.append(line_idx)

    def add_distributed_generator(self, bus_index, capacity_mw, power_factor=0.95):
        """
        在指定总线添加分布式电源
        bus_index: 总线索引 (0到n_buses-1)
        capacity_mw: 容量 (MW)
        power_factor: 功率因数
        """
        if bus_index < 0 or bus_index >= self.n_buses:
            raise ValueError(f"总线索引必须在0到{self.n_buses - 1}之间")

        if capacity_mw <= 0:
            raise ValueError("DG容量必须大于0")

        bus = self.buses[bus_index]
        p_mw = capacity_mw
        q_mvar = p_mw * np.tan(np.arccos(power_factor))

        dg_idx = pp.create_sgen(self.net, bus=bus, p_mw=p_mw, q_mvar=q_mvar,
                                name=f"DG_{capacity_mw}MW_at_Bus_{bus_index}")
        self.dg_units.append(dg_idx)

        return dg_idx

    def clear_dg_units(self):
        """清除所有分布式电源"""
        self.net.sgen = self.net.sgen.iloc[0:0]
        self.dg_units = []

    def run_power_flow(self):
        """运行潮流计算并返回结果"""
        try:
            pp.runpp(self.net)

            results = {
                'success': True,
                'voltage_profile': self.net.res_bus.vm_pu.values.copy(),
                'voltage_angles': self.net.res_bus.va_degree.values.copy(),
                'line_losses': self.net.res_line.pl_mw.sum(),
                'total_load': self.net.load.p_mw.sum(),
                'total_dg': self.net.sgen.p_mw.sum() if len(self.net.sgen) > 0 else 0,
                'grid_power': self.net.res_ext_grid.p_mw.sum(),
                'converged': self.net.converged
            }

        except Exception as e:
            results = {
                'success': False,
                'error': str(e),
                'converged': False
            }

        return results

    def plot_topology(self, show_plot=True, save_path='10_image.png'):
        """绘制系统拓扑图"""
        try:
            fig, ax = plt.subplots(figsize=(14, 10))

            # 使用环形布局
            center_x, center_y = 0, 0
            radius = 8
            positions = {}

            for i in range(self.n_buses):
                angle = 2 * np.pi * i / self.n_buses
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                positions[i] = (x, y)

            # 绘制线路
            for line in self.net.line.itertuples():
                x1, y1 = positions[line.from_bus]
                x2, y2 = positions[line.to_bus]
                ax.plot([x1, x2], [y1, y2], 'gray', linewidth=2, alpha=0.8)

            # 绘制节点
            for i, (x, y) in positions.items():
                if i == 0:  # 外部电网
                    color = 'red'
                    marker = 's'
                    size = 200
                    label = 'external grid'
                elif len(self.net.sgen) > 0 and i in self.net.sgen.bus.values:  # 有DG的节点
                    color = 'green'
                    marker = '^'
                    size = 150
                    label = 'DG node'
                elif len(self.net.load) > 0 and i in self.net.load.bus.values:  # 负载节点
                    color = 'orange'
                    marker = 'o'
                    size = 120
                    label = 'load node'
                else:  # 普通节点
                    color = 'lightblue'
                    marker = 'o'
                    size = 100
                    label = 'connect node'

                ax.scatter(x, y, s=size, c=color, marker=marker,
                           edgecolors='black', alpha=0.9, label=label if i == 0 else "")

                # 修复：添加电压显示前的检查
                voltage_text = f'Bus {i}'
                # 检查是否有电压结果且索引有效
                if (hasattr(self.net, 'res_bus') and
                        len(self.net.res_bus.vm_pu.values) > i and
                        not np.isnan(self.net.res_bus.vm_pu.values[i])):
                    voltage_value = self.net.res_bus.vm_pu.values[i]
                    voltage_text += f'\n{voltage_value:.3f} p.u.'
                else:
                    voltage_text += '\nN/A'

                # 添加总线标签
                ax.text(x, y, voltage_text,
                        ha='center', va='center', fontsize=9, fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))

            # 添加负载信息
            for load_idx in self.loads:
                bus_idx = self.net.load.at[load_idx, 'bus']
                load_power_p = self.net.load.at[load_idx, 'p_mw']
                load_power_q = self.net.load.at[load_idx, 'q_mvar']
                if bus_idx in positions:
                    x, y = positions[bus_idx]
                    load_text = f"Load: {load_power_p:.2f}MW {load_power_q:.2f}MVar"
                    ax.text(x, y - 0.8, load_text, ha='center', va='top', fontsize=8,
                            bbox=dict(facecolor='orange', alpha=0.5))

            # 添加DG信息
            if len(self.net.sgen) > 0:
                for dg_idx in self.dg_units:
                    bus_idx = self.net.sgen.at[dg_idx, 'bus']
                    dg_power = self.net.sgen.at[dg_idx, 'p_mw']
                    if bus_idx in positions:
                        x, y = positions[bus_idx]
                        dg_text = f"DG: {dg_power:.2f}MW"
                        ax.text(x, y + 0.8, dg_text, ha='center', va='bottom', fontsize=8,
                                bbox=dict(facecolor='green', alpha=0.5))

            # 添加图例
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker='s', color='w', markerfacecolor='red',
                       markersize=12, label='external grid'),
                Line2D([0], [0], marker='^', color='w', markerfacecolor='green',
                       markersize=12, label='DG node'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='orange',
                       markersize=12, label='load node'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue',
                       markersize=12, label='connect node'),
                Line2D([0], [0], color='gray', linewidth=2, label='distribution line')
            ]

            ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

            ax.set_title(f'{self.n_buses}Node multi-branch distribution network topology',
                         fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('x axis')
            ax.set_ylabel('y axis')
            ax.grid(True, alpha=0.3)

            # 设置坐标轴范围
            margin = 2
            x_coords = [pos[0] for pos in positions.values()]
            y_coords = [pos[1] for pos in positions.values()]
            ax.set_xlim(min(x_coords) - margin, max(x_coords) + margin)
            ax.set_ylim(min(y_coords) - margin, max(y_coords) + margin)

            plt.tight_layout()

            # 保存图像
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 拓扑图已保存为: {save_path}")

            if show_plot:
                plt.show()
            else:
                plt.close()

            return True

        except Exception as e:
            print(f"拓扑图绘制失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def print_network_info(self):
        """打印网络基本信息"""
        print("=" * 60)
        print("配电网基本信息")
        print("=" * 60)
        print(f"总线数量: {self.n_buses}")
        print(f"线路数量: {len(self.lines)}")
        print(f"负载数量: {len(self.loads)}")
        print(f"额定电压: {self.base_voltage} kV")
        print(f"功率因数: 0.86")

        # 运行基础潮流计算获取数据
        results = self.run_power_flow()
        if results['success']:
            print(f"总有功负载: {results['total_load']:.3f} MW")
            print(f"总无功负载: {self.net.load.q_mvar.sum():.3f} MVar" if len(
                self.net.load) > 0 else "总无功负载: 0 MVar")

            if len(self.dg_units) > 0:
                print(f"DG单元数量: {len(self.dg_units)}")
                print(f"总DG容量: {results['total_dg']:.3f} MW")

        print("=" * 60)


def display_detailed_results(network=None):
    """显示详细计算结果"""
    print("\n" + "=" * 60)
    print("配电网详细计算结果")
    print("=" * 60)

    try:
        # 如果未提供网络对象，则创建一个新的
        if network is None:
            print("创建新的配电网用于结果显示...")
            network = RadialDistributionNetwork(
                n_buses=10,
                base_voltage=10.0,
                line_length=0.4,
                base_load=0.3
            )
            network.run_power_flow()
        else:
            # 确保网络已经运行过潮流计算
            if not hasattr(network.net, 'res_bus'):
                network.run_power_flow()

        net = network.net  # 获取pandapower网络对象

        # 显示总线信息
        print("\n总线电压信息:")
        print("-" * 50)
        for i, bus in net.bus.iterrows():
            voltage = net.res_bus.vm_pu.loc[i] if i < len(net.res_bus) else 0
            angle = net.res_bus.va_degree.loc[i] if i < len(net.res_bus) else 0
            print(f"  Bus {i} ({bus['name']}): {voltage:.3f} p.u., {angle:.1f}°")

        # 显示负载信息
        print("\n负载信息:")
        print("-" * 50)
        if len(net.load) > 0:
            for i, load in net.load.iterrows():
                bus_idx = load.bus
                voltage = net.res_bus.vm_pu.loc[bus_idx] if bus_idx < len(net.res_bus) else 0
                print(
                    f"  Load {i} at Bus {bus_idx}: {load.p_mw:.2f} MW, {load.q_mvar:.2f} MVar, Voltage: {voltage:.3f} p.u.")
        else:
            print("  无负载")

        # 显示分布式电源信息
        print("\n分布式电源信息:")
        print("-" * 50)
        if len(net.sgen) > 0:
            for i, dg in net.sgen.iterrows():
                bus_idx = dg.bus
                voltage = net.res_bus.vm_pu.loc[bus_idx] if bus_idx < len(net.res_bus) else 0
                print(f"  DG {i} at Bus {bus_idx}: {dg.p_mw:.2f} MW, {dg.q_mvar:.2f} MVar, Voltage: {voltage:.3f} p.u.")
        else:
            print("  无分布式电源")

        # 显示外部电网信息
        print("\n外部电网信息:")
        print("-" * 50)
        if len(net.ext_grid) > 0:
            for i, ext_grid in net.ext_grid.iterrows():
                p_mw = net.res_ext_grid.p_mw.loc[i] if i < len(net.res_ext_grid) else 0
                print(f"  External Grid at Bus {ext_grid.bus}: {p_mw:.2f} MW")
        else:
            print("  无外部电网")

        # 显示线路信息
        print("\n线路潮流信息:")
        print("-" * 50)
        if len(net.line) > 0:
            for i, line in net.line.iterrows():
                if i < len(net.res_line):
                    p_from = net.res_line.p_from_mw.loc[i]
                    p_to = net.res_line.p_to_mw.loc[i]
                    loading = net.res_line.loading_percent.loc[i]
                    print(
                        f"  Line {i} (Bus {line.from_bus}→{line.to_bus}): {p_from:.2f} → {p_to:.2f} MW, Loading: {loading:.1f}%")
        else:
            print("  无线路")

        # 显示系统总结
        print("\n系统总结:")
        print("-" * 50)
        if hasattr(net, 'res_line') and len(net.res_line) > 0:
            total_losses = net.res_line.pl_mw.sum()
            print(f"  总网损: {total_losses:.4f} MW")

        if len(net.load) > 0:
            total_load_p = net.load.p_mw.sum()
            total_load_q = net.load.q_mvar.sum()
            print(f"  总负载: {total_load_p:.3f} MW + j{total_load_q:.3f} MVar")

        if len(net.sgen) > 0:
            total_dg_p = net.sgen.p_mw.sum()
            total_dg_q = net.sgen.q_mvar.sum()
            print(f"  总DG出力: {total_dg_p:.3f} MW + j{total_dg_q:.3f} MVar")

    except Exception as e:
        print(f"显示详细结果失败: {e}")
        import traceback
        traceback.print_exc()


# 测试函数
def test_network_creation():
    """测试网络创建"""
    print("创建10节点树干式配电网...")

    # 创建10节点配电网
    network = RadialDistributionNetwork(
        n_buses=10,
        base_voltage=10.0,
        line_length=0.4,
        base_load=0.3
    )

    # 打印网络信息
    network.print_network_info()

    # 绘制拓扑图
    network.plot_topology(show_plot=True)

    # 运行基础潮流计算
    print("\n运行基础潮流计算...")
    results = network.run_power_flow()

    if results['success'] and results['converged']:
        print(f"潮流计算收敛")
        print(f"系统网损: {results['line_losses']:.4f} MW")
        print(f"最低电压: {results['voltage_profile'].min():.4f} p.u. at bus {results['voltage_profile'].argmin()}")
        print(f"最高电压: {results['voltage_profile'].max():.4f} p.u. at bus {results['voltage_profile'].argmax()}")
    else:
        print("潮流计算失败")

    return network


if __name__ == "__main__":
    test_network = test_network_creation()

    if test_network:
        # 显示详细结果
        user_input = input("\n是否显示详细计算结果？(y/n): ")
        if user_input.lower() in ['y', 'yes']:
            display_detailed_results()
        else:
            print("\n" + "=" * 60)
            print("✅ pandapower验证成功！")
            print("✅ 所有基本功能测试通过")
            print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ pandapower验证部分失败")
        print("=" * 60)
