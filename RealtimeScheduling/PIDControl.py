import time
from typing import List


class PIDController:
    """通用PID控制器（输出为流量，带积分限幅、输出限幅）"""
    def __init__(self, kp, ki, kd, setpoint, output_min, output_max, Ad: List[float], t: List[float], integral_limit=None):
        """
        初始化PID控制器
        :param kp: 比例系数
        :param ki: 积分系数
        :param kd: 微分系数
        :param setpoint: 目标值（闸前目标水位，m）
        :param output_min: 输出最小值（闸门最小过流量，m³/s）
        :param output_max: 输出最大值（闸门最大过流量，m³/s）
        :param integral_limit: 积分项限幅值（默认None，不限制）
        """
        # PID核心参数
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint  # 目标水位
        
        # 流量约束参数（替代原开度约束）
        self.output_min = output_min  # 闸门最小过流量
        self.output_max = output_max  # 闸门最大过流量
        self.integral_limit = integral_limit
        
        # 状态变量（初始化）
        self.last_error = 0.0       # 上一次误差
        self.integral = 0.0         # 积分项
        self.last_time = time.time()  # 上一次计算时间

    def update(self, process_value):
        """
        更新PID控制器，计算控制输出（闸门流量，m³/s）
        :param process_value: 当前闸前水位（m）
        :return: 闸门目标过流量（m³/s）
        """
        current_time = time.time()
        delta_time = current_time - self.last_time  # 时间步长
        
        # 避免除零（首次调用或时间步长过小时）
        if delta_time < 1e-6:
            delta_time = 1e-6
        
        # 1. 计算当前误差（目标水位 - 当前水位）
        error = self.setpoint - process_value
        
        # 2. 比例项
        proportional = self.kp * error
        
        # 3. 积分项（带Anti-Windup）
        self.integral += error * delta_time
        # 积分限幅
        if self.integral_limit is not None:
            self.integral = max(min(self.integral, self.integral_limit), -self.integral_limit)
        integral = self.ki * self.integral
        
        # 4. 微分项（基于误差变化率，避免噪声放大）
        derivative = self.kd * (error - self.last_error) / delta_time
        
        # 5. 计算总输出（流量）并限幅
        output_flow = proportional + integral + derivative
        output_flow = max(min(output_flow, self.output_max), self.output_min)
        
        # 6. 更新状态变量
        self.last_error = error
        self.last_time = current_time
        
        return output_flow

    def reset(self):
        """重置PID控制器状态"""
        self.last_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

class ChannelSystem:
    """4闸渠道系统仿真（PID输出为闸门流量）"""
    def __init__(self, target_water_levels, downstream_flow_boundary):
        # 系统参数
        self.num_gates = 4  # 4个闸
        self.target_levels = target_water_levels  # 各闸目标水位 [闸1, 闸2, 闸3, 闸4]
        self.downstream_flow = downstream_flow_boundary  # 闸4末端已知流量边界（m³/s）
        
        # 初始状态
        self.current_levels = [4.0, 4.0, 4.0, 4.0]  # 初始闸前水位（m）
        self.gate_flows = [0.0, 0.0, 0.0, 0.0]      # 初始闸门流量（m³/s）
        
        # 初始化PID控制器（每闸一个，输出为流量）
        # 流量约束：闸1-3 0-20 m³/s，闸4 0-25 m³/s（适配末端流量边界）
        self.pid_controllers = [
            PIDController(kp=2.0, ki=0.1, kd=0.05, setpoint=target_water_levels[0], output_min=0, output_max=20, integral_limit=50),  # 闸1
            PIDController(kp=2.0, ki=0.1, kd=0.05, setpoint=target_water_levels[1], output_min=0, output_max=20, integral_limit=50),  # 闸2
            PIDController(kp=2.0, ki=0.1, kd=0.05, setpoint=target_water_levels[2], output_min=0, output_max=20, integral_limit=50),  # 闸3
            PIDController(kp=2.5, ki=0.12, kd=0.06, setpoint=target_water_levels[3], output_min=0, output_max=25, integral_limit=60)   # 闸4（流量范围更大）
        ]

    def update_water_levels(self):
        """根据闸门流量更新各闸前水位（更贴合实际的水力学模型）"""
        # 水力学核心逻辑：闸前水位变化 = 入流流量 - 出流流量 × 系数
        # 闸4：入流=闸3出流，出流=末端已知流量
        inflow_gate4 = self.gate_flows[2]
        outflow_gate4 = self.downstream_flow
        self.current_levels[3] += (inflow_gate4 - outflow_gate4) * 0.05  # 系数0.05为水位-流量响应系数
        
        # 闸3：入流=闸2出流，出流=自身闸门流量
        inflow_gate3 = self.gate_flows[1]
        outflow_gate3 = self.gate_flows[2]
        self.current_levels[2] += (inflow_gate3 - outflow_gate3) * 0.05
        
        # 闸2：入流=闸1出流，出流=自身闸门流量
        inflow_gate2 = self.gate_flows[0]
        outflow_gate2 = self.gate_flows[1]
        self.current_levels[1] += (inflow_gate2 - outflow_gate2) * 0.05
        
        # 闸1：入流=恒定来水10 m³/s（可替换为实际来水），出流=自身闸门流量
        inflow_gate1 = 10.0  # 上游恒定来水
        outflow_gate1 = self.gate_flows[0]
        self.current_levels[0] += (inflow_gate1 - outflow_gate1) * 0.05
        
        # 水位限幅（物理合理范围）
        self.current_levels = [max(3.0, min(6.0, level)) for level in self.current_levels]

    def run_control_loop(self, duration=30):
        """运行PID控制循环（输出为流量）"""
        print("时间(s)\t闸1水位(m)\t闸1流量(m³/s)\t闸2水位(m)\t闸2流量(m³/s)\t闸3水位(m)\t闸3流量(m³/s)\t闸4水位(m)\t闸4流量(m³/s)")
        print("-" * 120)
        
        for t in range(1, duration+1):
            # 1. 控制闸4：优先匹配末端流量边界，再PID修正水位
            # 先将闸4流量初始化为末端边界值（前馈），再PID微调
            self.gate_flows[3] = self.downstream_flow
            # PID输出为流量修正值，叠加到基础流量上
            flow_correction = self.pid_controllers[3].update(self.current_levels[3])
            self.gate_flows[3] += (flow_correction - 12.5) / 5  # 修正值归一化（±2.5 m³/s）
            self.gate_flows[3] = max(min(self.gate_flows[3], 25), 0)  # 流量限幅
            
            # 2. 控制闸1-3：纯水位反馈PID，直接输出流量
            for i in range(3):
                self.gate_flows[i] = self.pid_controllers[i].update(self.current_levels[i])
            
            # 3. 更新各闸前水位
            self.update_water_levels()
            
            # 4. 打印数据
            print(f"{t}\t{self.current_levels[0]:.2f}\t\t{self.gate_flows[0]:.1f}\t\t{self.current_levels[1]:.2f}\t\t{self.gate_flows[1]:.1f}\t\t{self.current_levels[2]:.2f}\t\t{self.gate_flows[2]:.1f}\t\t{self.current_levels[3]:.2f}\t\t{self.gate_flows[3]:.1f}")
            
            # 控制周期（1秒）
            time.sleep(1)

# -------------------------- 运行示例 --------------------------
if __name__ == "__main__":
    # 配置系统参数
    target_water_levels = [5.0, 4.8, 4.6, 4.5]  # 闸1-4的目标水位（m）
    downstream_flow_boundary = 10.0  # 闸4末端已知流量边界（m³/s）
    
    # 初始化渠道系统并运行控制
    channel = ChannelSystem(target_water_levels, downstream_flow_boundary)
    channel.run_control_loop(duration=30)  # 运行30秒控制循环