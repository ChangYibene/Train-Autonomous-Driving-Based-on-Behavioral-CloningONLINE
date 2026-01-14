import streamlit as st
import pandas as pd
import numpy as np
import time
from simulation_core import SimulationCore

# 1. 页面宽屏配置
st.set_page_config(page_title="高铁自动驾驶多维度监控", layout="wide")

if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()

st.title("🚄 高铁自动驾驶：多维度实时状态监控")

# --- 2. 侧边栏：线路与模型配置 ---
with st.sidebar:
    st.header("⚙️ 实验参数")
    train_type = st.selectbox("列车型号", ["CR400AF (复兴号)", "METRO (地铁模式)"])
    st.session_state.core.is_metro_mode = (train_type == "METRO (地铁模式)")
    
    st.subheader("线路限速 (km/h)")
    v1 = st.slider("0-5km 段", 0, 350, 250)
    v2 = st.slider("5-15km 段", 0, 350, 300)
    
    if st.button("同步至仿真环境"):
        st.session_state.core.track.reset_limits()
        st.session_state.core.track.apply_limit(0, 5000, v1)
        st.session_state.core.track.apply_limit(5000, 15000, v2)
        st.session_state.core.track.calculate_braking_curve()
        st.success("线路参数已下发！")

# --- 3. 布局设计：实时指标卡片 ---
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
pos_m = m_col1.empty()
vel_m = m_col2.empty()
acc_m = m_col3.empty()
force_m = m_col4.empty()

st.markdown("---")

# --- 4. 关键：多维度双图表 ---
st.subheader("📈 动力学实时监测")
# 图表 A：速度对比
st.caption("速度-距离 (Speed-Distance Profile)")
speed_chart = st.line_chart(pd.DataFrame(columns=["实际速度", "目标限速"]))

# 图表 B：受力与加速度 (更多维度)
st.caption("控制指令与物理响应 (Control & Physics Response)")
physics_chart = st.line_chart(pd.DataFrame(columns=["控制指令(u)", "加速度(m/s²)"]))

# --- 5. 仿真逻辑：数据流式注入 ---
def run_enhanced_sim(mode):
    st.session_state.core.reset()
    
    # 局部缓存，用于平滑曲线渲染
    for _ in range(2500):
        data = st.session_state.core.step(mode) #
        
        # A. 更新仪表盘数字
        pos_m.metric("当前位置", f"{data['pos']:.1f} m")
        vel_m.metric("运行速度", f"{data['vel']:.1f} km/h")
        acc_m.metric("实时加速度", f"{data['acc']:.2f} m/s²")
        force_m.metric("控制杆位", f"{data['u']:.2%}") #

        # B. 构造流式数据行
        # 维度 1 & 2: 速度图
        speed_row = pd.DataFrame({
            "实际速度": [data['vel']],
            "目标限速": [data['target_v']]
        })
        
        # 维度 3 & 4: 物理响应图 (加速度、控制指令)
        physics_row = pd.DataFrame({
            "控制指令(u)": [data['u']],
            "加速度(m/s²)": [data['acc']]
        })

        # C. 实时追加
        speed_chart.add_rows(speed_row)
        physics_chart.add_rows(physics_row)

        if data["status"] != "RUNNING":
            if data["status"] == "SUCCESS":
                st.balloons()
                st.success("✅ 任务完成：列车已安全停靠。")
            else:
                st.error(f"⚠️ 仿真中断：{data['status']}")
            break
            
        time.sleep(0.005) # 极速模式

# 操作区
c1, c2 = st.columns(2)
if c1.button("启动 MPC 专家采集", use_container_width=True):
    run_enhanced_sim("MPC")
if c2.button("启动 AI 行为克隆验证", use_container_width=True):
    if not st.session_state.core.dataset:
        st.error("请先完成第一步数据采集")
    else:
        run_enhanced_sim("AI")
