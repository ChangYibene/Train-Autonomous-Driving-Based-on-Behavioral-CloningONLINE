import streamlit as st
import pandas as pd
import numpy as np
import time
from simulation_core import SimulationCore

# 1. 宽屏配置
st.set_page_config(page_title="高铁自动驾驶多维度监控", layout="wide")

if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()

st.title("🚄 高铁自动驾驶：多维度实时状态监控")

# --- 2. 侧边栏：线路配置 ---
with st.sidebar:
    st.header("⚙️ 线路参数")
    v1 = st.slider("0-5km 限速 (km/h)", 0, 350, 250)
    v2 = st.slider("5-15km 限速 (km/h)", 0, 350, 300)
    
    if st.button("应用配置并重置"):
        st.session_state.core.track.reset_limits()
        st.session_state.core.track.apply_limit(0, 5000, v1)
        st.session_state.core.track.apply_limit(5000, 15000, v2)
        st.session_state.core.track.calculate_braking_curve()
        st.session_state.core.reset()
        st.success("线路已下发，仿真已重置！")

# --- 3. 实时仪表盘卡片 ---
m_col1, m_col2, m_col3 = st.columns(3)
pos_m = m_col1.empty()
vel_m = m_col2.empty()
acc_m = m_col3.empty()

st.markdown("---")

# --- 4. 核心：速度-距离监控曲线 (你最关心的部分) ---
st.subheader("📈 速度-距离实时曲线 (Speed-Distance Profile)")
# 初始化图表，以距离为 X 轴，速度为 Y 轴
speed_dist_chart = st.line_chart(pd.DataFrame(columns=["实际速度", "目标限速"]))

# --- 5. 仿真逻辑：修复 KeyError 并找回曲线 ---
def run_enhanced_sim(mode):
    st.session_state.core.reset()
    
    # 仿真主循环
    for _ in range(2500):
        data = st.session_state.core.step(mode)
        
        # A. 更新仪表盘文字指标 (移除了报错的 'u')
        pos_m.metric("当前里程", f"{data['pos']:.1f} m")
        vel_m.metric("当前时速", f"{data['vel']:.1f} km/h")
        acc_m.metric("实时加速度", f"{data['acc']:.2f} m/s²")

        # B. 关键：构造以里程(pos)为索引的数据，实现速度-距离曲线
        # 使用里程作为 index，st.line_chart 会自动将其识别为 X 轴
        chart_data = pd.DataFrame({
            "实际速度": [data['vel']],
            "目标限速": [data['target_v']]
        }, index=[data['pos']]) # 确保 X 轴是距离

        # C. 追加数据到图表
        speed_dist_chart.add_rows(chart_data)

        # 终止条件判定
        if data["status"] != "RUNNING":
            if data["status"] == "SUCCESS":
                st.balloons()
                st.success("✅ 任务完成：列车已安全精准停靠。")
            else:
                st.warning(f"仿真停止：{data['status']}")
            break
            
        time.sleep(0.005) 

# 操作区按钮
st.markdown("### 仿真控制")
c1, c2 = st.columns(2)
if c1.button("启动 MPC 专家采集", use_container_width=True):
    run_enhanced_sim("MPC")
if c2.button("启动 AI 验证运行", use_container_width=True):
    if not st.session_state.core.dataset:
        st.error("请先完成 MPC 数据采集")
    else:
        run_enhanced_sim("AI")
