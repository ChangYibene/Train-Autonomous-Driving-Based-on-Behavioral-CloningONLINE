import streamlit as st
import time
import matplotlib.pyplot as plt
from simulation_core import SimulationCore

# 初始化后端核心
if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()

st.title("🚄 高铁自动驾驶行为克隆平台 (Web版)")

# 侧边栏：线路配置
st.sidebar.header("线路配置")
speed_limit = st.sidebar.slider("全局限速 (km/h)", 0, 350, 200)

# 主界面：操作按钮
col1, col2, col3 = st.columns(3)
with col1:
    start_mpc = st.button("启动 MPC 采集")
with col2:
    start_train = st.button("训练 AI 模型")
with col3:
    start_ai = st.button("启动 AI 验证")

# 仿真画布占位符
chart_placeholder = st.empty()
status_placeholder = st.empty()

if start_mpc:
    st.session_state.core.reset()
    # 模拟仿真循环
    for _ in range(500):
        data = st.session_state.core.step("MPC")
        if data["status"] != "RUNNING": break

        # 实时更新状态
        status_placeholder.text(f"位置: {data['pos']:.1f}m | 速度: {data['vel']:.1f}km/h")

        # 绘图逻辑 (建议每隔几帧更新一次以提高性能)
        # fig, ax = plt.subplots()... st.pyplot(fig)
        time.sleep(0.01)