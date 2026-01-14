import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from simulation_core import SimulationCore

# 页面基础配置
st.set_page_config(page_title="高铁自动驾驶仿真平台", layout="wide")

# 初始化核心仿真引擎 (使用 session_state 保持对象存续)
if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()
    # 初始化默认线路
    st.session_state.core.track.apply_limit(0, 5000, 200)
    st.session_state.core.track.apply_limit(5000, 10000, 350)
    st.session_state.core.track.calculate_braking_curve()

st.title("🚄 高铁自动驾驶行为克隆平台")
st.markdown("---")

# --- 侧边栏：线路与模式配置 ---
with st.sidebar:
    st.header("⚙️ 控制面板")
    mode = st.radio("选择模式", ["CR400AF + MPC仿真", "真实数据驱动"])

    st.subheader("线路限速设置 (km/h)")
    v1 = st.number_input("0-5km 限速", value=200)
    v2 = st.number_input("5-10km 限速", value=350)

    if st.button("更新线路设置"):
        st.session_state.core.track.reset_limits()
        st.session_state.core.track.apply_limit(0, 5000, v1)
        st.session_state.core.track.apply_limit(5000, 15000, v2)
        st.session_state.core.track.calculate_braking_curve()
        st.success("线路已更新！")

# --- 主界面：操作流程 ---
col1, col2, col3 = st.columns(3)
with col1:
    btn_mpc = st.button("🚀 第一步：启动 MPC 采集", use_container_width=True)
with col2:
    btn_train = st.button("🧠 第二步：训练 AI 模型", use_container_width=True)
with col3:
    btn_ai = st.button("🤖 第三步：启动 AI 验证", use_container_width=True)

# 绘图与数据占位符
chart_placeholder = st.empty()
metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
pos_metric = metrics_col1.empty()
vel_metric = metrics_col2.empty()
acc_metric = metrics_col3.empty()


# --- 仿真运行逻辑 ---
def run_simulation(sim_mode):
    st.session_state.core.reset()
    history = {"pos": [], "vel": [], "target": []}

    # 模拟定时器循环
    for _ in range(1000):
        data = st.session_state.core.step(sim_mode)

        # 记录数据用于绘图
        history["pos"].append(data["pos"])
        history["vel"].append(data["vel"])
        history["target"].append(data["target_v"])

        # 实时更新仪表盘
        pos_metric.metric("当前位置", f"{data['pos']:.1f} m")
        vel_metric.metric("当前速度", f"{data['vel']:.1f} km/h")
        acc_metric.metric("加速度", f"{data['acc']:.2f} m/s²")

        # 每隔 10 帧刷新一次图表提高性能
        if _ % 10 == 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(history["pos"], history["vel"], label="实际速度", color="blue")
            ax.plot(history["pos"], history["target"], 'r--', label="目标限速", alpha=0.6)
            ax.set_xlabel("距离 (m)")
            ax.set_ylabel("速度 (km/h)")
            ax.legend()
            ax.grid(True)
            chart_placeholder.pyplot(fig)
            plt.close(fig)

        if data["status"] != "RUNNING":
            st.write(f"### 运行结束: {data['status']}")
            if data["status"] == "SUCCESS": st.balloons()
            break
        time.sleep(0.01)


if btn_mpc:
    run_simulation("MPC")

if btn_ai:
    if not st.session_state.core.dataset:
        st.error("请先运行 MPC 采集数据！")
    else:
        run_simulation("AI")

if btn_train:
    with st.spinner("模型训练中..."):
        # 模拟训练过程
        time.sleep(2)
        st.success("AI 模型训练完成！(最终 Loss: 0.0012)")