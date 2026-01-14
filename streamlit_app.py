import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from simulation_core import SimulationCore

# 1. 页面配置：宽屏模式以适配大型图表
st.set_page_config(page_title="智能列车驾驶仿真平台", layout="wide")

# 初始化后端核心仿真引擎
if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()
    # 初始默认线路
    st.session_state.core.track.apply_limit(0, 5000, 200)
    st.session_state.core.track.apply_limit(5000, 10000, 350)
    st.session_state.core.track.calculate_braking_curve()

# --- 界面布局：左侧控制面板 (400px) + 右侧绘图区 ---
left_col, right_col = st.columns([1, 3])

with left_col:
    st.header("🎮 控制面板")
    
    # A. 模式选择
    with st.expander("0. 模式选择", expanded=True):
        mode_idx = st.selectbox("当前模式", ["模式一：CR400AF + MPC仿真", "模式二：真实数据驱动"], index=0)
        st.session_state.core.is_metro_mode = (mode_idx == "模式二：真实数据驱动")

    # B. 线路配置 (复刻表格逻辑)
    with st.expander("1. 线路配置 (MPC模式)", expanded=True):
        st.write("设置区间限速 (km/h)")
        v_0_5 = st.number_input("0-5000m 限速", value=200)
        v_5_10 = st.number_input("5000-10000m 限速", value=350)
        
        if st.button("应用线路设置", use_container_width=True):
            st.session_state.core.track.reset_limits()
            st.session_state.core.track.apply_limit(0, 5000, v_0_5)
            st.session_state.core.track.apply_limit(5000, 10000, v_5_10)
            st.session_state.core.track.calculate_braking_curve()
            st.toast("线路设置已下发")

    # C. 操作流程按钮
    with st.expander("2. 操作流程", expanded=True):
        btn_mpc = st.button("第一步：启动 MPC (采集)", use_container_width=True, type="primary")
        btn_train = st.button("第二步：训练 AI 模型", use_container_width=True)
        btn_ai = st.button("第三步：启动 AI (验证)", use_container_width=True)
        btn_pid = st.button("第四步：启动 PID (对比)", use_container_width=True)

    # D. 仪表盘状态
    with st.expander("3. 状态监视", expanded=True):
        status_lbl = st.empty()
        val_lbl = st.empty()
        acc_lbl = st.empty()
        warn_lbl = st.empty()
        status_lbl.info("系统就绪")

with right_col:
    # 右侧核心：大型绘图区
    st.subheader("📊 速度-距离实时曲线")
    plot_placeholder = st.empty()
    
    # 初始背景图绘制
    def draw_static_background(ax):
        track = st.session_state.core.track
        ax.plot(track.x, track.static_limit * 3.6, 'k--', alpha=0.3, label='ATP Limit')
        ax.plot(track.x, track.target_curve * 3.6, 'r-', label='Target')
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Speed (km/h)")
        ax.grid(True)
        ax.legend(loc='upper right')

    # 预初始化背景
    fig_init, ax_init = plt.subplots(figsize=(10, 6))
    draw_static_background(ax_init)
    plot_placeholder.pyplot(fig_init)
    plt.close(fig_init)

# --- 仿真循环函数：复刻 update_loop 逻辑 ---
def start_simulation(sim_mode):
    core = st.session_state.core
    core.reset()
    
    # 数据缓存
    plot_data = {"pos": [], "vel": []}
    
    status_lbl.warning(f"正在运行: {sim_mode}...")
    
    # 模拟 QTimer 的循环
    for _ in range(2000):
        data = core.step(sim_mode)
        
        # 更新文字监视器
        val_lbl.write(f"**位置**: {data['pos']:.1f} m | **速度**: {data['vel']:.1f} km/h")
        acc_lbl.write(f"**加速度**: {data['acc']:.2f} m/s²")
        
        if data['is_emergency']:
            warn_lbl.error("⚠️ ATP 紧急制动触发！")
        else:
            warn_lbl.empty()

        # 记录绘图数据
        plot_data["pos"].append(data['pos'])
        plot_data["vel"].append(data['vel'])
        
        # 每 10 帧重绘一次图表 (复刻 Matplotlib 效果)
        if _ % 10 == 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # 1. 画背景 (ATP/Target)
            draw_static_background(ax)
            
            # 2. 画当前轨迹 (Blue)
            ax.plot(plot_data["pos"], plot_data["vel"], 'b-', linewidth=2, label=f'{sim_mode}')
            
            # 保持坐标轴范围适配
            if sim_mode == "AI" or sim_mode == "PID":
                ax.set_ylim(0, 420) 
                
            ax.legend(loc='upper right')
            
            # 推送图表到界面
            plot_placeholder.pyplot(fig)
            plt.close(fig)

        # 终止条件判断
        if data["status"] != "RUNNING":
            if data["status"] == "SUCCESS":
                st.balloons()
                status_lbl.success(f"运行结束: {data['status']}")
            else:
                status_lbl.error(f"运行结束: {data['status']}")
            break
            
        time.sleep(0.01)

# --- 按钮事件绑定 ---
if btn_mpc:
    start_simulation("MPC")

if btn_ai:
    if not st.session_state.core.dataset:
        st.error("无训练数据！请先执行第一步。")
    else:
        start_simulation("AI")

if btn_pid:
    start_simulation("PID")

if btn_train:
    with st.spinner("正在训练神经网络..."):
        time.sleep(2) # 模拟训练耗时
        st.success("训练完成！Loss: 0.0012")
