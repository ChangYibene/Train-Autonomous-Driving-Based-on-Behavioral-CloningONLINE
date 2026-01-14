import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import torch.nn as nn
import torch.optim as optim
from simulation_core import SimulationCore

# ==========================================
# 1. 全局配置 & 移动端适配
# ==========================================
st.set_page_config(
    page_title="High-Speed Train ATO", 
    layout="wide", 
    initial_sidebar_state="expanded" 
    # expanded 保证 PC 端默认展开，手机端默认收起
)

# 初始化核心
if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()
    # 默认初始化
    track = st.session_state.core.track
    track.reset_limits()
    track.apply_limit(0, 3000, 150)
    track.apply_limit(3000, 10000, 350)
    track.apply_limit(10000, 15000, 80)
    track.calculate_braking_curve()

# 用于存储绘图数据的 Session State
if 'history' not in st.session_state:
    st.session_state.history = {'pos': [], 'vel': []}
if 'sim_mode' not in st.session_state:
    st.session_state.sim_mode = "Ready"

# ==========================================
# 2. 侧边栏：全权控制中心
# ==========================================
with st.sidebar:
    st.title("🎛️ 控制中心 (Control)")
    
    # --- A. 线路参数配置 (6区间全参数) ---
    with st.expander("1. 线路定义 (Track Profile)", expanded=True):
        st.caption("设置每一段的【终点位置】和【限速】")
        
        # 定义动态输入列表
        limits = []
        # 默认值预设
        defaults = [
            (2000, 120),   # Seg 1: 0-2000m, 120km/h
            (5000, 250),   # Seg 2
            (10000, 350),  # Seg 3 (高速)
            (12000, 200),  # Seg 4
            (14000, 100),  # Seg 5
            (15000, 0)     # Seg 6 (停车)
        ]
        
        last_pos = 0
        new_configs = []
        
        for i in range(6):
            st.markdown(f"**Segment {i+1}** (Start: {last_pos}m)")
            col1, col2 = st.columns(2)
            # 终点输入
            end_pos = col1.number_input(
                f"End Pos (m)", 
                min_value=last_pos+100, 
                value=defaults[i][0], 
                key=f"end_{i}"
            )
            # 限速输入
            speed = col2.number_input(
                f"Limit (km/h)", 
                value=defaults[i][1], 
                key=f"spd_{i}"
            )
            new_configs.append((last_pos, end_pos, speed))
            last_pos = end_pos # 更新下一段起点
            
        if st.button("🔄 更新线路与图表", use_container_width=True):
            track = st.session_state.core.track
            track.reset_limits()
            # 重新应用所有区间
            for cfg in new_configs:
                track.apply_limit(cfg[0], cfg[1], cfg[2])
            
            # 修正总长度并计算曲线
            track.total_dist = last_pos
            track.calculate_braking_curve()
            
            # 清空历史轨迹，重置视图
            st.session_state.history = {'pos': [], 'vel': []}
            st.session_state.sim_mode = "Ready"
            st.success("线路已更新！")

    # --- B. 仿真操作按钮 (移至左侧，防止遮挡图表) ---
    st.markdown("---")
    st.subheader("2. 运行控制 (Operation)")
    
    # 步骤 1
    if st.button("🚀 Step 1: 启动 MPC (专家)", type="primary", use_container_width=True):
        st.session_state.run_trigger = "MPC"
    
    # 步骤 2
    if st.button("🧠 Step 2: 训练 AI 模型", use_container_width=True):
        st.session_state.run_trigger = "TRAIN"

    # 步骤 3
    if st.button("🤖 Step 3: 启动 AI (接管)", use_container_width=True):
        st.session_state.run_trigger = "AI"

    # 训练超参
    with st.expander("训练参数 (Hyperparams)"):
        lr = st.selectbox("Learning Rate", [0.01, 0.001, 0.0001], index=1)
        epochs = st.slider("Epochs", 10, 200, 30)

# ==========================================
# 3. 主界面：常驻图表与数据
# ==========================================
st.title("🚄 High-Speed Train ATO Platform")

# --- 核心指标显示 (使用原生组件以适配手机) ---
# 手机端会自动换行，不再需要复杂的 CSS
kpi_cols = st.columns(4)
with kpi_cols[0]:
    metric_pos = st.empty()
    metric_pos.metric("Position", "0.0 m")
with kpi_cols[1]:
    metric_vel = st.empty()
    metric_vel.metric("Speed", "0.0 km/h")
with kpi_cols[2]:
    metric_acc = st.empty()
    metric_acc.metric("Accel", "0.00 m/s²")
with kpi_cols[3]:
    metric_u = st.empty()
    metric_u.metric("Control", "0.00")

# --- 核心：常驻绘图区 ---
plot_placeholder = st.empty()

def render_plot(history_data, mode_label):
    """
    绘制函数：无论是静态预览还是动态仿真，都调用此函数
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 1. 绘制背景 (线路配置) - 永远显示
    track = st.session_state.core.track
    # 灰色虚线：ATP限制
    ax.plot(track.x, track.static_limit * 3.6, color='#999999', linestyle='--', linewidth=1, label='ATP Limit')
    # 红色实线：目标曲线
    ax.plot(track.x, track.target_curve * 3.6, color='#FF4B4B', linestyle='-', linewidth=2, alpha=0.8, label='Target Profile')
    
    # 2. 绘制列车轨迹 (如果有)
    if len(history_data['pos']) > 0:
        ax.plot(history_data['pos'], history_data['vel'], color='#1f77b4', linewidth=2.5, label=f'Train ({mode_label})')
        
        # 动态聚焦视图 (Auto-scroll)
        curr_x = history_data['pos'][-1]
        ax.set_xlim(max(0, curr_x - 1500), max(2000, curr_x + 3500))
    else:
        # 静态视图范围
        ax.set_xlim(0, track.total_dist)

    ax.set_ylim(0, 420)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Speed (km/h)")
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper right')
    
    return fig

# 初始渲染 (加载页面时立即画出背景)
if not 'run_trigger' in st.session_state:
    fig = render_plot(st.session_state.history, st.session_state.sim_mode)
    plot_placeholder.pyplot(fig)
    plt.close(fig)

# ==========================================
# 4. 逻辑处理核心 (触发器模式)
# ==========================================
if 'run_trigger' in st.session_state:
    trigger = st.session_state.run_trigger
    del st.session_state.run_trigger # 立即清除触发位，防止刷新重跑
    
    # --- 逻辑 A: 运行仿真 (MPC 或 AI) ---
    if trigger == "MPC" or trigger == "AI":
        mode = trigger
        
        if mode == "AI" and not st.session_state.core.dataset:
            st.error("❌ 无数据！请先运行 MPC (Step 1)。")
        else:
            # 重置环境
            st.session_state.core.reset()
            history = {'pos': [], 'vel': []}
            st.session_state.sim_mode = mode
            
            p_bar = st.progress(0)
            status_area = st.empty()
            
            # 增加最大步数以跑完全程
            max_steps = 4000
            
            for step in range(max_steps):
                # 物理步进
                data = st.session_state.core.step(mode)
                
                # 数据记录
                history['pos'].append(data['pos'])
                history['vel'].append(data['vel'])
                
                # UI 刷新 (降频以提升性能)
                if step % 10 == 0:
                    # 1. 更新顶部指标
                    u_val = data.get('u', 0.0) if 'u' in data else 0.0
                    metric_pos.metric("Position", f"{data['pos']:.0f} m")
                    metric_vel.metric("Speed", f"{data['vel']:.1f} km/h")
                    metric_acc.metric("Accel", f"{data['acc']:.2f} m/s²")
                    metric_u.metric("Control", f"{u_val:.2f}")
                    
                    # 2. 更新图表
                    fig = render_plot(history, mode)
                    plot_placeholder.pyplot(fig)
                    plt.close(fig)
                    
                    p_bar.progress(min(step / max_steps, 1.0))
                
                # 结束判定
                if data['status'] != "RUNNING":
                    # 最后一帧强制刷新
                    fig = render_plot(history, mode)
                    plot_placeholder.pyplot(fig)
                    plt.close(fig)
                    
                    # 保存本次运行结果到 Session，防止刷新后消失
                    st.session_state.history = history
                    
                    if data['status'] == "SUCCESS":
                        st.balloons()
                        status_area.success(f"✅ 运行成功: {data['status']}")
                    elif data['status'] == "STALL":
                        status_area.error("⚠️ 车辆停滞 (Stall) - 动力不足")
                    else:
                        status_area.warning(f"⏹️ 运行结束: {data['status']}")
                    break
                
                time.sleep(0.001) # 极速模式

    # --- 逻辑 B: 训练网络 ---
    elif trigger == "TRAIN":
        if not st.session_state.core.dataset:
            st.error("无训练数据！")
        else:
            with st.status("正在训练神经网络...", expanded=True) as status:
                st.write("1. 准备 Tensors...")
                dataset = st.session_state.core.dataset
                scalars = [item[0][0] for item in dataset]
                seqs = [item[0][1] for item in dataset]
                targets = [item[1] for item in dataset]
                
                t_scalars = torch.tensor(scalars, dtype=torch.float32)
                t_seqs = torch.tensor(seqs, dtype=torch.float32).unsqueeze(1)
                t_targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)
                
                st.write("2. 初始化优化器...")
                net = st.session_state.core.net
                net.train()
                optimizer = optim.Adam(net.parameters(), lr=lr)
                criterion = nn.MSELoss()
                
                st.write(f"3. 迭代训练 ({epochs} Epochs)...")
                loss_chart = st.empty()
                loss_history = []
                
                for epoch in range(epochs):
                    optimizer.zero_grad()
                    outputs = net(t_scalars, t_seqs)
                    loss = criterion(outputs, t_targets)
                    loss.backward()
                    optimizer.step()
                    
                    loss_val = loss.item()
                    loss_history.append(loss_val)
                    
                    if epoch % 5 == 0:
                        loss_chart.line_chart(loss_history)
                    time.sleep(0.01)
                
                net.eval()
                st.session_state.core.net = net
                status.update(label="训练完成！", state="complete", expanded=False)
                st.success(f"模型已更新，最终 Loss: {loss_val:.5f}")
