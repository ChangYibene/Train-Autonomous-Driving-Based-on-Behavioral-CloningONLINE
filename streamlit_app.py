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
# Section 1: Initialization & Configuration
# ==========================================
st.set_page_config(
    page_title="High-Speed Train ATO Platform", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# 注入自定义 CSS (学术风格)
st.markdown("""
<style>
    .stMetric {
        background-color: #f9f9f9;
        border: 1px solid #e0e0e0;
        padding: 10px;
        border-radius: 5px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #fff;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

if 'core' not in st.session_state:
    st.session_state.core = SimulationCore()
    # === 初始化默认线路 (6个区间) ===
    # Total Distance: 15km
    track = st.session_state.core.track
    track.reset_limits()
    track.apply_limit(0, 2000, 120)      # 起步区
    track.apply_limit(2000, 5000, 250)   # 加速区
    track.apply_limit(5000, 10000, 350)  # 高速巡航区
    track.apply_limit(10000, 12000, 200) # 预减速区
    track.apply_limit(12000, 14000, 100) # 进站区
    track.apply_limit(14000, 15000, 45)  # 停车区
    track.calculate_braking_curve()

# --- 侧边栏：实验设置 ---
with st.sidebar:
    st.header("⚙️ System Configuration")
    
    with st.expander("1. Track Profile (6 Segments)", expanded=True):
        st.caption("Customize Speed Limits (km/h)")
        
        # 定义 6 个可调节区间
        c1, c2 = st.columns(2)
        v1 = c1.number_input("0 - 2km", value=120, step=10)
        v2 = c2.number_input("2 - 5km", value=250, step=10)
        
        v3 = c1.number_input("5 - 10km", value=350, step=10)
        v4 = c2.number_input("10 - 12km", value=200, step=10)
        
        v5 = c1.number_input("12 - 14km", value=100, step=10)
        v6 = c2.number_input("14 - 15km", value=45, step=10)
        
        if st.button("Apply Profile", use_container_width=True):
            track = st.session_state.core.track
            track.reset_limits()
            # 批量应用 6 段限速
            track.apply_limit(0, 2000, v1)
            track.apply_limit(2000, 5000, v2)
            track.apply_limit(5000, 10000, v3)
            track.apply_limit(10000, 12000, v4)
            track.apply_limit(12000, 14000, v5)
            track.apply_limit(14000, 15000, v6)
            
            track.calculate_braking_curve()
            st.success("6-Segment Profile Updated.")

    st.markdown("---")
    with st.expander("2. Hyperparameters (训练超参)", expanded=False):
        lr = st.selectbox("Learning Rate", [1e-2, 1e-3, 1e-4], index=1)
        train_epochs = st.slider("Epochs", 10, 200, 50)

# ==========================================
# Layout Strategy: Tabs for Workflow
# ==========================================
st.title("🚄 High-Speed Train Autonomous Driving Platform")
st.markdown("*Based on Model Predictive Control (MPC) & Behavioral Cloning (BC)*")

tab_sim, tab_train, tab_data = st.tabs([
    "🖥️ Simulation & Verification", 
    "🧠 Neural Network Training", 
    "📊 Dataset Analytics"
])

# ==========================================
# Section 2: Real-time Telemetry (Inside Tab 1)
# ==========================================
with tab_sim:
    # 四个关键 KPI 指标
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    metric_pos = col_kpi1.empty()
    metric_vel = col_kpi2.empty()
    metric_acc = col_kpi3.empty()
    metric_u   = col_kpi4.empty()

    # 初始化显示
    metric_pos.metric("Position ($s$)", "0.0 m")
    metric_vel.metric("Velocity ($v$)", "0.0 km/h")
    metric_acc.metric("Acceleration ($a$)", "0.00 m/s²")
    metric_u.metric("Control Input ($u$)", "0.00")

    # ==========================================
    # Section 3: Trajectory Visualization
    # ==========================================
    st.markdown("### 📈 Real-time Trajectory Monitor")
    plot_placeholder = st.empty()

    def render_academic_plot(history, mode):
        """
        绘制符合学术标准的 V-S 曲线 (支持复杂多区间显示)
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # 1. 绘制 ATP 限速与目标曲线 (背景)
        track = st.session_state.core.track
        ax.plot(track.x, track.static_limit * 3.6, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='ATP Limit')
        ax.plot(track.x, track.target_curve * 3.6, color='red', linestyle='-', linewidth=1.5, alpha=0.6, label='Reference Profile')
        
        # 2. 绘制实际轨迹
        if history['pos']:
            ax.plot(history['pos'], history['vel'], color='blue', linewidth=2.0, label=f'Actual ({mode})')
        
        # 3. 学术化标注
        ax.set_xlabel(r"Position $s$ (m)", fontsize=10)
        ax.set_ylabel(r"Velocity $v$ (km/h)", fontsize=10)
        ax.set_title(f"Speed-Distance Profile - {mode} Mode", fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
        ax.grid(True, linestyle=':', alpha=0.6)
        
        # 4. 动态视窗调整
        if history['pos']:
            current_x = history['pos'][-1]
            ax.set_xlim(max(0, current_x - 1000), current_x + 5000)
            ax.set_ylim(0, 420)
            
        return fig

    # ==========================================
    # Section 4: Control Logic & Feedback
    # ==========================================
    st.markdown("### 🎮 Control Panel")
    c1, c2, c3 = st.columns(3)
    
    btn_mpc = c1.button("🚀 Step 1: Run MPC (Expert)", type="primary", use_container_width=True)
    btn_ai = c3.button("🤖 Step 3: Run AI (Inference)", use_container_width=True)
    
    log_area = st.empty()

    def execute_simulation(mode):
        st.session_state.core.reset()
        history = {'pos': [], 'vel': []}
        
        # 进度条
        p_bar = st.progress(0)
        
        for step in range(3500): # 增加最大步数以适应复杂线路
            # 执行一步物理仿真
            data = st.session_state.core.step(mode)
            
            # 更新遥测数据
            metric_pos.metric("Position ($s$)", f"{data['pos']:.1f} m")
            metric_vel.metric("Velocity ($v$)", f"{data['vel']:.1f} km/h")
            metric_acc.metric("Acceleration ($a$)", f"{data['acc']:.2f} m/s²")
            # 兼容处理 u
            u_val = data.get('u', 0.0) if 'u' in data else getattr(st.session_state.core.mpc, 'last_u', 0.0)
            metric_u.metric("Control Input ($u$)", f"{u_val:.2f}")
            
            # 记录历史
            history['pos'].append(data['pos'])
            history['vel'].append(data['vel'])
            
            # 刷新图表 - 降频处理保证流畅度
            if step % 15 == 0:
                fig = render_academic_plot(history, mode)
                plot_placeholder.pyplot(fig)
                plt.close(fig)
                p_bar.progress(min(step / 3000, 1.0))
            
            # 终止条件判断
            if data['status'] != "RUNNING":
                if data['status'] == "SUCCESS":
                    st.balloons()
                    log_area.success(f"✅ Mission Accomplished: {data['status']}")
                elif data['status'] == "STALL":
                    log_area.error("⚠️ Train Stalled! (Output too low, please train model)")
                else:
                    log_area.warning(f"⚠️ Simulation Ended: {data['status']}")
                break
            
            time.sleep(0.002) # 极速模式

    if btn_mpc:
        execute_simulation("MPC")
        st.session_state['has_data'] = True
    
    if btn_ai:
        if not st.session_state.core.dataset:
            st.error("⛔ Data not found. Please run MPC to collect data first.")
        else:
            execute_simulation("AI")

# ==========================================
# Section 5: Deep Learning Pipeline (Tab 2)
# ==========================================
with tab_train:
    st.markdown("### 🧠 Behavioral Cloning (BC) Training")
    
    col_t1, col_t2 = st.columns([1, 2])
    
    with col_t1:
        st.info("Training Status")
        data_count = len(st.session_state.core.dataset)
        st.write(f"**Samples Collected:** {data_count}")
        st.write(f"**Target Device:** CPU")
        
        btn_train = st.button("🔥 Step 2: Start Training", use_container_width=True)
    
    with col_t2:
        loss_chart = st.line_chart(pd.DataFrame(columns=["MSE Loss"]))
        train_log = st.empty()
        
    if btn_train:
        if data_count == 0:
            st.error("Dataset is empty!")
        else:
            # === PyTorch Training Loop ===
            try:
                # 1. 准备数据
                train_log.info("Preprocessing tensors...")
                dataset = st.session_state.core.dataset
                
                scalars = [item[0][0] for item in dataset]
                seqs = [item[0][1] for item in dataset]
                targets = [item[1] for item in dataset]
                
                t_scalars = torch.tensor(scalars, dtype=torch.float32)
                t_seqs = torch.tensor(seqs, dtype=torch.float32).unsqueeze(1) # [Batch, 1, 50]
                t_targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)
                
                # 2. 初始化网络
                net = st.session_state.core.net
                net.train()
                optimizer = optim.Adam(net.parameters(), lr=lr)
                criterion = nn.MSELoss()
                
                # 3. 训练循环
                train_log.info(f"Training for {train_epochs} epochs...")
                prog_train = st.progress(0)
                
                for epoch in range(train_epochs):
                    optimizer.zero_grad()
                    outputs = net(t_scalars, t_seqs)
                    loss = criterion(outputs, t_targets)
                    loss.backward()
                    optimizer.step()
                    
                    # Log Loss
                    current_loss = loss.item()
                    loss_chart.add_rows([current_loss])
                    prog_train.progress((epoch + 1) / train_epochs)
                    
                    time.sleep(0.02)
                
                # 4. 保存模型
                net.eval()
                st.session_state.core.net = net
                train_log.success(f"Training Complete! Final Loss: {current_loss:.6f}")
                
            except Exception as e:
                st.error(f"Training Failed: {str(e)}")

# ==========================================
# Section 6: Data Analytics (Tab 3)
# ==========================================
with tab_data:
    st.markdown("### 📊 Dataset Distribution Analysis")
    if st.session_state.core.dataset:
        actions = [item[1] for item in st.session_state.core.dataset]
        
        fig_hist, ax_hist = plt.subplots(figsize=(10, 4))
        ax_hist.hist(actions, bins=50, color='#1f77b4', alpha=0.7, edgecolor='black')
        ax_hist.set_title("Distribution of MPC Expert Actions")
        ax_hist.set_xlabel("Control Input $u$ (-1.0 to 1.0)")
        ax_hist.set_ylabel("Frequency")
        ax_hist.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig_hist)
        
        st.markdown(f"**Mean Action:** {np.mean(actions):.4f}")
        st.markdown(f"**Std Dev:** {np.std(actions):.4f}")
    else:
        st.info("No data available yet. Run MPC simulation first.")
