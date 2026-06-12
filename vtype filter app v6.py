import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 設定網頁標題與風格
st.set_page_config(page_title="濾網結構幾何限制與動態交互點選模擬系統", layout="wide")

st.title("💨 濾網結構幾何限制與動態點選理論模擬系統")
st.markdown("本程式已切換為**純理論計算模型**（基於達西定律與多孔介質流體力學），並整合**動態點選互動機制**。您可以在下方清單中**直接點選任意一行**，系統將即時套用該特定 V 型結構進行動態模擬。")

# 側邊欄：輸入規格
st.sidebar.header("🛠️ 1. 輸入濾網基礎規格")
dim1 = st.sidebar.number_input("濾網框邊尺寸 1 (m)", min_value=0.01, max_value=10.0, value=0.800, step=0.005, format="%.3f")
dim2 = st.sidebar.number_input("濾網框邊尺寸 2 (m)", min_value=0.01, max_value=10.0, value=0.485, step=0.005, format="%.3f")
H_total = st.sidebar.number_input("濾網外框總深度 H_total (m)", min_value=0.005, max_value=1.0, value=0.056, step=0.001, format="%.3f")

st.sidebar.header("🧪 2. 介質與流體物性")
rho = st.sidebar.number_input("空氣密度 ρ (kg/m³)", min_value=0.1, max_value=5.0, value=1.225, step=0.005, format="%.3f")
mu = st.sidebar.number_input("動力黏度 μ (Pa·s)", min_value=1e-6, max_value=1e-3, value=0.0000179, step=1e-7, format="%.7f")
kappa = st.sidebar.number_input("濾材透氣率 κ (m²)", min_value=1e-15, max_value=1e-5, value=1.5430e-9, step=1e-11, format="%.4e")
s_thickness = st.sidebar.number_input("介質厚度 s (m)", min_value=0.001, max_value=1.0, value=0.010, step=0.001, format="%.3f")

# --- 核心幾何邏輯：動態辨識最大邊 ---
W_base = max(dim1, dim2)  # 作為 V 型排布基準大邊 (例如 800mm)
L_base = min(dim1, dim2)  # 另一個邊作為單個 V 型的長度 (例如 485mm)
D = H_total              # 濾網總深度 (例如 56mm)

st.header("📊 濾網幾何結構與理論壓損清單 (可滑鼠點選任一行)")

if s_thickness >= D:
    st.error("❌ 錯誤：介質厚度 (s) 不能大於或等於濾網總深度 (H_total)！請重新調整輸入參數。")
    st.stop()

# 精確幾何與數量限制計算
P_min = 2 * s_thickness / np.sqrt(1 - (s_thickness / D)**2)
max_N_physical = int(np.floor(W_base / P_min))

if max_N_physical < 2:
    st.warning(f"⚠️ 警告：目前規格設定下，空間極限最多只能容納 {max_N_physical} 個 V 型。已強制調整範圍。")
    n_slices = np.array([2])
else:
    n_slices = np.arange(2, max_N_physical + 1, 1)

# 理論壓損計算模型 (Darcy-Forchheimer + V型入口與結構流阻修正)
def calc_theoretical_drop(v_media, mu, kappa, s, rho, two_theta_deg):
    if v_media <= 0:
        return 0.0
    # 1. 濾材本身的多孔介質黏滯阻力項 (Darcy Loss)
    dp_viscous = (mu / kappa) * v_media * s
    # 2. 濾材本身的慣性阻力項 (Inertial Loss)
    C_inertial = 0.5  
    dp_inertial = C_inertial * 0.5 * rho * (v_media ** 2)
    
    # 3. V型結構局部流阻修正 (當夾角 2θ 越小、V越密，入口與出口擠壓引起的風阻損失會提高)
    if two_theta_deg > 0:
        K_struct = 1.2 * (1.0 / np.sin(np.radians(two_theta_deg / 2.0)))
    else:
        K_struct = 0.0
    dp_structure = K_struct * 0.5 * rho * (v_media ** 2)
    
    return dp_viscous + dp_inertial + dp_structure

# 預設迎風面基準風速 (用於生成表格與尋找初始解)
v0_default = 0.7 
Q_default = v0_default * dim1 * dim2  

results = []
for N in n_slices:
    P = W_base / N  
    theta_rad = np.arctan(P / (2 * D))
    two_theta_deg = 2 * np.degrees(theta_rad)
    
    L_p_raw = D / np.cos(theta_rad)
    L_p_effective = L_p_raw - (s_thickness / np.sin(theta_rad))
    
    if L_p_effective <= 0:
        continue
        
    A_effective = 2 * N * L_p_effective * L_base
    v_media_current = Q_default / A_effective
    dp_theory_pa = calc_theoretical_drop(v_media_current, mu, kappa, s_thickness, rho, two_theta_deg)
    
    results.append({
        "V型數量 (N)": int(N),
        "V型夾角 (2θ度)": round(two_theta_deg, 2),
        "有效過濾面積 (m²)": round(A_effective, 4),
        "濾材表面風速 (m/s)": round(v_media_current, 3),
        "理論預估壓損 (Pa)": round(dp_theory_pa, 2),
        "單個 V型寬度 Pitch (m)": round(P, 4)
    })

if len(results) == 0:
    st.error("❌ 在當前限制下找不到任何物理上可行的 V 型配置。請減小介質厚度或增加外框尺寸。")
    st.stop()

# 建立基礎 DataFrame 並「由低到高」依壓損排序
df_opt = pd.DataFrame(results).sort_values(by="理論預估壓損 (Pa)").reset_index(drop=True)

# 找出預設最優解（壓損理論值最低點）
default_optimal_idx = df_opt["理論預估壓損 (Pa)"].idxmin()

st.info(f"📐 **最大邊自動判定**：系統已選定最大邊 **{W_base*1000:.0f} mm** 進行排布。清單已依**理論壓損最低**排序。您可以**直接點擊表格任意行**，下方圖表將即時套用該規格！")

# 🚀 關鍵交互程式碼：啟用單選單行（selection_mode="single-row"）與重新整理連動（on_select="rerun"）
event = st.dataframe(
    df_opt, 
    use_container_width=True,
    selection_mode="single-row",
    on_select="rerun"
)

# 判定使用者是否有動態點選特定行
selected_rows = event.get("selection", {}).get("rows", [])

if selected_rows:
    # 讀取使用者手動點選的那一行數據
    chosen_idx = selected_rows[0]
    opt_data = df_opt.loc[chosen_idx]
    status_msg = f"🎯 **目前顯示數據：您在表格中選取的自訂方案 (N = {int(opt_data['V型數量 (N)'])} 個)**"
else:
    # 預設狀態：選取理論壓損值最低之最優解
    opt_data = df_opt.loc[default_optimal_idx]
    status_msg = f"🌟 **目前顯示數據：系統預設推薦之壓損最低最佳解 (N = {int(opt_data['V型數量 (N)'])} 個)**"

# 顯示當前啟用結構的黃金三指標
st.markdown(f"### {status_msg}")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📏 當前模擬 V 型數量 (N)", f"{int(opt_data['V型數量 (N)'])} 個")
with col2:
    st.metric("📐 最低壓損對應夾角 (2θ)", f"{opt_data['V型夾角 (2θ度)']} °")
with col3:
    st.metric("🎯 預設風速(0.7 m/s)理論壓損", f"{opt_data['理論預估壓損 (Pa)']} Pa")


# --- 任意風速理論計算 ---
st.header("📈 流體力學理論壓差動態模擬")

col_v1, col_v2 = st.columns(2)
with col_v1:
    v0_input = st.number_input("請輸入要查詢的任意迎風面風速 v0 (m/s)", min_value=0.0, max_value=5.0, value=0.7, step=0.05)
with col_v2:
    unit_select = st.selectbox("選擇壓差輸出單位", ["巴斯卡 (Pa)", "毫米水柱 (mmH2O)", "毫巴 (mbar)"])

# 基於手動點選（或預設最低壓損）的結構，重新計算輸入風速下的壓損
Q_input = v0_input * dim1 * dim2
v_media_input = Q_input / opt_data["有效過濾面積 (m²)"]
dp_theory_final_pa = calc_theoretical_drop(v_media_input, mu, kappa, s_thickness, rho, opt_data["V型夾角 (2θ度)"])

if unit_select == "巴斯卡 (Pa)":
    factor = 1.0
    unit_str = "Pa"
elif unit_select == "毫米水柱 (mmH2O)":
    factor = 0.10197
    unit_str = "mmH2O"
else:
    factor = 0.01
    unit_str = "mbar"

converted_dp = dp_theory_final_pa * factor
st.subheader(f"📊 當前選定結構在風速 {v0_input} m/s 下的計算結果：")
st.success(f"👉 理論計算壓差：**{converted_dp:.3f} {unit_str}** （此時濾材表面實際風速為 {v_media_input:.3f} m/s）")


# 繪製當前選定結構的流體力學理論曲線圖
st.subheader(f"📊 N = {int(opt_data['V型數量 (N)'])} 結構之面風速 vs 預估壓損曲線")

v_range = np.linspace(0.01, 1.5, 50)
dp_theory_line = []

for v in v_range:
    Q_line = v * dim1 * dim2
    v_media_line = Q_line / opt_data["有效過濾面積 (m²)"]
    dp_line_pa = calc_theoretical_drop(v_media_line, mu, kappa, s_thickness, rho, opt_data["V型夾角 (2θ度)"])
    dp_theory_line.append(dp_line_pa * factor)

fig, ax = plt.subplots(figsize=(10, 3.5))
# 🚀【引號問題已修正】此處大括號內部直接使用雙引號，完全移除了會造成語法錯誤的反斜線
ax.plot(v_range, dp_theory_line, color='#007acc', linestyle='-', linewidth=2.5, label=f'N={int(opt_data["V型數量 (N)"])} 理論流阻特徵')
ax.axvline(x=v0_input, color='red', linestyle='--', alpha=0.7, label=f'目前查詢風速 ({v0_input} m/s)')
ax.scatter([v0_input], [converted_dp], color='red', s=80, zorder=5)

ax.set_title(f"Theoretical Curve for N = {int(opt_data['V型數量 (N)'])}", fontsize=12)
ax.set_xlabel("Face Velocity v0 (m/s)", fontsize=10)
ax.set_ylabel(f"Pressure Drop ({unit_str})", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, linestyle='--', alpha=0.5)

st.pyplot(fig)