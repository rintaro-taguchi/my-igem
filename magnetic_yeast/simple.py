import matplotlib
matplotlib.use('Agg')  # この行を追加
import numpy as np
import matplotlib.pyplot as plt

# --- パラメータ設定 ---
# 磁石に関するパラメータ
B0 = 0.1  # 磁石表面での磁場強度 [T] (例: ネオジム磁石の一部)
L = 0.001 # 基準距離 [m] (磁石の有効半径や、磁場がB0となる仮想的な距離)

# 磁性ビーズに関するパラメータ
# 磁化率 (chi_v * V_bead の積として考える)
# χ_v: 体積磁化率 (超常磁性ナノ粒子の典型値 0.1 - 10 程度)
# V_bead: ビーズの体積 (例: 直径1μmのビーズの場合 5.2e-19 m^3)
# ここでは、磁場によってビーズに生じる磁気モーメントの比例定数として一括で定義
# μ0 * chi_v * V_bead を一つの定数として扱う (μ0は真空の透磁率 4πe-7 H/m)
# 簡単化のため、外部磁場によって生じる磁気モーメント m = CHI_CONST * B と仮定
# 実際の物理単位と厳密に合わせるには、もっと詳細な設定が必要だが、
# ここでは「Bに比例する磁気モーメント」というコンセプトを表現する
CHI_CONST = 5.0e-15 # [J/T^2] or [H * m^3] (ビーズの磁化率と体積を合わせた仮の定数)

# 距離の範囲
x = np.linspace(0.001, 0.02, 500)  # 磁石からの距離 [m], 1mmから20mmまで

# --- 関数定義 ---
# 磁場B(x)を計算する関数 (棒磁石の端からの磁場を近似)
# B(x) = B0 * (L/x)^3
def calculate_magnetic_field(distance, B_strength_at_L, reference_length):
    # 距離がreference_lengthよりも近い場合は、reference_lengthでクリップして無限大を避ける
    distance = np.maximum(distance, reference_length * 0.5) # 磁石に近すぎると発散するので下限を設ける
    return B_strength_at_L * (reference_length / distance)**3

# 磁場B(x)の勾配dB/dxを計算する関数
# dB/dx = -3 * B0 * L^3 / x^4
def calculate_magnetic_field_gradient(distance, B_strength_at_L, reference_length):
    # 同様に下限を設ける
    distance = np.maximum(distance, reference_length * 0.5)
    return -3 * B_strength_at_L * (reference_length**3) / (distance**4)

# 磁気モーメントm(x)を計算する関数 (m = CHI_CONST * B)
def calculate_magnetic_moment(magnetic_field, chi_constant):
    return chi_constant * magnetic_field

# 磁気勾配力F(x)を計算する関数 (F = m * dB/dx)
def calculate_magnetic_gradient_force(magnetic_moment, magnetic_field_gradient):
    return magnetic_moment * magnetic_field_gradient

# --- 計算実行 ---
B_field = calculate_magnetic_field(x, B0, L)
dB_dx = calculate_magnetic_field_gradient(x, B0, L)
magnetic_moment = calculate_magnetic_moment(B_field, CHI_CONST)
force = calculate_magnetic_gradient_force(magnetic_moment, dB_dx)

# --- 結果の可視化 ---
plt.figure(figsize=(10, 6))
plt.plot(x * 1000, np.abs(force), label='Magnetic Gradient Force (|F|)', color='red')
plt.yscale('log')
plt.xlabel('Distance from Magnet [mm]')
plt.ylabel('Magnetic Gradient Force [N] (log scale)')
plt.title('Magnetic Gradient Force vs. Distance from Magnet (1D model)')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.savefig('magnetic_force_plot.png', dpi=300, bbox_inches='tight')  # ファイルに保存
print("グラフを magnetic_force_plot.png に保存しました")

# 特定の距離での力を確認 (例: 1mmと5mm)
distance_1mm = 0.001
distance_5mm = 0.005
print(f"Force at {distance_1mm*1000} mm: {np.abs(calculate_magnetic_gradient_force(calculate_magnetic_moment(calculate_magnetic_field(distance_1mm, B0, L), CHI_CONST), calculate_magnetic_field_gradient(distance_1mm, B0, L))):.2e} N")
print(f"Force at {distance_5mm*1000} mm: {np.abs(calculate_magnetic_gradient_force(calculate_magnetic_moment(calculate_magnetic_field(distance_5mm, B0, L), CHI_CONST), calculate_magnetic_field_gradient(distance_5mm, B0, L))):.2e} N")