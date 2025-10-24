import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- パラメータ設定 (simple.pyと同じ値を使用) ---
B0 = 0.1  # 磁石表面での磁場強度 [T]
L = 0.001 # 基準距離 [m]
CHI_CONST = 5.0e-15 # 磁化率定数 [J/T^2]

# ビーズの物理パラメータ
bead_mass = 1e-12  # ビーズの質量 [kg] (1μmビーズの概算)
drag_coefficient = 6 * np.pi * 1e-3 * 0.5e-6  # ストークス抵抗 (水中、半径0.5μm)

# シミュレーションパラメータ
dt = 1e-6  # 時間刻み [s]
total_time = 0.02  # 総シミュレーション時間 [s]
n_steps = int(total_time / dt)

# --- 関数定義 (simple.pyと同じ) ---
def calculate_magnetic_field(distance, B_strength_at_L, reference_length):
    distance = np.maximum(distance, reference_length * 0.5)
    return B_strength_at_L * (reference_length / distance)**3

def calculate_magnetic_field_gradient(distance, B_strength_at_L, reference_length):
    distance = np.maximum(distance, reference_length * 0.5)
    return -3 * B_strength_at_L * (reference_length**3) / (distance**4)

def calculate_magnetic_gradient_force(position):
    B_field = calculate_magnetic_field(position, B0, L)
    dB_dx = calculate_magnetic_field_gradient(position, B0, L)
    magnetic_moment = CHI_CONST * B_field
    return magnetic_moment * dB_dx

# --- 複数のビーズの初期条件設定 ---
n_beads = 5
initial_positions = np.linspace(0.02, 0.005, n_beads)  # 20mmから5mmの範囲に配置
positions = initial_positions.copy()
velocities = np.zeros(n_beads)

# データ保存用配列
position_history = np.zeros((n_steps, n_beads))
time_array = np.linspace(0, total_time, n_steps)

# --- 物理シミュレーション ---
print("シミュレーション実行中...")
for i in range(n_steps):
    for j in range(n_beads):
        # 磁気力計算
        magnetic_force = calculate_magnetic_gradient_force(positions[j])
        
        # 抵抗力 (速度に比例)
        drag_force = -drag_coefficient * velocities[j]
        
        # 総力
        total_force = magnetic_force + drag_force
        
        # 運動方程式 (F = ma)
        acceleration = total_force / bead_mass
        
        # 位置と速度の更新 (Euler法)
        velocities[j] += acceleration * dt
        positions[j] += velocities[j] * dt
        
        # 磁石に近づきすぎないよう下限設定
        positions[j] = max(positions[j], L * 0.5)
    
    position_history[i] = positions.copy()

print("シミュレーション完了")

# --- 静的プロット作成 ---
plt.figure(figsize=(12, 8))

# サブプロット1: 時間変化
plt.subplot(2, 2, 1)
for j in range(n_beads):
    plt.plot(time_array * 1000, position_history[:, j] * 1000, 
             label=f'Bead {j+1} (初期: {initial_positions[j]*1000:.1f}mm)')
plt.xlabel('Time [ms]')
plt.ylabel('Position [mm]')
plt.title('Bead Position vs Time')
plt.legend()
plt.grid(True)

# サブプロット2: 磁場分布
plt.subplot(2, 2, 2)
x_field = np.linspace(0.001, 0.02, 200)
B_field_plot = calculate_magnetic_field(x_field, B0, L)
plt.plot(x_field * 1000, B_field_plot, 'b-', linewidth=2)
plt.xlabel('Distance from Magnet [mm]')
plt.ylabel('Magnetic Field [T]')
plt.title('Magnetic Field Distribution')
plt.grid(True)
plt.yscale('log')

# サブプロット3: 力の分布
plt.subplot(2, 2, 3)
force_plot = []
for x in x_field:
    force_plot.append(abs(calculate_magnetic_gradient_force(x)))
plt.plot(x_field * 1000, force_plot, 'r-', linewidth=2)
plt.xlabel('Distance from Magnet [mm]')
plt.ylabel('Magnetic Force [N]')
plt.title('Magnetic Force vs Distance')
plt.grid(True)
plt.yscale('log')

# サブプロット4: 最終位置の比較
plt.subplot(2, 2, 4)
plt.bar(range(1, n_beads+1), initial_positions * 1000, alpha=0.5, label='Initial Position')
plt.bar(range(1, n_beads+1), position_history[-1] * 1000, alpha=0.7, label='Final Position')
plt.xlabel('Bead Number')
plt.ylabel('Position [mm]')
plt.title('Initial vs Final Positions')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('/home/trintaro/igem_keio/magnetic_yeast/bead_simulation.png', dpi=300, bbox_inches='tight')
print("結果を bead_simulation.png に保存しました")

# --- アニメーション作成 ---
print("アニメーション作成中...")
fig, ax = plt.subplots(figsize=(12, 6))

# 磁石の描画
magnet_x = 0
magnet_size = 2
ax.add_patch(plt.Rectangle((magnet_x-0.5, -1), 1, 2, color='gray', alpha=0.8))
ax.text(magnet_x, -1.5, 'Magnet', ha='center', fontsize=12, weight='bold')

# ビーズの色設定
colors = ['red', 'blue', 'green', 'orange', 'purple']

# アニメーション関数
def animate(frame):
    ax.clear()
    
    # 磁石の再描画
    ax.add_patch(plt.Rectangle((magnet_x-0.5, -1), 1, 2, color='gray', alpha=0.8))
    ax.text(magnet_x, -1.5, 'Magnet', ha='center', fontsize=12, weight='bold')
    
    # 現在の時刻
    current_time = frame * dt * 50  # アニメーション速度調整
    time_index = min(int(current_time / dt), n_steps-1)
    
    # ビーズの描画
    for j in range(n_beads):
        bead_x = position_history[time_index, j] * 1000
        ax.scatter(bead_x, 0, s=100, c=colors[j], alpha=0.8, 
                  label=f'Bead {j+1}')
        
        # 軌跡の描画（過去の位置）
        if time_index > 50:
            trail_start = max(0, time_index - 50)
            trail_x = position_history[trail_start:time_index, j] * 1000
            trail_y = np.zeros(len(trail_x))
            ax.plot(trail_x, trail_y, color=colors[j], alpha=0.3, linewidth=1)
    
    ax.set_xlim(-2, 25)
    ax.set_ylim(-2, 2)
    ax.set_xlabel('Distance [mm]')
    ax.set_title(f'Magnetic Bead Attraction (t = {current_time*1000:.1f} ms)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

# アニメーション実行
n_frames = min(200, n_steps // 50)
anim = animation.FuncAnimation(fig, animate, frames=n_frames, interval=100, repeat=True)

# アニメーション保存
try:
    anim.save('/home/trintaro/igem_keio/magnetic_yeast/bead_attraction.gif', 
              writer='pillow', fps=10, dpi=150)
    print("アニメーションを bead_attraction.gif に保存しました")
except Exception as e:
    print(f"アニメーション保存エラー: {e}")
    print("静的プロットのみ保存されました")

# --- 結果の数値出力 ---
print("\n=== シミュレーション結果 ===")
print("初期位置 [mm] -> 最終位置 [mm] (移動距離 [mm])")
for j in range(n_beads):
    initial = initial_positions[j] * 1000
    final = position_history[-1, j] * 1000
    moved = initial - final
    print(f"Bead {j+1}: {initial:.1f} -> {final:.1f} ({moved:.1f})")

print(f"\nシミュレーション時間: {total_time*1000:.1f} ms")
print("ファイル保存場所: /home/trintaro/igem_keio/magnetic_yeast/")