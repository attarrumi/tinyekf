import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
df = pd.read_csv('ekf_tracking_data.csv')

# Create subplots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Position tracking
ax1.plot(df['step'], df['position'], 'b-', label='Estimated Position', linewidth=2)
ax1.plot(df['step'], df['measurement'], 'ro', label='Measurements', markersize=4)
ax1.fill_between(df['step'], 
                 df['position'] - np.sqrt(df['position_variance']), 
                 df['position'] + np.sqrt(df['position_variance']),
                 alpha=0.3, color='blue', label='Position Uncertainty')
ax1.set_xlabel('Time Step')
ax1.set_ylabel('Position')
ax1.set_title('Position Tracking')
ax1.legend()
ax1.grid(True)

# Plot 2: Velocity and Acceleration
ax2.plot(df['step'], df['velocity'], 'g-', label='Velocity', linewidth=2)
ax2.plot(df['step'], df['acceleration'], 'r-', label='Acceleration', linewidth=2)
ax2.fill_between(df['step'], 
                 df['velocity'] - np.sqrt(df['velocity_variance']), 
                 df['velocity'] + np.sqrt(df['velocity_variance']),
                 alpha=0.3, color='green', label='Velocity Uncertainty')
ax2.set_xlabel('Time Step')
ax2.set_ylabel('State Value')
ax2.set_title('Velocity and Acceleration')
ax2.legend()
ax2.grid(True)

# Plot 3: Innovation sequence
ax3.plot(df['step'], df['innovation'], 'mo-', label='Innovation', linewidth=2)
innovation_std = np.sqrt(0.5)  # Known measurement noise
ax3.axhline(y=0, color='k', linestyle='--', alpha=0.7)
ax3.fill_between(df['step'], -innovation_std, innovation_std, 
                 alpha=0.3, color='purple', label='Expected Innovation Range')
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Innovation')
ax3.set_title('Innovation Sequence')
ax3.legend()
ax3.grid(True)

# Plot 4: Variance convergence
ax4.semilogy(df['step'], df['position_variance'], 'b-', label='Position Variance', linewidth=2)
ax4.semilogy(df['step'], df['velocity_variance'], 'g-', label='Velocity Variance', linewidth=2)
ax4.semilogy(df['step'], df['acceleration_variance'], 'r-', label='Acceleration Variance', linewidth=2)
ax4.set_xlabel('Time Step')
ax4.set_ylabel('Variance (log scale)')
ax4.set_title('Covariance Convergence')
ax4.legend()
ax4.grid(True)

plt.tight_layout()
plt.savefig('ekf_performance_plots.png', dpi=300, bbox_inches='tight')
plt.show()

# Print statistics
print("=== EKF Performance Statistics ===")
print(f"Final Position: {df['position'].iloc[-1]:.4f} ± {np.sqrt(df['position_variance'].iloc[-1]):.4f}")
print(f"Final Velocity: {df['velocity'].iloc[-1]:.4f} ± {np.sqrt(df['velocity_variance'].iloc[-1]):.4f}")
print(f"Final Acceleration: {df['acceleration'].iloc[-1]:.4f} ± {np.sqrt(df['acceleration_variance'].iloc[-1]):.4f}")
print(f"Average Innovation: {df['innovation'].mean():.4f}")
print(f"Innovation Std: {df['innovation'].std():.4f}")
print(f"Expected Innovation Std: {innovation_std:.4f}")
