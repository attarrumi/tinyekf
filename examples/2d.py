# plot_ekf.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read CSV data
df = pd.read_csv('ekf_tracking.csv')

# Create figure with subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Extended Kalman Filter - 2D Position Tracking', fontsize=16, fontweight='bold')

# Plot 1: X Position
ax1 = axes[0, 0]
ax1.plot(df['step'], df['true_x'], 'g-', label='True', linewidth=2)
ax1.plot(df['step'], df['meas_x'], 'r.', label='Measured', alpha=0.5, markersize=3)
ax1.plot(df['step'], df['est_x'], 'b-', label='Estimated', linewidth=2)
ax1.fill_between(df['step'], 
                  df['est_x'] - np.sqrt(df['cov_xx']), 
                  df['est_x'] + np.sqrt(df['cov_xx']), 
                  alpha=0.2, color='blue', label='±1σ')
ax1.set_xlabel('Time Step')
ax1.set_ylabel('X Position')
ax1.set_title('X Position Tracking')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Y Position
ax2 = axes[0, 1]
ax2.plot(df['step'], df['true_y'], 'g-', label='True', linewidth=2)
ax2.plot(df['step'], df['meas_y'], 'r.', label='Measured', alpha=0.5, markersize=3)
ax2.plot(df['step'], df['est_y'], 'b-', label='Estimated', linewidth=2)
ax2.fill_between(df['step'], 
                  df['est_y'] - np.sqrt(df['cov_yy']), 
                  df['est_y'] + np.sqrt(df['cov_yy']), 
                  alpha=0.2, color='blue', label='±1σ')
ax2.set_xlabel('Time Step')
ax2.set_ylabel('Y Position')
ax2.set_title('Y Position Tracking')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: 2D Trajectory
ax3 = axes[0, 2]
ax3.plot(df['true_x'], df['true_y'], 'g-', label='True', linewidth=2)
ax3.plot(df['meas_x'], df['meas_y'], 'r.', label='Measured', alpha=0.5, markersize=3)
ax3.plot(df['est_x'], df['est_y'], 'b-', label='Estimated', linewidth=2)
ax3.set_xlabel('X Position')
ax3.set_ylabel('Y Position')
ax3.set_title('2D Trajectory')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.axis('equal')

# Plot 4: X Error
ax4 = axes[1, 0]
ax4.plot(df['step'], df['error_x'], 'b-', linewidth=1.5)
ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax4.fill_between(df['step'], -np.sqrt(df['cov_xx']), np.sqrt(df['cov_xx']), 
                  alpha=0.2, color='red', label='±1σ bound')
ax4.set_xlabel('Time Step')
ax4.set_ylabel('Error (m)')
ax4.set_title('X Position Error')
ax4.legend()
ax4.grid(True, alpha=0.3)

# Plot 5: Y Error
ax5 = axes[1, 1]
ax5.plot(df['step'], df['error_y'], 'b-', linewidth=1.5)
ax5.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax5.fill_between(df['step'], -np.sqrt(df['cov_yy']), np.sqrt(df['cov_yy']), 
                  alpha=0.2, color='red', label='±1σ bound')
ax5.set_xlabel('Time Step')
ax5.set_ylabel('Error (m)')
ax5.set_title('Y Position Error')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: Velocity
ax6 = axes[1, 2]
ax6.plot(df['step'], df['est_vx'], 'b-', label='Vx', linewidth=2)
ax6.plot(df['step'], df['est_vy'], 'r-', label='Vy', linewidth=2)
ax6.set_xlabel('Time Step')
ax6.set_ylabel('Velocity (m/s)')
ax6.set_title('Estimated Velocity')
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ekf_tracking_results.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'ekf_tracking_results.png'")

# Calculate and print statistics
print("\n=== Performance Statistics ===")
print(f"Mean X Error: {df['error_x'].mean():.6f} m")
print(f"Mean Y Error: {df['error_y'].mean():.6f} m")
print(f"RMS X Error: {np.sqrt((df['error_x']**2).mean()):.6f} m")
print(f"RMS Y Error: {np.sqrt((df['error_y']**2).mean()):.6f} m")
print(f"Max X Error: {df['error_x'].abs().max():.6f} m")
print(f"Max Y Error: {df['error_y'].abs().max():.6f} m")
print(f"Final X Covariance: {df['cov_xx'].iloc[-1]:.6f}")
print(f"Final Y Covariance: {df['cov_yy'].iloc[-1]:.6f}")

plt.show()