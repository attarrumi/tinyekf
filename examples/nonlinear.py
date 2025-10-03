# plot_circular.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read CSV data
df = pd.read_csv('ekf_circular.csv')

# Create figure with subplots
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

fig.suptitle('Extended Kalman Filter - Circular Motion Tracking\n(Constant Velocity Model with Model Mismatch)', 
             fontsize=16, fontweight='bold')

# Plot 1: 2D Circular Trajectory (Large plot)
ax1 = fig.add_subplot(gs[0:2, 0:2])
ax1.plot(df['true_x'], df['true_y'], 'g-', label='True Trajectory', linewidth=2.5)
ax1.plot(df['meas_x'], df['meas_y'], 'r.', label='Noisy Measurements', alpha=0.3, markersize=3)
ax1.plot(df['est_x'], df['est_y'], 'b-', label='EKF Estimate', linewidth=2)

# Mark start and end points
ax1.plot(df['true_x'].iloc[0], df['true_y'].iloc[0], 'go', markersize=12, label='Start', zorder=5)
ax1.plot(df['true_x'].iloc[-1], df['true_y'].iloc[-1], 'rs', markersize=12, label='End', zorder=5)

# Draw circle for reference
circle = plt.Circle((0, 0), 5.0, color='gray', fill=False, linestyle='--', linewidth=1, alpha=0.5, label='Reference Circle')
ax1.add_patch(circle)

ax1.set_xlabel('X Position (m)', fontsize=12)
ax1.set_ylabel('Y Position (m)', fontsize=12)
ax1.set_title('Circular Trajectory Tracking', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.axis('equal')
ax1.set_xlim(-6, 6)
ax1.set_ylim(-6, 6)

# Plot 2: Distance Error over Time
ax2 = fig.add_subplot(gs[0, 2])
ax2.plot(df['step'], df['distance_error'], 'b-', linewidth=1.5)
ax2.axhline(y=df['distance_error'].mean(), color='r', linestyle='--', 
            label=f'Mean: {df["distance_error"].mean():.3f}m', linewidth=2)
ax2.fill_between(df['step'], 0, df['distance_error'], alpha=0.3, color='blue')
ax2.set_xlabel('Time Step', fontsize=10)
ax2.set_ylabel('Distance Error (m)', fontsize=10)
ax2.set_title('Position Error Magnitude', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# Plot 3: X and Y Position Errors
ax3 = fig.add_subplot(gs[1, 2])
ax3.plot(df['step'], df['error_x'], 'b-', label='X Error', linewidth=1.5, alpha=0.7)
ax3.plot(df['step'], df['error_y'], 'r-', label='Y Error', linewidth=1.5, alpha=0.7)
ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=1)
ax3.fill_between(df['step'], df['error_x'], 0, alpha=0.2, color='blue')
ax3.fill_between(df['step'], df['error_y'], 0, alpha=0.2, color='red')
ax3.set_xlabel('Time Step', fontsize=10)
ax3.set_ylabel('Error (m)', fontsize=10)
ax3.set_title('Component-wise Errors', fontsize=12, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# Plot 4: X Position Tracking
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(df['step'], df['true_x'], 'g-', label='True', linewidth=2)
ax4.plot(df['step'], df['meas_x'], 'r.', label='Measured', alpha=0.3, markersize=2)
ax4.plot(df['step'], df['est_x'], 'b-', label='Estimated', linewidth=2)
ax4.set_xlabel('Time Step', fontsize=10)
ax4.set_ylabel('X Position (m)', fontsize=10)
ax4.set_title('X Position Tracking', fontsize=12, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# Plot 5: Y Position Tracking
ax5 = fig.add_subplot(gs[2, 1])
ax5.plot(df['step'], df['true_y'], 'g-', label='True', linewidth=2)
ax5.plot(df['step'], df['meas_y'], 'r.', label='Measured', alpha=0.3, markersize=2)
ax5.plot(df['step'], df['est_y'], 'b-', label='Estimated', linewidth=2)
ax5.set_xlabel('Time Step', fontsize=10)
ax5.set_ylabel('Y Position (m)', fontsize=10)
ax5.set_title('Y Position Tracking', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# Plot 6: Uncertainty Evolution (Covariance)
ax6 = fig.add_subplot(gs[2, 2])
sigma_x = np.sqrt(df['cov_xx'])
sigma_y = np.sqrt(df['cov_yy'])
ax6.plot(df['step'], sigma_x, 'b-', label='σ_x', linewidth=2)
ax6.plot(df['step'], sigma_y, 'r-', label='σ_y', linewidth=2)
ax6.fill_between(df['step'], sigma_x, alpha=0.2, color='blue')
ax6.fill_between(df['step'], sigma_y, alpha=0.2, color='red')
ax6.set_xlabel('Time Step', fontsize=10)
ax6.set_ylabel('Std Deviation (m)', fontsize=10)
ax6.set_title('Uncertainty Evolution', fontsize=12, fontweight='bold')
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.3)

plt.savefig('ekf_circular_results.png', dpi=300, bbox_inches='tight')
print("✓ Plot saved as 'ekf_circular_results.png'")

# ============ STATISTICS ============
print("\n" + "="*60)
print("     CIRCULAR MOTION TRACKING - PERFORMANCE STATISTICS")
print("="*60)

# Position Errors
print("\n📍 POSITION ERRORS:")
print(f"  Mean Distance Error    : {df['distance_error'].mean():.6f} m")
print(f"  RMS Distance Error     : {np.sqrt((df['distance_error']**2).mean()):.6f} m")
print(f"  Max Distance Error     : {df['distance_error'].max():.6f} m")
print(f"  Min Distance Error     : {df['distance_error'].min():.6f} m")
print(f"  Std Distance Error     : {df['distance_error'].std():.6f} m")

print(f"\n  Mean X Error           : {df['error_x'].mean():.6f} m")
print(f"  Mean Y Error           : {df['error_y'].mean():.6f} m")
print(f"  RMS X Error            : {np.sqrt((df['error_x']**2).mean()):.6f} m")
print(f"  RMS Y Error            : {np.sqrt((df['error_y']**2).mean()):.6f} m")

# Covariance
print(f"\n📊 UNCERTAINTY (Final Covariance):")
print(f"  Final σ_x              : {sigma_x.iloc[-1]:.6f} m")
print(f"  Final σ_y              : {sigma_y.iloc[-1]:.6f} m")
print(f"  Initial σ_x            : {sigma_x.iloc[0]:.6f} m")
print(f"  Initial σ_y            : {sigma_y.iloc[0]:.6f} m")

# Circular motion accuracy
radius_estimated = np.sqrt(df['est_x']**2 + df['est_y']**2)
radius_true = 5.0
print(f"\n🔄 CIRCULAR MOTION ACCURACY:")
print(f"  True Radius            : {radius_true:.6f} m")
print(f"  Mean Estimated Radius  : {radius_estimated.mean():.6f} m")
print(f"  Radius Error           : {abs(radius_estimated.mean() - radius_true):.6f} m")
print(f"  Radius Std Deviation   : {radius_estimated.std():.6f} m")

# Measurement noise statistics
meas_noise_x = df['meas_x'] - df['true_x']
meas_noise_y = df['meas_y'] - df['true_y']
print(f"\n📡 MEASUREMENT NOISE:")
print(f"  X Noise Mean           : {meas_noise_x.mean():.6f} m")
print(f"  Y Noise Mean           : {meas_noise_y.mean():.6f} m")
print(f"  X Noise Std            : {meas_noise_x.std():.6f} m")
print(f"  Y Noise Std            : {meas_noise_y.std():.6f} m")

# Filter performance
improvement_x = meas_noise_x.std() / df['error_x'].std()
improvement_y = meas_noise_y.std() / df['error_y'].std()
print(f"\n⚡ FILTER PERFORMANCE:")
print(f"  X Noise Reduction      : {improvement_x:.2f}x")
print(f"  Y Noise Reduction      : {improvement_y:.2f}x")
print(f"  Overall Improvement    : {(improvement_x + improvement_y)/2:.2f}x")

# Consistency check (errors within uncertainty bounds)
within_bounds_x = np.abs(df['error_x']) <= sigma_x
within_bounds_y = np.abs(df['error_y']) <= sigma_y
print(f"\n✓ CONSISTENCY CHECK (±1σ):")
print(f"  X errors within bounds : {within_bounds_x.sum()}/{len(df)} ({100*within_bounds_x.mean():.1f}%)")
print(f"  Y errors within bounds : {within_bounds_y.sum()}/{len(df)} ({100*within_bounds_y.mean():.1f}%)")

print("\n" + "="*60)
print("\n✓ Analysis complete!")

# ============ ADDITIONAL PLOTS ============

# Create second figure for detailed analysis
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle('Detailed Circular Motion Analysis', fontsize=14, fontweight='bold')

# Plot 7: Error Histogram
ax7 = axes2[0, 0]
ax7.hist(df['distance_error'], bins=30, alpha=0.7, color='blue', edgecolor='black')
ax7.axvline(df['distance_error'].mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {df["distance_error"].mean():.3f}m')
ax7.axvline(df['distance_error'].median(), color='g', linestyle='--', linewidth=2, label=f'Median: {df["distance_error"].median():.3f}m')
ax7.set_xlabel('Distance Error (m)', fontsize=11)
ax7.set_ylabel('Frequency', fontsize=11)
ax7.set_title('Error Distribution', fontsize=12, fontweight='bold')
ax7.legend()
ax7.grid(True, alpha=0.3)

# Plot 8: Radius Tracking
ax8 = axes2[0, 1]
ax8.plot(df['step'], radius_estimated, 'b-', label='Estimated', linewidth=2)
ax8.axhline(y=radius_true, color='g', linestyle='--', linewidth=2, label='True Radius')
ax8.fill_between(df['step'], radius_true - 0.5, radius_true + 0.5, alpha=0.2, color='green')
ax8.set_xlabel('Time Step', fontsize=11)
ax8.set_ylabel('Radius (m)', fontsize=11)
ax8.set_title('Radius Estimation', fontsize=12, fontweight='bold')
ax8.legend()
ax8.grid(True, alpha=0.3)

# Plot 9: Error vs Uncertainty
ax9 = axes2[1, 0]
ax9.scatter(sigma_x, np.abs(df['error_x']), alpha=0.5, s=20, label='X', color='blue')
ax9.scatter(sigma_y, np.abs(df['error_y']), alpha=0.5, s=20, label='Y', color='red')
# Perfect correlation line
max_val = max(sigma_x.max(), sigma_y.max(), df['error_x'].abs().max(), df['error_y'].abs().max())
ax9.plot([0, max_val], [0, max_val], 'k--', linewidth=2, alpha=0.5, label='Perfect Correlation')
ax9.set_xlabel('Estimated Uncertainty (σ)', fontsize=11)
ax9.set_ylabel('Actual Error', fontsize=11)
ax9.set_title('Error vs Uncertainty Correlation', fontsize=12, fontweight='bold')
ax9.legend()
ax9.grid(True, alpha=0.3)

# Plot 10: Velocity Estimates
ax10 = axes2[1, 1]
ax10.plot(df['step'], df['est_vx'], 'b-', label='Vx', linewidth=1.5, alpha=0.7)
ax10.plot(df['step'], df['est_vy'], 'r-', label='Vy', linewidth=1.5, alpha=0.7)
ax10.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=1)
ax10.set_xlabel('Time Step', fontsize=11)
ax10.set_ylabel('Velocity (m/s)', fontsize=11)
ax10.set_title('Estimated Velocity Components', fontsize=12, fontweight='bold')
ax10.legend()
ax10.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ekf_circular_detailed.png', dpi=300, bbox_inches='tight')
print("✓ Detailed plot saved as 'ekf_circular_detailed.png'")

plt.show()