// Example 1: Simple 2D position tracking with CSV export
const std = @import("std");
const ekf = @import("tinyekf");

pub fn example2DTracking() !void {
    std.debug.print("=== 2D Position Tracking ===\n", .{});
    const N = 4; // states: x, y, vx, vy
    const M = 2; // measurements: x, y
    const EKF = ekf.TinyEKF(N, M, f32);

    // Initialize with uncertainty
    const p_diag = [N]f32{ 1.0, 1.0, 10.0, 10.0 };
    var filter = EKF.init(p_diag);

    // Set initial state
    filter.x[0] = 0.0; // x
    filter.x[1] = 0.0; // y
    filter.x[2] = 1.0; // vx
    filter.x[3] = 0.5; // vy

    // Process noise
    const Q = [N * N]f32{
        0.1, 0,   0,   0,
        0,   0.1, 0,   0,
        0,   0,   0.5, 0,
        0,   0,   0,   0.5,
    };

    // Measurement noise
    const R = [M * M]f32{
        1.0, 0,
        0,   1.0,
    };

    const dt: f32 = 0.1;

    // State transition matrix (constant velocity model)
    const F = [N * N]f32{
        1, 0, dt, 0,
        0, 1, 0,  dt,
        0, 0, 1,  0,
        0, 0, 0,  1,
    };

    // Measurement matrix
    const H = [M * N]f32{
        1, 0, 0, 0,
        0, 1, 0, 0,
    };

    // Create CSV file
    const allocator = std.heap.page_allocator;
    const file = try std.fs.cwd().createFile("ekf_tracking.csv", .{});
    defer file.close();

    // Write CSV header
    try file.writeAll("step,true_x,true_y,meas_x,meas_y,est_x,est_y,est_vx,est_vy,cov_xx,cov_yy,error_x,error_y\n");

    // Random number generator for noise
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.milliTimestamp()));
    const random = prng.random();

    // Simulation loop
    for (0..100) |step| {
        // Predict
        const fx = [N]f32{
            filter.x[0] + filter.x[2] * dt,
            filter.x[1] + filter.x[3] * dt,
            filter.x[2],
            filter.x[3],
        };
        filter.predict(fx, F, Q);

        // True position (ground truth)
        const true_x = @as(f32, @floatFromInt(step)) * 0.1;
        const true_y = @as(f32, @floatFromInt(step)) * 0.05;

        // Simulated measurement (with noise)
        const noise_x = (random.float(f32) - 0.5) * 0.4; // noise range: -0.2 to 0.2
        const noise_y = (random.float(f32) - 0.5) * 0.2; // noise range: -0.1 to 0.1

        const z = [M]f32{
            true_x + noise_x,
            true_y + noise_y,
        };

        // Expected measurement
        const hx = [M]f32{ filter.x[0], filter.x[1] };

        // Update
        if (filter.update(z, hx, H, R)) {
            // Calculate errors
            const error_x = filter.x[0] - true_x;
            const error_y = filter.x[1] - true_y;

            const row = try std.fmt.allocPrint(allocator, "{d},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}\n", .{
                step,
                true_x,
                true_y,
                z[0],
                z[1],
                filter.x[0],
                filter.x[1],
                filter.x[2],
                filter.x[3],
                filter.P[0], // covariance x-x
                filter.P[N + 1], // covariance y-y
                error_x,
                error_y,
            });
            // Write data to CSV
            try file.writeAll(row);

            if (step % 10 == 0) {
                std.debug.print("Step {d:3}: pos=({d:.3}, {d:.3}), vel=({d:.3}, {d:.3}), error=({d:.3}, {d:.3})\n", .{
                    step,
                    filter.x[0],
                    filter.x[1],
                    filter.x[2],
                    filter.x[3],
                    error_x,
                    error_y,
                });
            }
        }
    }

    std.debug.print("\nData saved to ekf_tracking.csv\n", .{});
    std.debug.print("Run the Python script to generate plots:\n", .{});
    std.debug.print("  python3 plot_ekf.py\n\n", .{});
}
