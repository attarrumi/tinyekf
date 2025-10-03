// Example 2: Circular motion tracking

const std = @import("std");
const ekf = @import("tinyekf");

pub fn exampleCircularTracking() !void {
    const allocator = std.heap.page_allocator;

    std.debug.print("\n=== Circular Motion Tracking ===\n", .{});
    const N = 4; // states: x, y, vx, vy
    const M = 2; // measurements: x, y
    const EKF = ekf.TinyEKF(N, M, f32);

    const p_diag = [N]f32{ 1.0, 1.0, 10.0, 10.0 };
    var filter = EKF.init(p_diag);

    // Initial state
    filter.x[0] = 5.0; // x (radius)
    filter.x[1] = 0.0; // y
    filter.x[2] = 0.0; // vx
    filter.x[3] = 1.0; // vy

    const Q = [N * N]f32{
        0.1, 0,   0,   0,
        0,   0.1, 0,   0,
        0,   0,   0.5, 0,
        0,   0,   0,   0.5,
    };

    const R = [M * M]f32{
        1.0, 0,
        0,   1.0,
    };

    const dt: f32 = 0.1;
    const radius: f32 = 5.0;
    const omega: f32 = 0.2; // angular velocity

    // Create CSV
    const file = try std.fs.cwd().createFile("ekf_circular.csv", .{});
    defer file.close();
    // Added covariance columns
    try file.writeAll("step,true_x,true_y,true_vx,true_vy,meas_x,meas_y,est_x,est_y,est_vx,est_vy,error_x,error_y,error_vx,error_vy,distance_error,cov_xx,cov_yy,cov_vx_vx,cov_vy_vy\n");

    var prng = std.Random.DefaultPrng.init(@intCast(std.time.milliTimestamp()));
    const random = prng.random();

    for (0..100) |step| {
        const t = @as(f32, @floatFromInt(step)) * dt;

        // True circular motion
        const true_x = radius * @cos(omega * t);
        const true_y = radius * @sin(omega * t);
        const true_vx = -radius * omega * @sin(omega * t);
        const true_vy = radius * omega * @cos(omega * t);

        // State transition (constant velocity model - will have model error!)
        const F = [N * N]f32{
            1, 0, dt, 0,
            0, 1, 0,  dt,
            0, 0, 1,  0,
            0, 0, 0,  1,
        };

        const fx = [N]f32{
            filter.x[0] + filter.x[2] * dt,
            filter.x[1] + filter.x[3] * dt,
            filter.x[2],
            filter.x[3],
        };

        filter.predict(fx, F, Q);

        // Noisy measurements
        const noise_x = (random.float(f32) - 0.5) * 0.4;
        const noise_y = (random.float(f32) - 0.5) * 0.4;

        const z = [M]f32{
            true_x + noise_x,
            true_y + noise_y,
        };

        const H = [M * N]f32{
            1, 0, 0, 0,
            0, 1, 0, 0,
        };

        const hx = [M]f32{ filter.x[0], filter.x[1] };

        if (filter.update(z, hx, H, R)) {
            const error_x = filter.x[0] - true_x;
            const error_y = filter.x[1] - true_y;
            const error_vx = filter.x[2] - true_vx;
            const error_vy = filter.x[3] - true_vy;
            const dist_error = @sqrt(error_x * error_x + error_y * error_y);

            // Get covariance matrix diagonal elements
            const cov_xx = filter.P[0 * N + 0]; // P[0,0]
            const cov_yy = filter.P[1 * N + 1]; // P[1,1]
            const cov_vx_vx = filter.P[2 * N + 2]; // P[2,2]
            const cov_vy_vy = filter.P[3 * N + 3]; // P[3,3]

            const row = try std.fmt.allocPrint(allocator, "{d},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}\n", .{
                step,
                true_x,
                true_y,
                true_vx,
                true_vy,
                z[0],
                z[1],
                filter.x[0],
                filter.x[1],
                filter.x[2],
                filter.x[3],
                error_x,
                error_y,
                error_vx,
                error_vy,
                dist_error,
                cov_xx,
                cov_yy,
                cov_vx_vx,
                cov_vy_vy,
            });
            defer allocator.free(row);

            try file.writeAll(row);

            if (step % 10 == 0) {
                std.debug.print("Step {d:3}: pos=({d:.3}, {d:.3}), error={d:.3}m\n", .{
                    step,
                    filter.x[0],
                    filter.x[1],
                    dist_error,
                });
            }
        }
    }

    std.debug.print("\nData saved to ekf_circular.csv\n", .{});
}
