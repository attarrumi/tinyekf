// example_usage.zig
const std = @import("std");
const ekf = @import("tinyekf");

// Example 1: Simple 2D position tracking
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

    // Simulation loop
    for (0..20) |step| {
        // Predict
        const fx = [N]f32{
            filter.x[0] + filter.x[2] * dt,
            filter.x[1] + filter.x[3] * dt,
            filter.x[2],
            filter.x[3],
        };
        filter.predict(fx, F, Q);

        // Simulated measurement (with noise)
        const true_x = @as(f32, @floatFromInt(step)) * 0.1;
        const true_y = @as(f32, @floatFromInt(step)) * 0.05;
        const z = [M]f32{
            true_x + 0.1,
            true_y + 0.05,
        };

        // Expected measurement
        const hx = [M]f32{ filter.x[0], filter.x[1] };

        // Update
        if (filter.update(z, hx, H, R)) {
            if (step % 5 == 0) {
                std.debug.print("Step {d:2}: pos=({d:.3}, {d:.3}), vel=({d:.3}, {d:.3})\n", .{
                    step,
                    filter.x[0],
                    filter.x[1],
                    filter.x[2],
                    filter.x[3],
                });
            }
        }
    }
}

// Example 2: Custom EKF with scalar updates
pub fn exampleScalarUpdates() !void {
    std.debug.print("\n=== Scalar Updates Example ===\n", .{});

    const N = 3; // states: position, velocity, acceleration
    const M = 1; // single measurement

    const CustomFilter = ekf.CustomEKF(N, M, f64);

    const p_diag = [N]f64{ 1.0, 10.0, 100.0 };
    var filter = CustomFilter.init(p_diag);

    // Set initial state
    filter.ekf.x[0] = 0.0;
    filter.ekf.x[1] = 1.0;
    filter.ekf.x[2] = 0.1;

    for (0..20) |i| {
        // Simulated measurement
        const z: f64 = @as(f64, @floatFromInt(i)) * 0.1 + 0.05;
        const hx: f64 = filter.ekf.x[0];

        // Measurement Jacobian (measuring position only)
        const h = [N]f64{ 1.0, 0.0, 0.0 };
        const r: f64 = 0.5;

        // Scalar update (more efficient than full update)
        filter.scalarUpdate(z, hx, h, r);

        // Cleanup covariance periodically
        if (i % 5 == 0) {
            filter.cleanupCovariance(1e-6, 1e6);
            std.debug.print("Step {d:2}: state=({d:.3}, {d:.3}, {d:.3})\n", .{
                i,
                filter.ekf.x[0],
                filter.ekf.x[1],
                filter.ekf.x[2],
            });
        }
    }
}

// Example 3: Sensor Fusion (simplified)
pub fn exampleSensorFusion() !void {
    std.debug.print("\n=== Sensor Fusion Example ===\n", .{});

    const N = 6; // states: x, y, z, vx, vy, vz
    const M = 3; // measurements: x, y, z (GPS)

    const EKF = ekf.TinyEKF(N, M, f32);

    const p_diag = [N]f32{ 10.0, 10.0, 10.0, 5.0, 5.0, 5.0 };
    var filter = EKF.init(p_diag);

    const dt: f32 = 0.1;

    // State transition (constant velocity)
    const F = [N * N]f32{
        1, 0, 0, dt, 0,  0,
        0, 1, 0, 0,  dt, 0,
        0, 0, 1, 0,  0,  dt,
        0, 0, 0, 1,  0,  0,
        0, 0, 0, 0,  1,  0,
        0, 0, 0, 0,  0,  1,
    };

    const Q = [N * N]f32{
        0.1, 0,   0,   0,   0,   0,
        0,   0.1, 0,   0,   0,   0,
        0,   0,   0.1, 0,   0,   0,
        0,   0,   0,   1.0, 0,   0,
        0,   0,   0,   0,   1.0, 0,
        0,   0,   0,   0,   0,   1.0,
    };

    const H = [M * N]f32{
        1, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0,
    };

    const R = [M * M]f32{
        5.0, 0,   0,
        0,   5.0, 0,
        0,   0,   5.0,
    };

    for (0..15) |step| {
        // Predict
        const fx = [N]f32{
            filter.x[0] + filter.x[3] * dt,
            filter.x[1] + filter.x[4] * dt,
            filter.x[2] + filter.x[5] * dt,
            filter.x[3],
            filter.x[4],
            filter.x[5],
        };
        filter.predict(fx, F, Q);

        // GPS measurement (every 5 steps)
        if (step % 5 == 0) {
            const z = [M]f32{
                @as(f32, @floatFromInt(step)) * 0.1,
                @as(f32, @floatFromInt(step)) * 0.05,
                100.0 + @as(f32, @floatFromInt(step)) * 0.02,
            };

            const hx = [M]f32{ filter.x[0], filter.x[1], filter.x[2] };

            _ = filter.update(z, hx, H, R);

            std.debug.print("Step {d:2}: pos=({d:.2}, {d:.2}, {d:.2})\n", .{
                step,
                filter.x[0],
                filter.x[1],
                filter.x[2],
            });
        }
    }
}

// pub fn main() !void {
//     try example2DTracking();
//     try exampleScalarUpdates();
//     try exampleSensorFusion();

//     std.debug.print("\n✓ All examples completed successfully!\n", .{});
// }
