// tinyekf.zig
const std = @import("std");
const math = std.math;

/// Generic EKF implementation with compile-time state and measurement dimensions
pub fn TinyEKF(comptime n_states: usize, comptime n_measurements: usize, comptime FloatType: type) type {
    return struct {
        const Self = @This();

        pub const N = n_states;
        pub const M = n_measurements;
        pub const Float = FloatType;

        /// State vector
        x: [N]Float,

        /// Prediction error covariance matrix (N x N)
        P: [N * N]Float,

        /// Initialize EKF with diagonal covariance values
        pub fn init(p_diag: [N]Float) Self {
            var ekf = Self{
                .x = [_]Float{0} ** N,
                .P = [_]Float{0} ** (N * N),
            };

            for (0..N) |i| {
                ekf.P[i * N + i] = p_diag[i];
                ekf.x[i] = 0;
            }

            return ekf;
        }

        /// Initialize with custom state and covariance
        pub fn initWithState(x: [N]Float, p_diag: [N]Float) Self {
            var ekf = init(p_diag);
            ekf.x = x;
            return ekf;
        }

        /// EKF Prediction Step
        /// fx: predicted state values
        /// F: Jacobian of state-transition function (N x N)
        /// Q: process noise matrix (N x N)
        pub fn predict(
            self: *Self,
            fx: [N]Float,
            F: [N * N]Float,
            Q: [N * N]Float,
        ) void {
            // x_k = f(x_{k-1}, u_k)
            self.x = fx;

            // P_k = F_{k-1} P_{k-1} F^T_{k-1} + Q_{k-1}
            var FP: [N * N]Float = undefined;
            LinearAlgebra.mulmat(Float, &F, &self.P, &FP, N, N, N);

            var Ft: [N * N]Float = undefined;
            LinearAlgebra.transpose(Float, &F, &Ft, N, N);

            var FPFt: [N * N]Float = undefined;
            LinearAlgebra.mulmat(Float, &FP, &Ft, &FPFt, N, N, N);

            LinearAlgebra.addmat(Float, &FPFt, &Q, &self.P, N, N);
        }

        /// EKF Update Step
        /// z: observations
        /// hx: predicted measurement values
        /// H: sensor-function Jacobian matrix (M x N)
        /// R: measurement-noise matrix (M x M)
        /// Returns: true on success, false if matrix inversion fails
        pub fn update(
            self: *Self,
            z: [M]Float,
            hx: [M]Float,
            H: [M * N]Float,
            R: [M * M]Float,
        ) bool {
            // Calculate Kalman Gain: G_k = P_k H^T_k (H_k P_k H^T_k + R)^{-1}
            var Ht: [N * M]Float = undefined;
            LinearAlgebra.transpose(Float, &H, &Ht, M, N);

            var PHt: [N * M]Float = undefined;
            LinearAlgebra.mulmat(Float, &self.P, &Ht, &PHt, N, N, M);

            var HP: [M * N]Float = undefined;
            LinearAlgebra.mulmat(Float, &H, &self.P, &HP, M, N, N);

            var HPHt: [M * M]Float = undefined;
            LinearAlgebra.mulmat(Float, &HP, &Ht, &HPHt, M, N, M);

            var HPHtR: [M * M]Float = undefined;
            LinearAlgebra.addmat(Float, &HPHt, &R, &HPHtR, M, M);

            var HPHtRinv: [M * M]Float = undefined;
            if (!MatrixInversion.invertComptime(Float, &HPHtR, &HPHtRinv, M)) {
                return false;
            }

            var G: [N * M]Float = undefined;
            LinearAlgebra.mulmat(Float, &PHt, &HPHtRinv, &G, N, M, M);

            // Update state: x_k = x_k + G_k(z_k - h(x_k))
            var z_hx: [M]Float = undefined;
            LinearAlgebra.subvec(Float, &z, &hx, &z_hx, M);

            var Gz_hx: [N]Float = undefined;
            LinearAlgebra.mulvec(Float, &G, &z_hx, &Gz_hx, N, M);

            LinearAlgebra.addvec(Float, &self.x, &Gz_hx, &self.x, N);

            // Update covariance: P_k = (I - G_k H_k) P_k
            var GH: [N * N]Float = undefined;
            LinearAlgebra.mulmat(Float, &G, &H, &GH, N, M, N);

            updateCovariance(self, &GH);

            return true;
        }

        /// Update covariance matrix helper
        fn updateCovariance(self: *Self, GH: *[N * N]Float) void {
            LinearAlgebra.negate(Float, GH, N, N);
            LinearAlgebra.addeye(Float, GH, N);

            var GHP: [N * N]Float = undefined;
            LinearAlgebra.mulmat(Float, GH, &self.P, &GHP, N, N, N);

            self.P = GHP;
        }
    };
}

/// Linear Algebra Operations Module
pub const LinearAlgebra = struct {
    /// Matrix multiplication: C = A * B
    /// A: (arows x acols), B: (acols x bcols), C: (arows x bcols)
    // pub fn mulmat(
    //     comptime T: type,
    //     a: []const T,
    //     b: []const T,
    //     c: []T,
    //     arows: usize,
    //     acols: usize,
    //     bcols: usize,
    // ) void {
    //     for (0..arows) |i| {
    //         for (0..bcols) |j| {
    //             c[i * bcols + j] = 0;
    //             for (0..acols) |k| {
    //                 c[i * bcols + j] += a[i * acols + k] * b[k * bcols + j];
    //             }
    //         }
    //     }
    // }
    pub fn mulmat(
        comptime T: type,
        a: []const T,
        b: []const T,
        c: []T,
        arows: usize,
        acols: usize,
        bcols: usize,
    ) void {
        // Hanya optimasi untuk tipe floating point
        if (T != f32 and T != f64) {
            // Fallback ke implementasi dasar untuk tipe lain
            for (0..arows) |i| {
                for (0..bcols) |j| {
                    c[i * bcols + j] = 0;
                    for (0..acols) |k| {
                        c[i * bcols + j] += a[i * acols + k] * b[k * bcols + j];
                    }
                }
            }
            return;
        }

        const allocator = std.heap.page_allocator;

        // Transpose matriks B
        var BT = allocator.alloc(T, acols * bcols) catch unreachable;
        defer allocator.free(BT);

        for (0..acols) |i| {
            for (0..bcols) |j| {
                BT[j * acols + i] = b[i * bcols + j];
            }
        }

        // Inisialisasi C dengan nol
        @memset(c, 0);

        const simd_width = if (T == f32) 8 else 4;
        const remainder = acols % simd_width;

        // Perkalian matriks dengan SIMD
        for (0..arows) |i| {
            for (0..bcols) |j| {
                var sum: T = 0;

                // Bagian SIMD
                var k: usize = 0;
                while (k < acols - remainder) : (k += simd_width) {
                    const a_vec = @as(@Vector(simd_width, T), a[i * acols + k ..][0..simd_width].*);
                    const b_vec = @as(@Vector(simd_width, T), BT[j * acols + k ..][0..simd_width].*);
                    sum += @reduce(.Add, a_vec * b_vec);
                }

                // Sisa elemen yang tidak bisa diproses SIMD
                while (k < acols) : (k += 1) {
                    sum += a[i * acols + k] * BT[j * acols + k];
                }

                c[i * bcols + j] = sum;
            }
        }
    }
    /// Matrix-vector multiplication: y = A * x
    pub fn mulvec(
        comptime T: type,
        a: []const T,
        x: []const T,
        y: []T,
        m: usize,
        n: usize,
    ) void {
        for (0..m) |i| {
            y[i] = 0;
            for (0..n) |j| {
                y[i] += x[j] * a[i * n + j];
            }
        }
    }

    /// Matrix transpose: At = A^T
    pub fn transpose(
        comptime T: type,
        a: []const T,
        at: []T,
        m: usize,
        n: usize,
    ) void {
        for (0..m) |i| {
            for (0..n) |j| {
                at[j * m + i] = a[i * n + j];
            }
        }
    }

    /// Matrix addition: C = A + B
    pub fn addmat(
        comptime T: type,
        a: []const T,
        b: []const T,
        c: []T,
        m: usize,
        n: usize,
    ) void {
        for (0..m) |i| {
            for (0..n) |j| {
                c[i * n + j] = a[i * n + j] + b[i * n + j];
            }
        }
    }

    /// Negate matrix: A = -A
    pub fn negate(comptime T: type, a: []T, m: usize, n: usize) void {
        for (0..m) |i| {
            for (0..n) |j| {
                a[i * n + j] = -a[i * n + j];
            }
        }
    }

    /// Add identity matrix: A = A + I
    pub fn addeye(comptime T: type, a: []T, n: usize) void {
        for (0..n) |i| {
            a[i * n + i] += 1;
        }
    }

    /// Vector addition: c = a + b
    pub fn addvec(comptime T: type, a: []const T, b: []const T, c: []T, n: usize) void {
        for (0..n) |j| {
            c[j] = a[j] + b[j];
        }
    }

    /// Vector subtraction: c = a - b
    pub fn subvec(comptime T: type, a: []const T, b: []const T, c: []T, n: usize) void {
        for (0..n) |j| {
            c[j] = a[j] - b[j];
        }
    }

    /// Dot product: result = x · y
    pub fn dot(comptime T: type, x: []const T, y: []const T, n: usize) T {
        var d: T = 0;
        for (0..n) |k| {
            d += x[k] * y[k];
        }
        return d;
    }

    /// Outer product: A = x ⊗ y
    pub fn outer(comptime T: type, x: []const T, y: []const T, a: []T, n: usize) void {
        for (0..n) |i| {
            for (0..n) |j| {
                a[i * n + j] = x[i] * y[j];
            }
        }
    }
};

/// Matrix Inversion using Cholesky Decomposition
pub const MatrixInversion = struct {
    /// Cholesky decomposition step 1
    fn choldc1(comptime T: type, a: []T, p: []T, n: usize) bool {
        for (0..n) |i| {
            for (i..n) |j| {
                var sum = a[i * n + j];

                if (i > 0) {
                    var k: usize = i - 1;
                    while (true) {
                        sum -= a[i * n + k] * a[j * n + k];
                        if (k == 0) break;
                        k -= 1;
                    }
                }

                if (i == j) {
                    if (sum <= 0) {
                        return false; // error
                    }
                    p[i] = @sqrt(sum);
                } else {
                    a[j * n + i] = sum / p[i];
                }
            }
        }
        return true;
    }

    /// Cholesky decomposition with copy
    fn choldcsl(comptime T: type, A: []const T, a: []T, p: []T, n: usize) bool {
        // Copy A to a
        @memcpy(a[0..(n * n)], A[0..(n * n)]);

        if (!choldc1(T, a, p, n)) {
            return false;
        }

        for (0..n) |i| {
            a[i * n + i] = 1 / p[i];
            for (i + 1..n) |j| {
                var sum: T = 0;
                for (i..j) |k| {
                    sum -= a[j * n + k] * a[k * n + i];
                }
                a[j * n + i] = sum / p[j];
            }
        }

        return true;
    }

    /// Matrix inversion using Cholesky decomposition - comptime version
    /// Allocates buffers at compile time based on matrix size
    pub fn invertComptime(comptime T: type, A: []const T, ainv: []T, comptime n: usize) bool {
        var tmp_a: [n * n]T = undefined;
        var tmp_p: [n]T = undefined;

        const a = &tmp_a;
        const p = &tmp_p;

        if (!choldcsl(T, A, a, p, n)) {
            return false;
        }

        // Zero upper triangle
        for (0..n) |i| {
            for (i + 1..n) |j| {
                a[i * n + j] = 0.0;
            }
        }

        // Compute inverse
        for (0..n) |i| {
            a[i * n + i] *= a[i * n + i];
            for (i + 1..n) |k| {
                a[i * n + i] += a[k * n + i] * a[k * n + i];
            }
            for (i + 1..n) |j| {
                for (j..n) |k| {
                    a[i * n + j] += a[k * n + i] * a[k * n + j];
                }
            }
        }

        // Copy to symmetric
        for (0..n) |i| {
            for (0..i) |j| {
                a[i * n + j] = a[j * n + i];
            }
        }

        @memcpy(ainv[0..(n * n)], a[0..(n * n)]);
        return true;
    }

    /// Matrix inversion using Cholesky decomposition - runtime version
    /// For cases where size is not known at compile time
    /// Maximum supported size: 64x64
    pub fn invert(comptime T: type, A: []const T, ainv: []T, n: usize) bool {
        if (n > 64) {
            return false; // Size too large
        }

        var tmp_a: [64 * 64]T = undefined;
        var tmp_p: [64]T = undefined;

        const a = tmp_a[0..(n * n)];
        const p = tmp_p[0..n];

        if (!choldcsl(T, A, a, p, n)) {
            return false;
        }

        // Zero upper triangle
        for (0..n) |i| {
            for (i + 1..n) |j| {
                a[i * n + j] = 0.0;
            }
        }

        // Compute inverse
        for (0..n) |i| {
            a[i * n + i] *= a[i * n + i];
            for (i + 1..n) |k| {
                a[i * n + i] += a[k * n + i] * a[k * n + i];
            }
            for (i + 1..n) |j| {
                for (j..n) |k| {
                    a[i * n + j] += a[k * n + i] * a[k * n + j];
                }
            }
        }

        // Copy to symmetric
        for (0..n) |i| {
            for (0..i) |j| {
                a[i * n + j] = a[j * n + i];
            }
        }

        @memcpy(ainv[0..(n * n)], a);
        return true;
    }
};

/// Custom EKF Extensions
pub fn CustomEKF(comptime n_states: usize, comptime n_measurements: usize, comptime FloatType: type) type {
    const BaseEKF = TinyEKF(n_states, n_measurements, FloatType);

    return struct {
        const Self = @This();
        const N = n_states;
        const M = n_measurements;
        const Float = FloatType;

        ekf: BaseEKF,

        pub fn init(p_diag: [N]Float) Self {
            return .{ .ekf = BaseEKF.init(p_diag) };
        }

        pub fn initWithState(x: [N]Float, p_diag: [N]Float) Self {
            var filter = Self.init(p_diag);
            filter.ekf.x = x;
            return filter;
        }

        /// Scalar update - more efficient for single measurements
        pub fn scalarUpdate(
            self: *Self,
            z: Float,
            hx: Float,
            h: [N]Float,
            r: Float,
        ) void {
            // G_k = P_k H^T_k (H_k P_k H^T_k + R)^{-1}
            var ph: [N]Float = undefined;
            LinearAlgebra.mulvec(Float, &self.ekf.P, &h, &ph, N, N);

            const hphtr_inv = 1.0 / (r + LinearAlgebra.dot(Float, &h, &ph, N));

            var g: [N]Float = undefined;
            for (0..N) |i| {
                g[i] = ph[i] * hphtr_inv;
            }

            // Update state: x_k = x_k + G_k(z_k - h(x_k))
            const innovation = z - hx;
            for (0..N) |i| {
                self.ekf.x[i] += g[i] * innovation;
            }

            // Update covariance: P_k = (I - G_k H_k) P_k
            var GH: [N * N]Float = undefined;
            LinearAlgebra.outer(Float, &g, &h, &GH, N);
            self.ekf.updateCovariance(&GH);

            // Additional stabilization term
            for (0..N) |i| {
                for (i..N) |j| {
                    self.ekf.P[i * N + j] += r * g[i] * g[j];
                }
            }
        }

        /// Multiply covariance by transformation: P <- A P A^T
        pub fn multiplyCovarianceBy(self: *Self, A: [N * N]Float) void {
            var AP: [N * N]Float = undefined;
            LinearAlgebra.mulmat(Float, &A, &self.ekf.P, &AP, N, N, N);

            var At: [N * N]Float = undefined;
            LinearAlgebra.transpose(Float, &A, &At, N, N);

            LinearAlgebra.mulmat(Float, &AP, &At, &self.ekf.P, N, N, N);
        }

        /// Enforce symmetry and bound covariance values
        pub fn cleanupCovariance(self: *Self, min_val: Float, max_val: Float) void {
            for (0..N) |i| {
                for (i..N) |j| {
                    const pval = (self.ekf.P[i * N + j] + self.ekf.P[N * j + i]) / 2.0;

                    const bounded = if (pval > max_val)
                        max_val
                    else if (i == j and pval < min_val)
                        min_val
                    else
                        pval;

                    self.ekf.P[i * N + j] = bounded;
                    self.ekf.P[j * N + i] = bounded;
                }
            }
        }

        /// Get reference to underlying EKF
        pub fn base(self: *Self) *BaseEKF {
            return &self.ekf;
        }

        /// Get const reference to underlying EKF
        pub fn baseConst(self: *const Self) *const BaseEKF {
            return &self.ekf;
        }
    };
}

// Testing
test "EKF basic initialization" {
    const EKF = TinyEKF(4, 2, f32);
    const p_diag = [4]f32{ 1.0, 1.0, 10.0, 10.0 };
    const filter = EKF.init(p_diag);

    try std.testing.expectEqual(@as(f32, 0), filter.x[0]);
    try std.testing.expectEqual(@as(f32, 1.0), filter.P[0]);
}

test "Linear algebra operations" {
    const a = [_]f32{ 1, 2, 3, 4 };
    const b = [_]f32{ 5, 6, 7, 8 };
    var c: [4]f32 = undefined;

    LinearAlgebra.mulmat(f32, &a, &b, &c, 2, 2, 2);
    try std.testing.expectEqual(@as(f32, 19), c[0]);
    try std.testing.expectEqual(@as(f32, 22), c[1]);
}

test "Matrix inversion" {
    const A = [_]f32{
        4, 2,
        2, 3,
    };
    var Ainv: [4]f32 = undefined;

    const success = MatrixInversion.invertComptime(f32, &A, &Ainv, 2);
    try std.testing.expect(success);

    // Check if A * Ainv ≈ I
    var I: [4]f32 = undefined;
    LinearAlgebra.mulmat(f32, &A, &Ainv, &I, 2, 2, 2);

    const epsilon = 0.0001;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), I[0], epsilon);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), I[1], epsilon);
}
