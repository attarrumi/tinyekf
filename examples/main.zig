const std = @import("std");
const tinyekf = @import("tinyekf");
const example2DTracking = @import("2d.zig").example2DTracking;
const exampleCircularTracking = @import("nonlinear.zig").exampleCircularTracking;
pub fn main() !void {
    // try example2DTracking();
    std.debug.print("\n---\n\n", .{});
    try exampleCircularTracking();
}
