const std = @import("std");

pub const MatrixKind = enum {
    dense,
    symmetric,
    lowerTriangular,
};

pub fn DenseMatrix(comptime N: usize, comptime M: usize, comptime T: type) type {
    validateMatrixParams(N, M, T);

    return struct {
        data: [N][M]T,

        pub const kind: MatrixKind = .dense;
        pub const rows = N;
        pub const columns = M;
        pub const Scalar = T;

        const Self = @This();

        pub fn init(data: [N][M]T) Self {
            return .{ .data = data };
        }

        pub fn initZeros() Self {
            return .{ .data = @splat(@splat(0)) };
        }

        pub fn get(self: *const Self, row_index: usize, column_index: usize) T {
            return self.data[row_index][column_index];
        }

        pub fn set(self: *Self, row_index: usize, column_index: usize, value: T) void {
            self.data[row_index][column_index] = value;
        }
    };
}

pub fn SymmetricMatrix(comptime N: usize, comptime T: type) type {
    validateMatrixParams(N, N, T);

    return struct {
        data: [packed_length]T,

        pub const kind: MatrixKind = .symmetric;
        pub const rows = N;
        pub const columns = N;
        pub const Scalar = T;
        pub const packed_length = packedLength(N);

        const Self = @This();

        pub fn init(data: [packed_length]T) Self {
            return .{ .data = data };
        }

        pub fn initZeros() Self {
            return .{ .data = @splat(0) };
        }

        pub fn indexOf(row_index: usize, column_index: usize) usize {
            // Check bounds
            std.debug.assert(row_index < N);
            std.debug.assert(column_index < N);

            // Upper half of matrix is the same as lower half with indices swapped
            const row = @max(row_index, column_index);
            const col = @min(row_index, column_index);

            // Index of first element in row with column offset
            return packedLength(row) + col;
        }

        pub fn get(self: *const Self, row_index: usize, column_index: usize) T {
            return self.data[indexOf(row_index, column_index)];
        }

        pub fn set(self: *Self, row_index: usize, column_index: usize, value: T) void {
            self.data[indexOf(row_index, column_index)] = value;
        }
    };
}

pub fn LowerTriangularMatrix(comptime N: usize, comptime T: type) type {
    validateMatrixParams(N, N, T);

    return struct {
        data: [packed_length]T,

        pub const kind: MatrixKind = .lowerTriangular;
        pub const rows = N;
        pub const columns = N;
        pub const Scalar = T;
        pub const packed_length = packedLength(N);

        const Self = @This();

        pub fn init(data: [packed_length]T) Self {
            return .{ .data = data };
        }

        pub fn initZeros() Self {
            return .{ .data = @splat(0) };
        }

        pub fn indexOf(row_index: usize, column_index: usize) usize {
            std.debug.assert(row_index >= column_index);
            std.debug.assert(row_index < N);
            return packedLength(row_index) + column_index;
        }

        pub fn get(self: *const Self, row_index: usize, column_index: usize) T {
            std.debug.assert(row_index < N);
            std.debug.assert(column_index < N);
            if (column_index > row_index) {
                return 0;
            } else {
                return self.data[indexOf(row_index, column_index)];
            }
        }

        pub fn set(self: *Self, row_index: usize, column_index: usize, value: T) void {
            self.data[indexOf(row_index, column_index)] = value;
        }
    };
}

/// Validate matrix elements are float and dimensions are non-zero
fn validateMatrixParams(comptime rows: usize, comptime columns: usize, comptime T: type) void {
    if (@typeInfo(T) != .float) {
        @compileError("Matrix element type must be a float.");
    }
    if (rows == 0 or columns == 0) {
        @compileError("Matrix dimensions must be greater than 0.");
    }
}

/// Symmetric and triangular matrix packed length
fn packedLength(rows: usize) usize {
    return (rows * (rows + 1)) / 2;
}

test "Construct SymmetricMatrix" {
    const S3f32 = SymmetricMatrix(3, f32);
    var s0 = S3f32.init(.{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 });
    const expected_s0 = [3][3]f32{
        .{ 0.0, 1.0, 3.0 },
        .{ 1.0, 2.0, 4.0 },
        .{ 3.0, 4.0, 5.0 },
    };

    // Get diagonal
    try expectApproxEqualMatrix(S3f32, expected_s0, &s0);
    try std.testing.expectApproxEqAbs(5.0, s0.get(2, 2), std.math.floatEps(f32));

    // Set diagonal
    s0.set(2, 2, 6.0);
    try std.testing.expectApproxEqAbs(6.0, s0.get(2, 2), std.math.floatEps(f32));

    // Symmetric set
    s0.set(0, 2, 7.0);
    try std.testing.expectApproxEqAbs(7.0, s0.get(0, 2), std.math.floatEps(f32));
    try std.testing.expectApproxEqAbs(7.0, s0.get(2, 0), std.math.floatEps(f32));
}

test "SymmetricMatrix symmetry after write on above diagonal" {
    const S3f32 = SymmetricMatrix(3, f32);
    var s0 = S3f32.init(.{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 });

    // Setting and getting across the diagonal
    s0.set(0, 1, 99.0);
    try std.testing.expectApproxEqAbs(s0.get(1, 0), 99.0, std.math.floatEps(f32));
}

test "LowerTriangularMatrix" {
    const L3f32 = LowerTriangularMatrix(3, f32);

    // Initialize with zeros
    const l0 = L3f32.initZeros();
    const l0_expected = [3][3]f32{
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
    };
    try expectApproxEqualMatrix(L3f32, l0_expected, &l0);

    // Get
    var l1 = L3f32.init(.{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 });
    var l1_expected = [3][3]f32{
        .{ 1.0, 0.0, 0.0 },
        .{ 2.0, 3.0, 0.0 },
        .{ 4.0, 5.0, 6.0 },
    };
    try expectApproxEqualMatrix(L3f32, l1_expected, &l1);

    // Set diagonal
    l1_expected[0][0] = 7.0;
    l1.set(0, 0, 7.0);
    try expectApproxEqualMatrix(L3f32, l1_expected, &l1);

    // Set below diagonal
    l1_expected[2][0] = 8.0;
    l1.set(2, 0, 8.0);
    try expectApproxEqualMatrix(L3f32, l1_expected, &l1);
}

fn expectApproxEqualMatrix(
    comptime MatrixType: type,
    expected: [MatrixType.rows][MatrixType.columns]MatrixType.Scalar,
    actual: *const MatrixType,
) !void {
    for (0..MatrixType.rows) |row| {
        for (0..MatrixType.columns) |column| {
            errdefer std.debug.print("Mismatch at ({d}, {d})\n", .{ row, column });
            try std.testing.expectApproxEqAbs(expected[row][column], actual.get(row, column), std.math.floatEps(MatrixType.Scalar));
        }
    }
}
