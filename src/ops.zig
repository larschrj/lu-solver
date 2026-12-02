const std = @import("std");
const matrix = @import("matrix.zig");
const DenseMatrix = matrix.DenseMatrix;
const SymmetricMatrix = matrix.SymmetricMatrix;
const LowerTriangularMatrix = matrix.LowerTriangularMatrix;
const MatrixKind = matrix.MatrixKind;

/// Multiplies the matrices `lhs` and `rhs` and stores the result in `out`.
///
/// Requirements:
/// - `lhs` and `rhs` must be pointers to a `DenseMatrix` or `SymmetricMatrix`.
/// - `out` must be a mutable pointer to a `DenseMatrix`.
/// - Dimensions must match: `lhs.columns == rhs.rows`, `out.rows == lhs.rows`,
///   and `out.columns == rhs.columns`.
/// - `out` must not alias `lhs` or `rhs`.
pub fn multiplyMatrixMatrix(lhs: anytype, rhs: anytype, out: anytype) void {
    const LhsType = @TypeOf(lhs);
    const RhsType = @TypeOf(rhs);
    const OutType = @TypeOf(out);

    // Validate `lhs` type.
    if (@typeInfo(LhsType) != .pointer) {
        @compileError("Expected 'lhs' to be a pointer to matrix, but received a value of type'" ++ @typeName(LhsType) ++ "'. Did you forget to pass it by reference using '&'?");
    }
    const LhsChildType = @typeInfo(LhsType).pointer.child;
    const lhs_is_dense_or_sym = switch (LhsChildType.kind) {
        .dense => true,
        .symmetric => true,
        else => false,
    };
    if (!lhs_is_dense_or_sym) {
        @compileError("Expected 'lhs' to be a pointer to DenseMatrix or SymmetricMatrix, but received a pointer to type'" ++ @typeName(LhsType) ++ "'.");
    }

    // Validate `rhs` type.
    if (@typeInfo(RhsType) != .pointer) {
        @compileError("Expected 'rhs' to be a pointer to matrix, but received a value of type'" ++ @typeName(RhsType) ++ "'. Did you forget to pass it by reference using '&'?");
    }
    const RhsChildType = @typeInfo(RhsType).pointer.child;
    const rhs_is_dense_or_sym = switch (RhsChildType.kind) {
        .dense => true,
        .symmetric => true,
        else => false,
    };
    if (!rhs_is_dense_or_sym) {
        @compileError("Expected 'rhs' to be a pointer to DenseMatrix or SymmetricMatrix, but received a pointer to type'" ++ @typeName(RhsType) ++ "'.");
    }

    // Validate `out` type and check for aliasing.
    if (@typeInfo(OutType) != .pointer) {
        @compileError("Expected 'out' to be a pointer to DenseMatrix, but received a value of type'" ++ @typeName(OutType) ++ "'. Did you forget to pass it by reference using '&'?");
    }
    const OutChildType = @typeInfo(OutType).pointer.child;
    if (OutChildType == LhsChildType) std.debug.assert(out != lhs);
    if (OutChildType == RhsChildType) std.debug.assert(out != rhs);

    const out_is_dense = switch (OutChildType.kind) {
        .dense => true,
        else => false,
    };
    if (!out_is_dense) {
        @compileError("Expected 'out' to be a pointer to DenseMatrix, but received a pointer to type'" ++ @typeName(OutChildType) ++ "'.");
    }

    // Validate matrix dimensions: (ln x lm) * (rn x rm) -> (on x om).
    const ln = @TypeOf(lhs.*).rows;
    const lm = @TypeOf(lhs.*).columns;
    const rn = @TypeOf(rhs.*).rows;
    const rm = @TypeOf(rhs.*).columns;
    const on = @TypeOf(out.*).rows;
    const om = @TypeOf(out.*).columns;
    if (lm != rn) {
        @compileError("lhs column dimension not equal to rhs row dimension");
    }
    if (on != ln) {
        @compileError("out row dimension not equal to lhs row dimension");
    }
    if (om != rm) {
        @compileError("out column dimension not equal to rhs column dimension");
    }

    // Compute `out` row by row by scaling and accumulating rows of `rhs`.
    for (0..ln) |i| {
        // Initialize row `i` with the `k = 0` term.
        const a_i0 = lhs.get(i, 0);
        for (0..rm) |j| {
            out.set(i, j, a_i0 * rhs.get(0, j));
        }

        // Accumulate remaining `k = 1..lm` terms into row `i`.
        for (1..lm) |k| {
            const a_ik = lhs.get(i, k);
            for (0..rm) |j| {
                const current = out.*.get(i, j);
                out.set(i, j, current + a_ik * rhs.get(k, j));
            }
        }
    }
}

test "Multiply square DenseMatrix" {
    const d3x3f32 = DenseMatrix(3, 3, f32);

    // Multiply 3x3 with 3x3
    const mat_a: d3x3f32 = .{ .data = .{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
        .{ 7.0, 8.0, 9.0 },
    } };
    const mat_b: d3x3f32 = .{ .data = .{
        .{ 2.0, 3.0, 4.0 },
        .{ 5.0, 6.0, 7.0 },
        .{ 8.0, 9.0, 10.0 },
    } };
    var mat_c = d3x3f32.initZeros();
    var mat_c_expected: d3x3f32 = .{ .data = .{
        .{ 36.0, 42.0, 48.0 },
        .{ 81.0, 96.0, 111.0 },
        .{ 126.0, 150.0, 174.0 },
    } };
    multiplyMatrixMatrix(&mat_a, &mat_b, &mat_c);

    for (0..d3x3f32.rows) |i| {
        for (0..d3x3f32.columns) |j| {
            try std.testing.expectApproxEqRel(mat_c_expected.get(i, j), mat_c.get(i, j), std.math.floatEps(f32));
        }
    }
}

test "Mutiply non-square DenseMatrix" {
    const d4x3f32 = DenseMatrix(4, 3, f32);
    const d3x2f32 = DenseMatrix(3, 2, f32);
    const d4x2f32 = DenseMatrix(4, 2, f32);

    const mat_a: d4x3f32 = .{
        .data = .{
            .{ 1.0, 2.0, 3.0 },
            .{ 4.0, 5.0, 6.0 },
            .{ 7.0, 8.0, 9.0 },
            .{ 10.0, 11.0, 13.0 },
        },
    };
    const mat_b: d3x2f32 = .{
        .data = .{
            .{ 1.0, 2.0 },
            .{ 3.0, 4.0 },
            .{ 5.0, 7.0 },
        },
    };
    var mat_c = d4x2f32.initZeros();
    const mat_c_expected: d4x2f32 = .{
        .data = .{
            .{ 22.0, 31.0 },
            .{ 49.0, 70.0 },
            .{ 76.0, 109.0 },
            .{ 108.0, 155.0 },
        },
    };
    multiplyMatrixMatrix(&mat_a, &mat_b, &mat_c);

    for (0..d4x2f32.rows) |i| {
        for (0..d4x2f32.columns) |j| {
            try std.testing.expectApproxEqRel(mat_c_expected.get(i, j), mat_c.get(i, j), std.math.floatEps(f32));
        }
    }
}
