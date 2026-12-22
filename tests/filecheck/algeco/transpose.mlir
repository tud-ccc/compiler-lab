// RUN: algeco %s --split-input-file -p canonicalize | filecheck %s

// Two transposes in a row become one: (1, 2, 0), then (1, 2, 0) again.
// CHECK-LABEL: func.func @compose
// CHECK-SAME:    (%[[X:.*]]: tensor<2x3x4xf32>)
// CHECK-NEXT:    %[[T:.*]] = algeco.transpose %[[X]] {permutation = array<i64: 2, 0, 1>} : tensor<2x3x4xf32> -> tensor<4x2x3xf32>
// CHECK-NEXT:    func.return %[[T]]
func.func @compose(%x: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
  %a = algeco.transpose %x {permutation = array<i64: 1, 2, 0>} : tensor<2x3x4xf32> -> tensor<3x4x2xf32>
  %b = algeco.transpose %a {permutation = array<i64: 1, 2, 0>} : tensor<3x4x2xf32> -> tensor<4x2x3xf32>
  func.return %b : tensor<4x2x3xf32>
}

// -----

// A transpose and its inverse: nothing is left.
// CHECK-LABEL: func.func @inverse
// CHECK-SAME:    (%[[X:.*]]: tensor<2x3xf32>)
// CHECK-NOT:     algeco.transpose
// CHECK:         func.return %[[X]]
func.func @inverse(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %a = algeco.transpose %x {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  %b = algeco.transpose %a {permutation = array<i64: 1, 0>} : tensor<3x2xf32> -> tensor<2x3xf32>
  func.return %b : tensor<2x3xf32>
}

// -----

// The inner transpose stays for its other use.
// CHECK-LABEL: func.func @inner_has_another_use
// CHECK-SAME:    (%[[X:.*]]: tensor<2x3xf32>)
// CHECK:         %[[A:.*]] = algeco.transpose %[[X]] {permutation = array<i64: 1, 0>}
// CHECK:         algeco.add %[[A]], %[[A]]
func.func @inner_has_another_use(%x: tensor<2x3xf32>) -> (tensor<3x2xf32>, tensor<2x3xf32>) {
  %a = algeco.transpose %x {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  %b = algeco.transpose %a {permutation = array<i64: 1, 0>} : tensor<3x2xf32> -> tensor<2x3xf32>
  %c = algeco.add %a, %a : tensor<3x2xf32>
  func.return %c, %b : tensor<3x2xf32>, tensor<2x3xf32>
}

// -----

// Canonicalization does not fold the transpose of a constant: that decides
// the constant's layout (algeco-fold-constants does it, after algeco-layout).
// CHECK-LABEL: func.func @constant
// CHECK:         %[[W:.*]] = arith.constant {{.*}} : tensor<2x3xf32>
// CHECK-NEXT:    algeco.transpose %[[W]]
func.func @constant() -> tensor<3x2xf32> {
  %w = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  func.return %t : tensor<3x2xf32>
}
