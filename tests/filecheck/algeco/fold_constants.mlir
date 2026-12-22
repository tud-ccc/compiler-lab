// RUN: algeco %s --split-input-file -p algeco-fold-constants,dce | filecheck %s

// The transposed values, as a new constant named after the old one.
// CHECK-LABEL: func.func @constant
// CHECK-NEXT:    %[[W:.*]] = arith.constant dense<{{\[}}[1.000000e+00, 4.000000e+00], [2.000000e+00, 5.000000e+00], [3.000000e+00, 6.000000e+00]]> : tensor<3x2xf32>
// CHECK-NEXT:    func.return %[[W]]
func.func @constant() -> tensor<3x2xf32> {
  %w = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %t = algeco.transpose %w {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  func.return %t : tensor<3x2xf32>
}

// -----

// Not a constant: nothing to fold.
// CHECK-LABEL: func.func @argument
// CHECK:         algeco.transpose
func.func @argument(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %t = algeco.transpose %x {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  func.return %t : tensor<3x2xf32>
}
