// RUN: algeco %s --split-input-file -p algeco-generalize | filecheck %s

// A copy over the result's dimensions; the input map is the inverse permutation.
// CHECK-LABEL: func.func @matrix
// CHECK-SAME:    (%[[X:.*]]: tensor<2x3xf32>)
// CHECK-NEXT:    %[[E:.*]] = tensor.empty() : tensor<3x2xf32>
// CHECK-NEXT:    %[[R:.*]] = algeco.generic ins(%[[X]] : tensor<2x3xf32>) outs(%[[E]] : tensor<3x2xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      algeco.yield %[[A]] : f32
// CHECK:         func.return %[[R]]
func.func @matrix(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %t = algeco.transpose %x {permutation = array<i64: 1, 0>} : tensor<2x3xf32> -> tensor<3x2xf32>
  func.return %t : tensor<3x2xf32>
}

// -----

// result[d0, d1, d2] = x[d2, d0, d1]: dimension 1 of x is d0, and so on.
// CHECK-LABEL: func.func @three_dimensions
// CHECK:         algeco.generic
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>]
func.func @three_dimensions(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  %t = algeco.transpose %x {permutation = array<i64: 1, 2, 0>} : tensor<2x3x4xf32> -> tensor<3x4x2xf32>
  func.return %t : tensor<3x4x2xf32>
}
