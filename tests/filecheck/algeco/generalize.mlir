// RUN: algeco %s --split-input-file -p algeco-generalize | filecheck %s

// CHECK-LABEL: func.func @matmul_starts_from_a_zero_fill
// CHECK:         %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK:         %[[FILL:.*]] = algeco.generic outs(%[[E]] : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-NEXT:    ^{{.*}}(%{{.*}}: f32):
// CHECK-NEXT:      %[[Z:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:      algeco.yield %[[Z]]
// CHECK:         algeco.generic {{.*}} outs(%[[FILL]] : tensor<4x8xf32>)
func.func @matmul_starts_from_a_zero_fill(%x: tensor<4x16xf32>, %w: tensor<16x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.matmul %x, %w : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_accumulates_over_k
// CHECK-SAME:    (%[[X:.*]]: tensor<4x16xf32>, %[[W:.*]]: tensor<16x8xf32>)
// CHECK:         %[[R:.*]] = algeco.generic ins(%[[X]], %[[W]] : {{.*}}) outs(%{{.*}} : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %[[B:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK-NEXT:      %[[P:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[ACC]], %[[P]]
// CHECK-NEXT:      algeco.yield %[[S]]
// CHECK:         func.return %[[R]]
func.func @matmul_accumulates_over_k(%x: tensor<4x16xf32>, %w: tensor<16x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.matmul %x, %w : (tensor<4x16xf32>, tensor<16x8xf32>) -> tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @broadcast_of_a_row
// CHECK-SAME:    (%[[B:.*]]: tensor<8xf32>)
// CHECK:         %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK:         %[[R:.*]] = algeco.generic ins(%[[B]] : tensor<8xf32>) outs(%[[E]] : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-NEXT:    ^{{.*}}(%[[V:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      algeco.yield %[[V]]
// CHECK:         func.return %[[R]]
func.func @broadcast_of_a_row(%b: tensor<8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.broadcast %b : tensor<8xf32> -> tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @broadcast_of_a_column
// CHECK-SAME:    (%[[C:.*]]: tensor<4x1xf32>)
// CHECK:         algeco.generic ins(%[[C]] : tensor<4x1xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d0, 0)>, affine_map<(d0, d1) -> (d0, d1)>]
func.func @broadcast_of_a_column(%c: tensor<4x1xf32>) -> tensor<4x8xf32> {
  %0 = algeco.broadcast %c : tensor<4x1xf32> -> tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @broadcast_of_a_scalar
// CHECK-SAME:    (%[[Z:.*]]: tensor<f32>)
// CHECK:         algeco.generic ins(%[[Z]] : tensor<f32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>]
func.func @broadcast_of_a_scalar(%z: tensor<f32>) -> tensor<4x8xf32> {
  %0 = algeco.broadcast %z : tensor<f32> -> tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @add_is_elementwise
// CHECK-SAME:    (%[[A:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<4x8xf32>)
// CHECK:         %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK:         %[[R:.*]] = algeco.generic ins(%[[A]], %[[B]] : {{.*}}) outs(%[[E]] : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-NEXT:    ^{{.*}}(%[[X:.*]]: f32, %[[Y:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[X]], %[[Y]]
// CHECK-NEXT:      algeco.yield %[[S]]
// CHECK:         func.return %[[R]]
func.func @add_is_elementwise(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.add %a, %b : tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @max_is_elementwise
// CHECK-SAME:    (%[[A:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<4x8xf32>)
// CHECK:         %[[R:.*]] = algeco.generic ins(%[[A]], %[[B]] : {{.*}})
// CHECK-NEXT:    ^{{.*}}(%[[X:.*]]: f32, %[[Y:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      %[[M:.*]] = arith.maximumf %[[X]], %[[Y]]
// CHECK-NEXT:      algeco.yield %[[M]]
// CHECK:         func.return %[[R]]
func.func @max_is_elementwise(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.max %a, %b : tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}
