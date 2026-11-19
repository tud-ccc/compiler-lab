// RUN: algeco %s --split-input-file -p algeco-fuse,dce | filecheck %s

// The add reads the row directly; the broadcast disappears.
// CHECK-LABEL: func.func @broadcast_into_add
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<8xf32>)
// CHECK:         %[[E:.*]] = tensor.empty() : tensor<4x8xf32>
// CHECK-NEXT:    %[[R:.*]] = algeco.generic ins(%[[X]], %[[B]] : tensor<4x8xf32>, tensor<8xf32>) outs(%[[E]] : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %[[V:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[A]], %[[V]]
// CHECK-NEXT:      algeco.yield %[[S]]
// CHECK:         func.return %[[R]]
func.func @broadcast_into_add(%x: tensor<4x8xf32>, %b: tensor<8xf32>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<4x8xf32>
  %bc = algeco.generic ins(%b : tensor<8xf32>) outs(%e0 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %r = algeco.generic ins(%x, %bc : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %c: f32, %o: f32):
    %s = arith.addf %a, %c : f32
    algeco.yield %s : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// The producer's body is inlined before the consumer's.
// CHECK-LABEL: func.func @add_into_max
// CHECK-SAME:    (%[[X:.*]]: tensor<4xf32>, %[[Y:.*]]: tensor<4xf32>, %[[Z:.*]]: tensor<4xf32>)
// CHECK:         algeco.generic ins(%[[X]], %[[Y]], %[[Z]] : {{.*}})
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %[[B:.*]]: f32, %[[C:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[A]], %[[B]]
// CHECK-NEXT:      %[[M:.*]] = arith.maximumf %[[S]], %[[C]]
// CHECK-NEXT:      algeco.yield %[[M]]
// CHECK-NOT:     algeco.generic
func.func @add_into_max(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4xf32>
  %s = algeco.generic ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%e0 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %t = arith.addf %a, %b : f32
    algeco.yield %t : f32
  } -> tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %r = algeco.generic ins(%s, %z : tensor<4xf32>, tensor<4xf32>) outs(%e1 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%a: f32, %c: f32, %o: f32):
    %m = arith.maximumf %a, %c : f32
    algeco.yield %m : f32
  } -> tensor<4xf32>
  func.return %r : tensor<4xf32>
}

// -----

// Two transposes compose to the identity.
// CHECK-LABEL: func.func @maps_are_composed
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>)
// CHECK:         algeco.generic ins(%[[X]] : tensor<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>]
// CHECK-NOT:     algeco.generic
func.func @maps_are_composed(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<8x4xf32>
  %t = algeco.generic ins(%x : tensor<4x8xf32>) outs(%e0 : tensor<8x4xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j, i)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  } -> tensor<8x4xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %r = algeco.generic ins(%t : tensor<8x4xf32>) outs(%e1 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (j, i)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    %n = arith.negf %v : f32
    algeco.yield %n : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @reduction_is_not_fused
// CHECK:         %[[T:.*]] = algeco.generic
// CHECK:         algeco.generic ins(%[[T]] : tensor<4xf32>)
func.func @reduction_is_not_fused(%x: tensor<4x8xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  %t = algeco.generic ins(%x : tensor<4x8xf32>) outs(%init : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i, k) -> (i, k)>, affine_map<(i, k) -> (i)>],
                  iterator_types = ["parallel", "reduction"]} {
  ^bb0(%v: f32, %acc: f32):
    %s = arith.addf %acc, %v : f32
    algeco.yield %s : f32
  } -> tensor<4xf32>
  %e = tensor.empty() : tensor<4xf32>
  %r = algeco.generic ins(%t : tensor<4xf32>) outs(%e : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%v: f32, %o: f32):
    %n = arith.negf %v : f32
    algeco.yield %n : f32
  } -> tensor<4xf32>
  func.return %r : tensor<4xf32>
}

// -----

// Bias folding: the sum starts from %y instead of zero.
// CHECK-LABEL: func.func @sum_starts_from_the_added_tensor
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>, %[[Y:.*]]: tensor<4xf32>)
// CHECK-NEXT:    %[[R:.*]] = algeco.generic ins(%[[X]] : tensor<4x8xf32>) outs(%[[Y]] : tensor<4xf32>)
// CHECK-SAME:      iterator_types = ["parallel", "reduction"]
// CHECK-NEXT:    ^{{.*}}(%[[V:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[ACC]], %[[V]]
// CHECK-NEXT:      algeco.yield %[[S]]
// CHECK-NEXT:    } -> tensor<4xf32>
// CHECK-NEXT:    func.return %[[R]]
func.func @sum_starts_from_the_added_tensor(%x: tensor<4x8xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4xf32>
  %fill = algeco.generic outs(%e0 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>], iterator_types = ["parallel"]} {
  ^bb0(%o: f32):
    %zero = arith.constant 0.0 : f32
    algeco.yield %zero : f32
  } -> tensor<4xf32>
  %t = algeco.generic ins(%x : tensor<4x8xf32>) outs(%fill : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i, k) -> (i, k)>, affine_map<(i, k) -> (i)>],
                  iterator_types = ["parallel", "reduction"]} {
  ^bb0(%v: f32, %acc: f32):
    %s = arith.addf %acc, %v : f32
    algeco.yield %s : f32
  } -> tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %r = algeco.generic ins(%t, %y : tensor<4xf32>, tensor<4xf32>) outs(%e1 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %u = arith.addf %a, %b : f32
    algeco.yield %u : f32
  } -> tensor<4xf32>
  func.return %r : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @maximum_is_not_folded
// CHECK:         %[[FILL:.*]] = algeco.generic outs
// CHECK:         %[[T:.*]] = algeco.generic ins({{.*}}) outs(%[[FILL]] : tensor<4xf32>)
// CHECK:         arith.maximumf
// CHECK:         algeco.generic ins(%[[T]], %{{.*}} :
func.func @maximum_is_not_folded(%x: tensor<4x8xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4xf32>
  %fill = algeco.generic outs(%e0 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>], iterator_types = ["parallel"]} {
  ^bb0(%o: f32):
    %zero = arith.constant 0.0 : f32
    algeco.yield %zero : f32
  } -> tensor<4xf32>
  %t = algeco.generic ins(%x : tensor<4x8xf32>) outs(%fill : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i, k) -> (i, k)>, affine_map<(i, k) -> (i)>],
                  iterator_types = ["parallel", "reduction"]} {
  ^bb0(%v: f32, %acc: f32):
    %s = arith.maximumf %acc, %v : f32
    algeco.yield %s : f32
  } -> tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %r = algeco.generic ins(%t, %y : tensor<4xf32>, tensor<4xf32>) outs(%e1 : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %u = arith.addf %a, %b : f32
    algeco.yield %u : f32
  } -> tensor<4xf32>
  func.return %r : tensor<4xf32>
}
