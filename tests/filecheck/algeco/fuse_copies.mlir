// RUN: algeco %s --split-input-file -p algeco-fuse-copies,dce | filecheck %s

// The matmul reads w through the composed map, w[j, k]; the transposed
// tensor is gone. A copy fuses into a reduction too.
// CHECK-LABEL: func.func @transpose_into_matmul
// CHECK-SAME:    (%[[X:.*]]: tensor<4x3xf32>, %[[W:.*]]: tensor<5x3xf32>, %[[I:.*]]: tensor<4x5xf32>)
// CHECK-NEXT:    %[[R:.*]] = algeco.generic ins(%[[X]], %[[W]] : tensor<4x3xf32>, tensor<5x3xf32>) outs(%[[I]] : tensor<4x5xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %[[B:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK-NEXT:      %[[P:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[ACC]], %[[P]]
// CHECK-NEXT:      algeco.yield %[[S]]
// CHECK:         func.return %[[R]]
func.func @transpose_into_matmul(%x: tensor<4x3xf32>, %w: tensor<5x3xf32>, %init: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %e = tensor.empty() : tensor<3x5xf32>
  %t = algeco.generic ins(%w : tensor<5x3xf32>) outs(%e : tensor<3x5xf32>)
      attributes {indexing_maps = [affine_map<(k, j) -> (j, k)>, affine_map<(k, j) -> (k, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  } -> tensor<3x5xf32>
  %r = algeco.generic ins(%x, %t : tensor<4x3xf32>, tensor<3x5xf32>) outs(%init : tensor<4x5xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x5xf32>
  func.return %r : tensor<4x5xf32>
}

// -----

// A copy with two uses: each user reads b through its own map, and the
// broadcast tensor is gone.
// CHECK-LABEL: func.func @two_uses
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<8xf32>)
// CHECK-NOT:     ins(%[[B]] : tensor<8xf32>) outs
// CHECK:         %[[S:.*]] = algeco.generic ins(%[[X]], %[[B]] : tensor<4x8xf32>, tensor<8xf32>)
// CHECK-SAME:      affine_map<(d0, d1) -> (d1)>
// CHECK:         algeco.generic ins(%[[S]], %[[B]] : tensor<4x8xf32>, tensor<8xf32>)
// CHECK-SAME:      affine_map<(d0, d1) -> (d1)>
func.func @two_uses(%x: tensor<4x8xf32>, %b: tensor<8xf32>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<4x8xf32>
  %bc = algeco.generic ins(%b : tensor<8xf32>) outs(%e0 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %s = algeco.generic ins(%x, %bc : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %c: f32, %o: f32):
    %r = arith.addf %a, %c : f32
    algeco.yield %r : f32
  } -> tensor<4x8xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %m = algeco.generic ins(%s, %bc : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e2 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %c: f32, %o: f32):
    %r = arith.maximumf %a, %c : f32
    algeco.yield %r : f32
  } -> tensor<4x8xf32>
  func.return %m : tensor<4x8xf32>
}
