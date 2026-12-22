// RUN: algeco %s --split-input-file -p algeco-layout | filecheck %s
// RUN: algeco %s --split-input-file -p 'algeco-layout{generic=0 operand=1 permutation=1,0}' | filecheck %s --check-prefix=FORCED

// Weights stored (n, k), as PyTorch does: transposed to (k, n), and the loops
// in the order (i, k, j). The transpose of the constant is folded later, by
// algeco-fold-constants.
// CHECK-LABEL: func.func @pytorch_layout
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>, %[[I:.*]]: tensor<4x6xf32>)
// CHECK-NEXT:    %[[W:.*]] = arith.constant {{.*}} : tensor<6x8xf32>
// CHECK-NEXT:    %[[T:.*]] = algeco.transpose %[[W]] {permutation = array<i64: 1, 0>} : tensor<6x8xf32> -> tensor<8x6xf32>
// CHECK-NEXT:    algeco.generic ins(%[[X]], %[[T]] : tensor<4x8xf32>, tensor<8x6xf32>) outs(%[[I]] : tensor<4x6xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>]
// CHECK-SAME:      iterator_types = ["parallel", "reduction", "parallel"]
func.func @pytorch_layout(%x: tensor<4x8xf32>, %init: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %w = arith.constant dense<1.0> : tensor<6x8xf32>
  %r = algeco.generic ins(%x, %w : tensor<4x8xf32>, tensor<6x8xf32>) outs(%init : tensor<4x6xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (j, k)>, affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x6xf32>
  func.return %r : tensor<4x6xf32>
}

// -----

// Weights stored (k, n): the layout stays, only the loops change.
// CHECK-LABEL: func.func @layout_of_tasks_1_and_2
// CHECK-NOT:     algeco.transpose
// CHECK:         algeco.generic ins(%{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<8x6xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>]
// CHECK-SAME:      iterator_types = ["parallel", "reduction", "parallel"]
func.func @layout_of_tasks_1_and_2(%x: tensor<4x8xf32>, %init: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %w = arith.constant dense<1.0> : tensor<8x6xf32>
  %r = algeco.generic ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%init : tensor<4x6xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x6xf32>
  func.return %r : tensor<4x6xf32>
}

// -----

// The weights are an argument, not a constant: a transpose would cost a copy
// at run time, so the pass only chooses the loop order. Here the dot form
// (i, j, k) is the only one without a jump through memory.
// CHECK-LABEL: func.func @argument
// CHECK-NOT:     algeco.transpose
// CHECK:         iterator_types = ["parallel", "parallel", "reduction"]
func.func @argument(%x: tensor<4x8xf32>, %w: tensor<6x8xf32>, %init: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %r = algeco.generic ins(%x, %w : tensor<4x8xf32>, tensor<6x8xf32>) outs(%init : tensor<4x6xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (j, k)>, affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x6xf32>
  func.return %r : tensor<4x6xf32>
}

// -----

// A forced choice for generic 0: the layout of the constant, no interchange.
// FORCED-LABEL: func.func @forced
// FORCED:         %[[T:.*]] = algeco.transpose
// FORCED-NEXT:    algeco.generic ins(%{{.*}}, %[[T]] : tensor<4x8xf32>, tensor<6x8xf32>)
// FORCED-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
func.func @forced(%x: tensor<4x8xf32>, %init: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %w = arith.constant dense<1.0> : tensor<8x6xf32>
  %r = algeco.generic ins(%x, %w : tensor<4x8xf32>, tensor<8x6xf32>) outs(%init : tensor<4x6xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (k, j)>, affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x6xf32>
  func.return %r : tensor<4x6xf32>
}
