// RUN: algeco %s --split-input-file -p algeco-bufferize | filecheck %s

// Arguments become buffers; the result is written into %out.
// CHECK-LABEL: func.func @result_is_written_into_out
// CHECK-SAME:    (%[[X:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>) {
// CHECK-NOT:     memref.alloc
// CHECK:         algeco.generic ins(%[[X]] : memref<4x8xf32>) outs(%[[OUT]] : memref<4x8xf32>)
// CHECK:         algeco.yield
// CHECK-NEXT:    }
// CHECK-NEXT:    func.return
// CHECK-NOT:     tensor
func.func @result_is_written_into_out(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e = tensor.empty() : tensor<4x8xf32>
  %r = algeco.generic ins(%x : tensor<4x8xf32>) outs(%e : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @maps_and_body_are_kept
// CHECK-SAME:    (%[[X:.*]]: memref<4x16xf32>, %[[W:.*]]: memref<16x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK:         algeco.generic ins(%[[X]], %[[W]] : {{.*}}) outs(%[[OUT]] : memref<4x8xf32>)
// CHECK-SAME:      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-NEXT:    ^{{.*}}(%[[A:.*]]: f32, %[[B:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK-NEXT:      %[[P:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:      %[[S:.*]] = arith.addf %[[ACC]], %[[P]]
// CHECK-NEXT:      algeco.yield %[[S]]
func.func @maps_and_body_are_kept(%x: tensor<4x16xf32>, %w: tensor<16x8xf32>) -> tensor<4x8xf32> {
  %e = tensor.empty() : tensor<4x8xf32>
  %r = algeco.generic ins(%x, %w : tensor<4x16xf32>, tensor<16x8xf32>) outs(%e : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                   affine_map<(i, j, k) -> (k, j)>,
                                   affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// An intermediate tensor.empty becomes an alloc and a dealloc.
// CHECK-LABEL: func.func @empty_becomes_an_allocation
// CHECK-SAME:    (%[[X:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK:         %[[T:.*]] = memref.alloc(){{.*}} : memref<4x8xf32>
// CHECK:         algeco.generic ins(%[[X]] : {{.*}}) outs(%[[T]] : memref<4x8xf32>)
// CHECK:         algeco.generic ins(%[[T]] : {{.*}}) outs(%[[OUT]] : memref<4x8xf32>)
// CHECK:         memref.dealloc %[[T]]
// CHECK-NEXT:    func.return
func.func @empty_becomes_an_allocation(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e0 = tensor.empty() : tensor<4x8xf32>
  %t = algeco.generic ins(%x : tensor<4x8xf32>) outs(%e0 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %r = algeco.generic ins(%t : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// The fill and the generic that accumulates into it share a buffer.
// CHECK-LABEL: func.func @chain_shares_one_buffer
// CHECK-SAME:    (%[[X:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK-NOT:     memref.alloc
// CHECK:         algeco.generic outs(%[[OUT]] : memref<4x8xf32>)
// CHECK:         algeco.generic ins(%[[X]] : {{.*}}) outs(%[[OUT]] : memref<4x8xf32>)
// CHECK-NOT:     algeco.generic
func.func @chain_shares_one_buffer(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e = tensor.empty() : tensor<4x8xf32>
  %fill = algeco.generic outs(%e : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%o: f32):
    %z = arith.constant 0.0 : f32
    algeco.yield %z : f32
  } -> tensor<4x8xf32>
  %r = algeco.generic ins(%x : tensor<4x8xf32>) outs(%fill : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %acc: f32):
    %s = arith.addf %acc, %a : f32
    algeco.yield %s : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// Arguments belong to the caller and are not written.
// CHECK-LABEL: func.func @argument_is_copied_before_writing
// CHECK-SAME:    (%[[X:.*]]: memref<4x8xf32>, %[[Y:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK:         %[[T:.*]] = memref.alloc(){{.*}} : memref<4x8xf32>
// CHECK:         algeco.generic ins(%[[Y]] : memref<4x8xf32>) outs(%[[T]] : memref<4x8xf32>)
// CHECK-NEXT:    ^{{.*}}(%[[V:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      algeco.yield %[[V]]
// CHECK:         algeco.generic ins(%[[X]] : memref<4x8xf32>) outs(%[[T]] : memref<4x8xf32>)
// CHECK-NOT:     outs(%[[Y]]
func.func @argument_is_copied_before_writing(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %r = algeco.generic ins(%x : tensor<4x8xf32>) outs(%y : tensor<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%a: f32, %acc: f32):
    %s = arith.addf %acc, %a : f32
    algeco.yield %s : f32
  } -> tensor<4x8xf32>
  func.return %r : tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @returned_argument_is_copied_into_out
// CHECK-SAME:    (%[[X:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK-NEXT:    algeco.generic ins(%[[X]] : memref<4x8xf32>) outs(%[[OUT]] : memref<4x8xf32>)
// CHECK-NEXT:    ^{{.*}}(%[[V:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:      algeco.yield %[[V]]
// CHECK-NEXT:    }
// CHECK-NEXT:    func.return
func.func @returned_argument_is_copied_into_out(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  func.return %x : tensor<4x8xf32>
}

// -----

// CHECK:       "memref.global"()
// CHECK-SAME:    sym_name = "[[SYM:.*]]", type = memref<2xf32>, initial_value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// CHECK-SAME:    constant
// CHECK-LABEL: func.func @constant_becomes_a_global
// CHECK-SAME:    (%[[OUT:.*]]: memref<2xf32>)
// CHECK:         %[[C:.*]] = memref.get_global @[[SYM]] : memref<2xf32>
// CHECK:         algeco.generic ins(%[[C]] : memref<2xf32>) outs(%[[OUT]] : memref<2xf32>)
// CHECK-NOT:     arith.constant
func.func @constant_becomes_a_global() -> tensor<2xf32> {
  %c = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %e = tensor.empty() : tensor<2xf32>
  %r = algeco.generic ins(%c : tensor<2xf32>) outs(%e : tensor<2xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%a: f32, %o: f32):
    algeco.yield %a : f32
  } -> tensor<2xf32>
  func.return %r : tensor<2xf32>
}
