// RUN: algeco %s --split-input-file -p algeco-lower-to-loops,cse | filecheck %s
// (cse merges equal index constants, wherever the lowering puts them.)

// One loop per dimension, in order, around loads, the body and a store.
// CHECK-LABEL: func.func @matmul_becomes_an_ijk_nest
// CHECK-SAME:    (%[[X:.*]]: memref<4x16xf32>, %[[W:.*]]: memref<16x8xf32>, %[[C:.*]]: memref<4x8xf32>)
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG:     %[[C16:.*]] = arith.constant 16 : index
// CHECK:         scf.for %[[I:.*]] = %[[C0]] to %[[C4]] step %[[C1]] {
// CHECK-NEXT:      scf.for %[[J:.*]] = %[[C0]] to %[[C8]] step %[[C1]] {
// CHECK-NEXT:        scf.for %[[K:.*]] = %[[C0]] to %[[C16]] step %[[C1]] {
// CHECK-DAG:           %[[A:.*]] = memref.load %[[X]][%[[I]], %[[K]]]
// CHECK-DAG:           %[[B:.*]] = memref.load %[[W]][%[[K]], %[[J]]]
// CHECK-DAG:           %[[ACC:.*]] = memref.load %[[C]][%[[I]], %[[J]]]
// CHECK:               %[[P:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:          %[[S:.*]] = arith.addf %[[ACC]], %[[P]]
// CHECK-NEXT:          memref.store %[[S]], %[[C]][%[[I]], %[[J]]]
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NOT:     algeco.generic
func.func @matmul_becomes_an_ijk_nest(%x: memref<4x16xf32>, %w: memref<16x8xf32>, %c: memref<4x8xf32>) {
  algeco.generic ins(%x, %w : memref<4x16xf32>, memref<16x8xf32>) outs(%c : memref<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                                   affine_map<(i, j, k) -> (k, j)>,
                                   affine_map<(i, j, k) -> (i, j)>],
                  iterator_types = ["parallel", "parallel", "reduction"]} {
  ^bb0(%a: f32, %b: f32, %acc: f32):
    %p = arith.mulf %a, %b : f32
    %s = arith.addf %acc, %p : f32
    algeco.yield %s : f32
  }
  func.return
}

// -----

// CHECK-LABEL: func.func @constant_in_a_map_is_a_constant_index
// CHECK-SAME:    (%[[COL:.*]]: memref<4x1xf32>, %{{.*}}: memref<4x8xf32>)
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         scf.for %[[I:.*]] = %[[C0]]
// CHECK-NEXT:      scf.for %{{.*}} = %[[C0]]
// CHECK:             memref.load %[[COL]][%[[I]], %[[C0]]]
func.func @constant_in_a_map_is_a_constant_index(%col: memref<4x1xf32>, %out: memref<4x8xf32>) {
  algeco.generic ins(%col : memref<4x1xf32>) outs(%out : memref<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, 0)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  }
  func.return
}

// -----

// CHECK-LABEL: func.func @unused_output_is_not_loaded
// CHECK-SAME:    (%[[A:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<4x8xf32>)
// CHECK:         scf.for %[[I:.*]] =
// CHECK-NEXT:      scf.for %[[J:.*]] =
// CHECK-NEXT:        %[[V:.*]] = memref.load %[[A]][%[[I]], %[[J]]]
// CHECK-NEXT:        memref.store %[[V]], %[[OUT]][%[[I]], %[[J]]]
// CHECK-NOT:     memref.load %[[OUT]]
func.func @unused_output_is_not_loaded(%a: memref<4x8xf32>, %out: memref<4x8xf32>) {
  algeco.generic ins(%a : memref<4x8xf32>) outs(%out : memref<4x8xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  }
  func.return
}

// -----

// CHECK-LABEL: func.func @transpose_stores_through_the_output_map
// CHECK-SAME:    (%[[A:.*]]: memref<4x8xf32>, %[[OUT:.*]]: memref<8x4xf32>)
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C8:.*]] = arith.constant 8 : index
// CHECK:         scf.for %[[I:.*]] = %{{.*}} to %[[C4]]
// CHECK-NEXT:      scf.for %[[J:.*]] = %{{.*}} to %[[C8]]
// CHECK-NEXT:        %[[V:.*]] = memref.load %[[A]][%[[I]], %[[J]]]
// CHECK-NEXT:        memref.store %[[V]], %[[OUT]][%[[J]], %[[I]]]
func.func @transpose_stores_through_the_output_map(%a: memref<4x8xf32>, %out: memref<8x4xf32>) {
  algeco.generic ins(%a : memref<4x8xf32>) outs(%out : memref<8x4xf32>)
      attributes {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j, i)>],
                  iterator_types = ["parallel", "parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  }
  func.return
}

// -----

// CHECK-LABEL: func.func @scalar_generic_needs_no_loop
// CHECK-SAME:    (%[[A:.*]]: memref<f32>, %[[OUT:.*]]: memref<f32>)
// CHECK-NOT:     scf.for
// CHECK:         %[[V:.*]] = memref.load %[[A]][]
// CHECK-NEXT:    %[[R:.*]] = arith.mulf %[[V]], %[[V]]
// CHECK-NEXT:    memref.store %[[R]], %[[OUT]][]
// CHECK-NOT:     scf.for
func.func @scalar_generic_needs_no_loop(%a: memref<f32>, %out: memref<f32>) {
  algeco.generic ins(%a : memref<f32>) outs(%out : memref<f32>)
      attributes {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>],
                  iterator_types = []} {
  ^bb0(%x: f32, %o: f32):
    %r = arith.mulf %x, %x : f32
    algeco.yield %r : f32
  }
  func.return
}

// -----

// CHECK-LABEL: func.func @generic_on_tensors_is_left_alone
// CHECK-SAME:    (%[[A:.*]]: tensor<4xf32>)
// CHECK:         %[[R:.*]] = algeco.generic ins(%[[A]] : tensor<4xf32>)
// CHECK:         func.return %[[R]]
// CHECK-NOT:     scf.for
func.func @generic_on_tensors_is_left_alone(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = algeco.generic ins(%a : tensor<4xf32>) outs(%a : tensor<4xf32>)
      attributes {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
                  iterator_types = ["parallel"]} {
  ^bb0(%v: f32, %o: f32):
    algeco.yield %v : f32
  } -> tensor<4xf32>
  func.return %0 : tensor<4xf32>
}
