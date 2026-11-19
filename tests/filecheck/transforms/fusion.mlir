// RUN: algeco %s --split-input-file -p algeco-fuse-loops | filecheck %s

// The broadcast of a bias row, then the add: fused into one nest, the bias
// forwarded into the add, and the copy %t removed with its alloc and dealloc.
// CHECK-LABEL: func.func @bias_copy_is_fused_away
// CHECK-SAME:    (%[[X:.*]]: memref<2x4xf32>, %[[B:.*]]: memref<4xf32>, %[[OUT:.*]]: memref<2x4xf32>)
// CHECK-NOT:     memref.alloc
// CHECK:         scf.for %[[I:.*]] =
// CHECK-NEXT:      scf.for %[[J:.*]] =
// CHECK-NEXT:        %[[V:.*]] = memref.load %[[B]][%[[J]]]
// CHECK-NEXT:        %[[A:.*]] = memref.load %[[X]][%[[I]], %[[J]]]
// CHECK-NEXT:        %[[S:.*]] = arith.addf %[[A]], %[[V]]
// CHECK-NEXT:        memref.store %[[S]], %[[OUT]][%[[I]], %[[J]]]
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NOT:     memref.dealloc
// CHECK:         func.return
func.func @bias_copy_is_fused_away(%x: memref<2x4xf32>, %b: memref<4xf32>, %out: memref<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<2x4xf32>
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      %v = memref.load %b[%j] : memref<4xf32>
      memref.store %v, %t[%i, %j] : memref<2x4xf32>
    }
  }
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      %a = memref.load %x[%i, %j] : memref<2x4xf32>
      %w = memref.load %t[%i, %j] : memref<2x4xf32>
      %s = arith.addf %a, %w : f32
      memref.store %s, %out[%i, %j] : memref<2x4xf32>
    }
  }
  memref.dealloc %t : memref<2x4xf32>
  func.return
}

// -----

// The add lands after the k loop; %t stays, as it is stored inside it.
// CHECK-LABEL: func.func @matmul_and_add_fuse_at_depth_two
// CHECK-SAME:    (%{{.*}}: memref<2x3xf32>, %{{.*}}: memref<3x4xf32>, %[[B:.*]]: memref<2x4xf32>, %[[OUT:.*]]: memref<2x4xf32>)
// CHECK:         %[[T:.*]] = memref.alloc()
// CHECK-NEXT:    scf.for %[[I:.*]] =
// CHECK-NEXT:      scf.for %[[J:.*]] =
// CHECK-NEXT:        scf.for %{{.*}} =
// CHECK:               memref.store %{{.*}}, %[[T]][%[[I]], %[[J]]]
// CHECK-NEXT:        }
// CHECK-NEXT:        %[[ACC:.*]] = memref.load %[[T]][%[[I]], %[[J]]]
// CHECK-NEXT:        %[[BIAS:.*]] = memref.load %[[B]][%[[I]], %[[J]]]
// CHECK-NEXT:        %[[R:.*]] = arith.addf %[[ACC]], %[[BIAS]]
// CHECK-NEXT:        memref.store %[[R]], %[[OUT]][%[[I]], %[[J]]]
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    memref.dealloc %[[T]]
func.func @matmul_and_add_fuse_at_depth_two(%x: memref<2x3xf32>, %w: memref<3x4xf32>, %b: memref<2x4xf32>, %out: memref<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %t = memref.alloc() : memref<2x4xf32>
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c3 step %c1 {
        %a = memref.load %x[%i, %k] : memref<2x3xf32>
        %v = memref.load %w[%k, %j] : memref<3x4xf32>
        %c = memref.load %t[%i, %j] : memref<2x4xf32>
        %p = arith.mulf %a, %v : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %t[%i, %j] : memref<2x4xf32>
      }
    }
  }
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      %acc = memref.load %t[%i, %j] : memref<2x4xf32>
      %bias = memref.load %b[%i, %j] : memref<2x4xf32>
      %r = arith.addf %acc, %bias : f32
      memref.store %r, %out[%i, %j] : memref<2x4xf32>
    }
  }
  memref.dealloc %t : memref<2x4xf32>
  func.return
}
