// RUN: algeco %s --split-input-file -p algeco-interchange | filecheck %s
// RUN: algeco %s --split-input-file -p 'algeco-interchange{order=2,0,1}' | filecheck %s --check-prefix=FORCED

// i, j, k becomes i, k, j; bounds move with their loops.
// CHECK-LABEL: func.func @cost_model_moves_j_innermost
// CHECK-SAME:    (%[[X:.*]]: memref<2x3xf32>, %[[W:.*]]: memref<3x4xf32>, %[[OUT:.*]]: memref<2x4xf32>)
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C3:.*]] = arith.constant 3 : index
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK:         scf.for %[[I:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK-NEXT:      scf.for %[[K:.*]] = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK-NEXT:        scf.for %[[J:.*]] = %[[C0]] to %[[C4]] step %[[C1]] {
// CHECK-NEXT:          %[[A:.*]] = memref.load %[[X]][%[[I]], %[[K]]]
// CHECK-NEXT:          %[[B:.*]] = memref.load %[[W]][%[[K]], %[[J]]]
// CHECK-NEXT:          %[[C:.*]] = memref.load %[[OUT]][%[[I]], %[[J]]]
// CHECK-NEXT:          %[[P:.*]] = arith.mulf %[[A]], %[[B]]
// CHECK-NEXT:          %[[S:.*]] = arith.addf %[[C]], %[[P]]
// CHECK-NEXT:          memref.store %[[S]], %[[OUT]][%[[I]], %[[J]]]
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:    }
func.func @cost_model_moves_j_innermost(%x: memref<2x3xf32>, %w: memref<3x4xf32>, %out: memref<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c3 step %c1 {
        %a = memref.load %x[%i, %k] : memref<2x3xf32>
        %b = memref.load %w[%k, %j] : memref<3x4xf32>
        %c = memref.load %out[%i, %j] : memref<2x4xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %out[%i, %j] : memref<2x4xf32>
      }
    }
  }
  func.return
}

// -----

// A forced order: new position -> old loop, so order=2,0,1 is k, i, j.
// FORCED-LABEL: func.func @forced_order_puts_k_outermost
// FORCED-DAG:     %[[C2:.*]] = arith.constant 2 : index
// FORCED-DAG:     %[[C3:.*]] = arith.constant 3 : index
// FORCED-DAG:     %[[C4:.*]] = arith.constant 4 : index
// FORCED:         scf.for %[[K:.*]] = %{{.*}} to %[[C3]] step %{{.*}} {
// FORCED-NEXT:      scf.for %[[I:.*]] = %{{.*}} to %[[C2]] step %{{.*}} {
// FORCED-NEXT:        scf.for %[[J:.*]] = %{{.*}} to %[[C4]] step %{{.*}} {
// FORCED-NEXT:          memref.load %{{.*}}[%[[I]], %[[K]]]
func.func @forced_order_puts_k_outermost(%x: memref<2x3xf32>, %w: memref<3x4xf32>, %out: memref<2x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c3 step %c1 {
        %a = memref.load %x[%i, %k] : memref<2x3xf32>
        %b = memref.load %w[%k, %j] : memref<3x4xf32>
        %c = memref.load %out[%i, %j] : memref<2x4xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %out[%i, %j] : memref<2x4xf32>
      }
    }
  }
  func.return
}
