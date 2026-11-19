// RUN: algeco %s --split-input-file | filecheck %s

// CHECK-LABEL: func.func @loops_on_buffers_round_trip
// CHECK-SAME:    (%[[X:.*]]: memref<4xf32>, %[[OUT:.*]]: memref<4xf32>)
// CHECK-DAG:     %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK:         scf.for %[[I:.*]] = %[[C0]] to %[[C4]] step %[[C1]] {
// CHECK-NEXT:      %[[V:.*]] = memref.load %[[X]][%[[I]]] : memref<4xf32>
// CHECK-NEXT:      %[[R:.*]] = arith.maximumf %[[V]], %[[ZERO]] : f32
// CHECK-NEXT:      memref.store %[[R]], %[[OUT]][%[[I]]] : memref<4xf32>
// CHECK-NEXT:    }
func.func @loops_on_buffers_round_trip(%x: memref<4xf32>, %out: memref<4xf32>) {
  %zero = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.load %x[%i] : memref<4xf32>
    %r = arith.maximumf %v, %zero : f32
    memref.store %r, %out[%i] : memref<4xf32>
  }
  func.return
}
