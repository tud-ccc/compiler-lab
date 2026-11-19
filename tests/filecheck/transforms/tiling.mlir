// RUN: algeco %s --split-input-file -p 'algeco-strip-mine{sizes=1,2,3},cse' | filecheck %s
// RUN: algeco %s --split-input-file -p 'algeco-tile{sizes=2,2,3},cse' | filecheck %s --check-prefix=TILE
// (cse merges equal constants.)

// Only j is strip-mined: 1 is no tile, and 3 is the whole k loop.
// CHECK-LABEL: func.func @strip_mine_only_j
// CHECK-SAME:    (%[[X:.*]]: memref<4x3xf32>, %[[W:.*]]: memref<3x4xf32>, %[[OUT:.*]]: memref<4x4xf32>)
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C3:.*]] = arith.constant 3 : index
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK:         scf.for %[[I:.*]] = %[[C0]] to %[[C4]] step %[[C1]] {
// CHECK-NEXT:      scf.for %[[JJ:.*]] = %[[C0]] to %[[C4]] step %[[C2]] {
// CHECK-NEXT:        scf.for %[[J0:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK-NEXT:          scf.for %[[K:.*]] = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK-NEXT:            %[[J:.*]] = arith.addi %[[JJ]], %[[J0]]
// CHECK-NEXT:            memref.load %[[X]][%[[I]], %[[K]]]
// CHECK-NEXT:            memref.load %[[W]][%[[K]], %[[J]]]
// CHECK-NEXT:            memref.load %[[OUT]][%[[I]], %[[J]]]
func.func @strip_mine_only_j(%x: memref<4x3xf32>, %w: memref<3x4xf32>, %out: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c3 step %c1 {
        %a = memref.load %x[%i, %k] : memref<4x3xf32>
        %b = memref.load %w[%k, %j] : memref<3x4xf32>
        %c = memref.load %out[%i, %j] : memref<4x4xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %out[%i, %j] : memref<4x4xf32>
      }
    }
  }
  func.return
}

// -----

// The tile loops of i and j move out; k stays a point loop.
// TILE-LABEL: func.func @tile_i_and_j
// TILE-SAME:    (%[[X:.*]]: memref<4x3xf32>, %[[W:.*]]: memref<3x4xf32>, %{{.*}}: memref<4x4xf32>)
// TILE-DAG:     %[[C0:.*]] = arith.constant 0 : index
// TILE-DAG:     %[[C1:.*]] = arith.constant 1 : index
// TILE-DAG:     %[[C2:.*]] = arith.constant 2 : index
// TILE-DAG:     %[[C3:.*]] = arith.constant 3 : index
// TILE-DAG:     %[[C4:.*]] = arith.constant 4 : index
// TILE:         scf.for %[[II:.*]] = %[[C0]] to %[[C4]] step %[[C2]] {
// TILE-NEXT:      scf.for %[[JJ:.*]] = %[[C0]] to %[[C4]] step %[[C2]] {
// TILE-NEXT:        scf.for %[[I0:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// TILE-NEXT:          scf.for %[[J0:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// TILE-NEXT:            scf.for %[[K:.*]] = %[[C0]] to %[[C3]] step %[[C1]] {
// TILE-DAG:               %[[J:.*]] = arith.addi %[[JJ]], %[[J0]]
// TILE-DAG:               %[[I:.*]] = arith.addi %[[II]], %[[I0]]
// TILE:                   memref.load %[[X]][%[[I]], %[[K]]]
// TILE-NEXT:              memref.load %[[W]][%[[K]], %[[J]]]
func.func @tile_i_and_j(%x: memref<4x3xf32>, %w: memref<3x4xf32>, %out: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    scf.for %j = %c0 to %c4 step %c1 {
      scf.for %k = %c0 to %c3 step %c1 {
        %a = memref.load %x[%i, %k] : memref<4x3xf32>
        %b = memref.load %w[%k, %j] : memref<3x4xf32>
        %c = memref.load %out[%i, %j] : memref<4x4xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        memref.store %s, %out[%i, %j] : memref<4x4xf32>
      }
    }
  }
  func.return
}
