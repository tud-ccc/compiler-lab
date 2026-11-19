// RUN: algeco %s --split-input-file -p canonicalize | filecheck %s

// relu(relu(x)) -> relu(x).
// CHECK-LABEL: func.func @relu_of_relu_is_relu
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>)
// CHECK:         %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK:         %[[BC:.*]] = algeco.broadcast %[[ZERO]]
// CHECK:         %[[R:.*]] = algeco.max %[[X]], %[[BC]]
// CHECK-NEXT:    func.return %[[R]]
func.func @relu_of_relu_is_relu(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %0 = algeco.broadcast %zero : tensor<f32> -> tensor<4x8xf32>
  %1 = algeco.max %x, %0 : tensor<4x8xf32>
  %2 = algeco.broadcast %zero : tensor<f32> -> tensor<4x8xf32>
  %3 = algeco.max %1, %2 : tensor<4x8xf32>
  func.return %3 : tensor<4x8xf32>
}

// -----

// max(max(x, bc(0)), bc(1)) -> max(x, bc(1)).
// CHECK-LABEL: func.func @two_constant_bounds_fold
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>)
// CHECK:         %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK:         %[[BC:.*]] = algeco.broadcast %[[ONE]]
// CHECK:         %[[R:.*]] = algeco.max %[[X]], %[[BC]]
// CHECK-NEXT:    func.return %[[R]]
func.func @two_constant_bounds_fold(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %0 = algeco.broadcast %zero : tensor<f32> -> tensor<4x8xf32>
  %1 = algeco.max %x, %0 : tensor<4x8xf32>
  %2 = algeco.broadcast %one : tensor<f32> -> tensor<4x8xf32>
  %3 = algeco.max %1, %2 : tensor<4x8xf32>
  func.return %3 : tensor<4x8xf32>
}

// -----

// The max of two rows is taken before broadcasting.
// CHECK-LABEL: func.func @max_of_two_rows_is_hoisted
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>, %[[A:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<8xf32>)
// CHECK:         %[[M:.*]] = algeco.max %[[A]], %[[B]] : tensor<8xf32>
// CHECK:         %[[BC:.*]] = algeco.broadcast %[[M]]
// CHECK:         %[[R:.*]] = algeco.max %[[X]], %[[BC]]
// CHECK-NEXT:    func.return %[[R]]
func.func @max_of_two_rows_is_hoisted(%x: tensor<4x8xf32>, %a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.broadcast %a : tensor<8xf32> -> tensor<4x8xf32>
  %1 = algeco.max %x, %0 : tensor<4x8xf32>
  %2 = algeco.broadcast %b : tensor<8xf32> -> tensor<4x8xf32>
  %3 = algeco.max %1, %2 : tensor<4x8xf32>
  func.return %3 : tensor<4x8xf32>
}

// -----

// Unchanged: relu(relu(x) + 1).
// CHECK-LABEL: func.func @no_reassociation_across_add
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>)
// CHECK-DAG:     %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK-DAG:     %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK:         %[[BC0:.*]] = algeco.broadcast %[[ZERO]]
// CHECK:         %[[M:.*]] = algeco.max %[[X]], %[[BC0]]
// CHECK:         %[[BC1:.*]] = algeco.broadcast %[[ONE]]
// CHECK:         %[[S:.*]] = algeco.add %[[M]], %[[BC1]]
// CHECK:         %[[R:.*]] = algeco.max %[[S]], %[[BC0]]
// CHECK-NEXT:    func.return %[[R]]
func.func @no_reassociation_across_add(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %0 = algeco.broadcast %zero : tensor<f32> -> tensor<4x8xf32>
  %1 = algeco.max %x, %0 : tensor<4x8xf32>
  %2 = algeco.broadcast %one : tensor<f32> -> tensor<4x8xf32>
  %3 = algeco.add %1, %2 : tensor<4x8xf32>
  %4 = algeco.max %3, %0 : tensor<4x8xf32>
  func.return %4 : tensor<4x8xf32>
}

// -----

// Unchanged: the inner max has another use.
// CHECK-LABEL: func.func @shared_inner_max_is_kept
// CHECK-SAME:    (%[[X:.*]]: tensor<4x8xf32>)
// CHECK-DAG:     %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK-DAG:     %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// CHECK:         %[[BC0:.*]] = algeco.broadcast %[[ZERO]]
// CHECK:         %[[INNER:.*]] = algeco.max %[[X]], %[[BC0]]
// CHECK:         %[[BC1:.*]] = algeco.broadcast %[[ONE]]
// CHECK:         %[[OUTER:.*]] = algeco.max %[[INNER]], %[[BC1]]
// CHECK-NEXT:    func.return %[[INNER]], %[[OUTER]]
func.func @shared_inner_max_is_kept(%x: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %0 = algeco.broadcast %zero : tensor<f32> -> tensor<4x8xf32>
  %1 = algeco.max %x, %0 : tensor<4x8xf32>
  %2 = algeco.broadcast %one : tensor<f32> -> tensor<4x8xf32>
  %3 = algeco.max %1, %2 : tensor<4x8xf32>
  func.return %1, %3 : tensor<4x8xf32>, tensor<4x8xf32>
}

// -----

// Unchanged: the broadcast operands have different shapes.
// CHECK-LABEL: func.func @broadcasts_of_different_shapes_are_kept
// CHECK-SAME:    (%[[A:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<1x8xf32>)
// CHECK:         %[[BCA:.*]] = algeco.broadcast %[[A]] : tensor<8xf32> -> tensor<4x8xf32>
// CHECK:         %[[BCB:.*]] = algeco.broadcast %[[B]] : tensor<1x8xf32> -> tensor<4x8xf32>
// CHECK:         %[[R:.*]] = algeco.max %[[BCA]], %[[BCB]]
// CHECK-NEXT:    func.return %[[R]]
func.func @broadcasts_of_different_shapes_are_kept(%a: tensor<8xf32>, %b: tensor<1x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.broadcast %a : tensor<8xf32> -> tensor<4x8xf32>
  %1 = algeco.broadcast %b : tensor<1x8xf32> -> tensor<4x8xf32>
  %2 = algeco.max %0, %1 : tensor<4x8xf32>
  func.return %2 : tensor<4x8xf32>
}

// -----

// Folding follows arith.maximumf: max(-0.0, +0.0) = +0.0.
// CHECK-LABEL: func.func @folding_keeps_the_positive_zero
// CHECK-NEXT:    %[[C:.*]] = arith.constant dense<0.000000e+00>
// CHECK-NEXT:    func.return %[[C]]
func.func @folding_keeps_the_positive_zero() -> tensor<f32> {
  %a = arith.constant dense<-0.0> : tensor<f32>
  %b = arith.constant dense<0.0> : tensor<f32>
  %0 = algeco.max %a, %b : tensor<f32>
  func.return %0 : tensor<f32>
}

// -----

// max(a, a) -> a.
// CHECK-LABEL: func.func @max_of_a_value_with_itself
// CHECK-SAME:    (%[[A:.*]]: tensor<4x8xf32>)
// CHECK-NEXT:    func.return %[[A]]
func.func @max_of_a_value_with_itself(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = algeco.max %a, %a : tensor<4x8xf32>
  func.return %0 : tensor<4x8xf32>
}
