# Task 2: values, generic operations, fusion

A second path through the compiler: the frontend emits `algeco` operations on
tensors instead of loops, and your passes bring them down to the loops of
Task 1.

```
expression tree
  --AlgecoEmitter-->          algeco.matmul, add, max, broadcast   (tensors)
  --canonicalize-->           the same, simplified
  --algeco-generalize-->      algeco.generic                       (tensors)
  [--algeco-fuse,dce-->       fewer algeco.generic]                part 4
  --algeco-bufferize-->       algeco.generic                       (buffers)
  --algeco-lower-to-loops-->  scf.for, memref.load/store           as in Task 1
  --your Task 1 passes-->     the backend
```

| Part | File (in `src/algeco/`) | You write | Tests |
|---|---|---|---|
| 1 | `dialects/algeco.py` | `MatmulOp`, `BroadcastOp`, `MaxOp.fold_constants` | `tests/test_algeco_dialect.py`, `tests/filecheck/algeco/canonicalize.mlir` |
| 1 | `frontend/emit_algeco.py` | `visit_Maximum`, `visit_MatMul`, `visit_Broadcast` | `tests/test_algeco_dialect.py` |
| 1 | `transforms/canonicalize_algeco.py` | `ReassociateMax`, `HoistBroadcastOutOfMax` | `tests/filecheck/algeco/canonicalize.mlir` |
| 2 | `dialects/algeco.py` | `GenericOp.verify_maps` | `tests/test_algeco_generic.py` |
| 2 | `transforms/generalize.py` | `GeneralizeMatmul`, `broadcast_map`, `GeneralizeBroadcast` | `tests/filecheck/algeco/generalize.mlir` |
| 2 | `transforms/lower_to_loops.py` | `apply_map`, `LowerGeneric` | `tests/filecheck/algeco/lower_to_loops.mlir` |
| 3 | `transforms/bufferize.py` | `can_write_in_place`, `result_destination`, `allocate`, `copy`, `bufferize_generic`, `bufferize_return` | `tests/test_bufferize.py`, `tests/filecheck/algeco/bufferize.mlir` |
| 4 | `transforms/fuse_generic.py` | `can_fuse`, `fused_map`, `FuseElementwise.fuse`, `is_zero_fill`, `is_sum`, `is_elementwise_add`, `FoldBias` | `tests/test_fuse_generic.py`, `tests/filecheck/algeco/fuse.mlir` |

The handout explains the details; every function you write has a docstring
that says what it must do.

## Tests

```
pixi run test -m task2_part1       # the tests of one part (also part2, part3, part4)
pixi run test tests/test_bufferize.py -k in_place
pixi run filecheck                 # the tests in tests/filecheck/
pixi run test-all                  # everything
```

A few tests run your loop passes of Task 1 on the loops this task produces.
They are marked `task1` and are not graded here: `pixi run test -m "not task1"`
leaves them out, and so does `pixi run test -m "task2_part2 and not task1"` for
one part.

To try a pass on a file of your own:

```
pixi run algeco tests/filecheck/algeco/generalize.mlir -p algeco-generalize
pixi run algeco my.mlir -p algeco-generalize,algeco-bufferize,algeco-lower-to-loops
```

## Run the testbed

```
pixi run task2                     # every stage below
pixi run task2 --llvm-vectorize    # + every stage again, with LLVM's vectorizers
pixi run task2 --batch 1024        # a batch whose buffers don't fit in the cache
pixi run task2 --passes 'canonicalize,algeco-generalize'
```

The testbed compiles the MLP once per stage. The first stage is the loops of
Task 1, without passes: the reference. The others start from `algeco` on
tensors:

| Stage | Pipeline | Runs | Part |
|---|---|---|---|
| `loops of Task 1` | no passes, `LoopEmitter` | compiled | |
| `algeco` | no passes | interpreted | 1 |
| `canonicalized` | `canonicalize` | interpreted | 1 |
| `generalized` | + `algeco-generalize` | interpreted | 2 |
| `to loops` | + `algeco-bufferize,algeco-lower-to-loops` | compiled | 3 |
| `to loops, loop passes` | + `algeco-interchange,algeco-fuse-loops` | compiled | 3 |
| `fused (interpreted)` | `canonicalize,algeco-generalize,algeco-fuse,dce` | interpreted | 4 |
| `fused` | + `algeco-bufferize,algeco-lower-to-loops` | compiled | 4 |
| `fused, loop passes` | + `algeco-interchange,algeco-fuse-loops` | compiled | 4 |

The backend only compiles buffers. A stage whose pipeline ends on tensors is
run by a NumPy interpreter (`src/algeco/interpret.py`) instead: its result is
checked, but it has no time. The interpreter adds every sum in the order of
the loops, so it computes exactly what the compiled code computes.

For every stage, the testbed reports

- the passes that left the IR unchanged: not implemented yet, or nothing to do
  (`canonicalize` finds nothing to simplify in this model)
- the result, compared with the first stage. It must be **bit-identical**,
  except in the stages with `algeco-fuse`, which may change the order of
  float additions: there it must be close
- the number of buffers the code allocates (`memref.alloc`), and the time

A stage that `FAILED` raised an exception: the message, and `compile.log` in
its dump, say where. Stages of parts you have not written yet fail; that is
expected.

The IR after every pass is in `tasks/task2/out/<stage>/mlp_<shapes>/`, as in
Task 1, with the name of the stage spelled with dashes: for example
`tasks/task2/out/to-loops/mlp_64x64_64x256_256_256x10_10/05-algeco-lower-to-loops.mlir`.

## Also useful

- `src/algeco/scalar.py`: the scalar operations of an element type (`add`,
  `mul`, `maximum`, `zero`), and how to recognize them (`is_add`, `is_zero`)
- `src/algeco/transforms/to_linalg.py`: `algeco-to-linalg` turns your generic
  ops into `linalg.generic`, to compare with upstream `mlir-opt`
- `algeco.jit(f, frontend="algeco", passes="...")`: the pipeline from Python
