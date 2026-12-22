# Task 3: layouts of constants

The weights of the MLP are now constants in the code (staged compilation), and
the compiler may store them in whatever order suits the loops that read them.
You add a transpose to `algeco`, fuse copies into the operations that read
them, and choose the loop order and the layout of the constants of every
generic together:

```
expression tree
  --AlgecoEmitter-->              algeco.matmul, add, max, broadcast, transpose
  --canonicalize-->               two transposes in a row become one         part 1
  --algeco-generalize-->          algeco.generic (transposes too)            part 1
  --algeco-fuse,dce-->            as in Task 2
  --algeco-fuse-copies,dce-->     no copies left between generics            part 1
  --algeco-layout-->              loop order + transposes of constants       part 2
  --algeco-fold-constants-->      transposed constants, computed now         part 1
  --algeco-generalize,dce-->      (transposes of non-constants, if forced)
  --algeco-bufferize,...-->       as in Tasks 1 and 2
```

| Part | File (in `src/algeco/`) | You write | Tests |
|---|---|---|---|
| 1 | `transforms/transposes.py` | `compose`, `transpose_map`, `ComposeTransposes`, `GeneralizeTranspose`, `fold_transpose` | `tests/test_transpose.py`, `tests/filecheck/algeco/{transpose,generalize_transpose,fold_constants}.mlir` |
| 1 | `transforms/fuse_copies.py` | `is_copy`, `can_fuse_copy`, `FuseCopy` | `tests/test_fuse_copies.py`, `tests/filecheck/algeco/fuse_copies.mlir` |
| 2 | `transforms/layout.py` | `permuted_map`, `transposed_map`, `layout_cost`, `choose_layout`, `apply_layout` | `tests/test_layout.py`, `tests/filecheck/algeco/layout.mlir` |

Provided: the frontend's `transpose`, `.T` and `linear`, the op
`algeco.transpose` (`dialects/algeco.py`), its interpretation, and the drivers
of the three passes. Your code builds on your Tasks 1 and 2: `FuseCopy` calls
your `FuseElementwise.fuse`. `layout_cost` uses the provided
`cache_lines_per_iteration` (in `interchange.py`), the cost model of Task 1.

The handout explains the details; every function you write has a docstring
that says what it must do.

## Tests

```
pixi run test -m task3_part1       # the tests of one part (also part2)
pixi run test tests/test_layout.py -k cost
pixi run filecheck                 # the tests in tests/filecheck/
pixi run test-all                  # everything
```

The tests `test_your_fuse_of_task2_*` (part 1) check that your `fuse` of
Task 2 also handles a reduction as consumer, which Task 2 never asked for.

To try a pass on a file of your own:

```
pixi run algeco tests/filecheck/algeco/layout.mlir -p algeco-layout
pixi run algeco my.mlir -p 'algeco-layout{generic=0 order=0,2,1}'
```

## Run the testbed

```
pixi run task3                     # both models, every stage below
pixi run task3 --model pytorch     # one model: mlp or pytorch
pixi run task3 --batch 1           # one image per call
pixi run task3 --llvm-vectorize    # + every stage again, with LLVM's vectorizers
pixi run task3 --passes '...'      # your own pipeline (and the reference)
```

The testbed compiles two versions of the MLP. Both have the same weights,
compiled in as constants, and compute the same function, but store the
weights differently:

| Model | Computes | Weights stored |
|---|---|---|
| `mlp` | `relu(x @ w1 + b1) @ w2 + b2` | (in, out), as in Tasks 1 and 2 |
| `pytorch` | `linear(relu(linear(x, w1, b1)), w2, b2)` | (out, in), as PyTorch's `nn.Linear` |

`linear(x, w, b)` is `x @ w.T + b`, as PyTorch's `torch.nn.functional.linear`.
Each model runs through four stages:

| Stage | Pipeline | Part |
|---|---|---|
| `loops of Task 1` | no passes, `LoopEmitter` | |
| `Task 2` | the pipeline of Task 2, with your loop passes | |
| `fused copies` | + `algeco-fuse-copies,dce` | 1 |
| `layout` | + `algeco-layout,algeco-fold-constants,algeco-generalize,dce` | 2 |

As in Task 2, the testbed reports for every stage the passes that left the IR
unchanged, whether the result is still correct (close to the first stage:
bias folding changes the order of float additions), the number of buffers and
the time. The IR after every pass is in
`tasks/task3/out/<model>/<stage>/<function>_<shapes>/`.
