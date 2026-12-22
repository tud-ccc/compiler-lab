"""Task 3 testbed: layouts of constants, on two versions of the digit MLP.

    pixi run task3                     # both models, every stage below
    pixi run task3 --model pytorch     # one model: mlp or pytorch
    pixi run task3 --llvm-vectorize    # + every stage again, with LLVM's vectorizers
    pixi run task3 --batch 1           # one image per call
    pixi run task3 --passes 'canonicalize,algeco-generalize,...'

The weights are compiled into the code as constants (staged compilation). Both
models compute the same function with the same weights, stored in two layouts:

- mlp:      relu(x @ w1 + b1) @ w2 + b2, weights stored (in, out), as in Tasks 1-2
- pytorch:  linear(relu(linear(x, w1, b1)), w2, b2), weights stored (out, in),
            as PyTorch's nn.Linear stores them; linear(x, w, b) = x @ w.T + b

See README.md in this directory for where your code and its tests are.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

import algeco
from algeco.testbed import Stage, Task, main

HERE = Path(__file__).parent

# The weights of the digit classifier, 64 -> 256 -> 10, stored (in, out).
_rng = np.random.default_rng(0)
w1, b1, w2, b2 = (
    _rng.standard_normal(shape, dtype=np.float32)
    for shape in [(64, 256), (256,), (256, 10), (10,)]
)
# The same weights as PyTorch stores them: (out, in).
w1_pt, w2_pt = w1.T.copy(), w2.T.copy()


def mlp(x):
    return algeco.relu(x @ w1 + b1) @ w2 + b2


def pytorch(x):
    return algeco.linear(algeco.relu(algeco.linear(x, w1_pt, b1)), w2_pt, b2)


def numpy_mlp(x):
    return np.maximum(x @ w1 + b1, 0) @ w2 + b2


def inputs(batch: int) -> list[np.ndarray]:
    """A batch of random inputs; the weights are constants."""
    return [np.random.default_rng(1).standard_normal((batch, 64), dtype=np.float32)]


def stage(name: str, passes: str) -> Stage:
    """A stage that starts from `algeco` operations on tensors.

    From `algeco-fuse` on, the order of float additions may change (bias
    folding), so results must be close, not bit-identical.
    """
    return Stage(name, passes, frontend="algeco", exact=False)


# The pipelines, each a continuation of the one before.
GENERIC = "canonicalize,algeco-generalize"
FUSE = ",algeco-fuse,dce"  # Task 2
COPIES = ",algeco-fuse-copies,dce"  # part 1
LAYOUT = ",algeco-layout,algeco-fold-constants,algeco-generalize,dce"  # part 2
TO_LOOPS = ",algeco-bufferize,algeco-lower-to-loops"
LOOP_PASSES = ",algeco-interchange,algeco-fuse-loops"  # Task 1

STAGES = [
    # The reference: the loops of Task 1, as the LoopEmitter emits them.
    Stage("loops of Task 1", ""),
    stage("Task 2", GENERIC + FUSE + TO_LOOPS + LOOP_PASSES),
    stage("fused copies", GENERIC + FUSE + COPIES + TO_LOOPS + LOOP_PASSES),
    stage("layout", GENERIC + FUSE + COPIES + LAYOUT + TO_LOOPS + LOOP_PASSES),
]

TASKS = {
    "mlp": Task(
        title="Task 3: layouts, on the MLP with weights stored (in, out)",
        description="Model: relu(x @ w1 + b1) @ w2 + b2, 64 -> 256 -> 10",
        model=mlp,
        numpy_model=numpy_mlp,
        inputs=inputs,
        stages=STAGES,
    ),
    "pytorch": Task(
        title="Task 3: layouts, on the MLP with weights stored (out, in)",
        description=(
            "Model: linear(relu(linear(x, w1, b1)), w2, b2), 64 -> 256 -> 10,"
            " linear(x, w, b) = x @ w.T + b"
        ),
        model=pytorch,
        numpy_model=numpy_mlp,
        inputs=inputs,
        stages=STAGES,
    ),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", choices=[*TASKS, "both"], default="both")
    args, rest = parser.parse_known_args()
    names = list(TASKS) if args.model == "both" else [args.model]
    codes = []
    for n, name in enumerate(names):
        if n:
            print("\n")
        codes.append(main(TASKS[name], rest, out=HERE / "out" / name))
    sys.exit(max(codes))
