"""Task 2 testbed: the `algeco` pipeline on the digit MLP.

    pixi run task2                     # every stage below
    pixi run task2 --llvm-vectorize    # + every stage again, with LLVM's vectorizers
    pixi run task2 --batch 1024        # a batch that doesn't fit in the cache
    pixi run task2 --passes 'algeco-generalize,algeco-bufferize,algeco-lower-to-loops'

See README.md in this directory for where your code and its tests are.
"""

import sys
from pathlib import Path

import numpy as np

import algeco
from algeco.testbed import Stage, Task, main


def mlp(x, w1, b1, w2, b2):
    return algeco.relu(x @ w1 + b1) @ w2 + b2


def numpy_mlp(x, w1, b1, w2, b2):
    return np.maximum(x @ w1 + b1, 0) @ w2 + b2


def inputs(batch: int) -> list[np.ndarray]:
    """Random input and weights of the digit classifier: 64 -> 256 -> 10."""
    rng = np.random.default_rng(0)
    shapes = [(batch, 64), (64, 256), (256,), (256, 10), (10,)]
    return [rng.standard_normal(shape, dtype=np.float32) for shape in shapes]


def stage(name: str, passes: str, exact: bool = True) -> Stage:
    """A stage that starts from `algeco` operations on tensors."""
    return Stage(name, passes, frontend="algeco", exact=exact)


# The pipelines, each a continuation of the one before.
GENERIC = "canonicalize,algeco-generalize"
TO_LOOPS = ",algeco-bufferize,algeco-lower-to-loops"
FUSE = ",algeco-fuse,dce"
LOOP_PASSES = ",algeco-interchange,algeco-fuse-loops"  # your passes of Task 1

TASK = Task(
    title="Task 2: values, generic operations, fusion",
    description="Model: digit MLP, relu(x @ w1 + b1) @ w2 + b2, 64 -> 256 -> 10",
    model=mlp,
    numpy_model=numpy_mlp,
    inputs=inputs,
    stages=[
        # The reference: the loops of Task 1, as the LoopEmitter emits them.
        Stage("loops of Task 1", ""),
        # Parts 1 and 2: on tensors, run by the interpreter.
        stage("algeco", ""),
        stage("canonicalized", "canonicalize"),
        stage("generalized", GENERIC),
        # Part 3: from here on, compiled.
        stage("to loops", GENERIC + TO_LOOPS),
        stage("to loops, loop passes", GENERIC + TO_LOOPS + LOOP_PASSES),
        # Part 4: fusion may change the order of float additions.
        stage("fused (interpreted)", GENERIC + FUSE, exact=False),
        stage("fused", GENERIC + FUSE + TO_LOOPS, exact=False),
        stage(
            "fused, loop passes", GENERIC + FUSE + TO_LOOPS + LOOP_PASSES, exact=False
        ),
    ],
)

if __name__ == "__main__":
    sys.exit(main(TASK, out=Path(__file__).parent / "out"))
