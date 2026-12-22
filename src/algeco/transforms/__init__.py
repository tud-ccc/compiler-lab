"""Middle-end passes (xDSL).

Every pass is a `ModulePass` with a unique `name`. Register new passes in
`_algeco_passes` below so that `algeco -p <name>` and `algeco.jit(passes=...)`
can find them.
"""

from collections.abc import Callable

from xdsl.passes import ModulePass
from xdsl.transforms import get_all_passes as get_xdsl_passes


def _algeco_passes() -> dict[str, Callable[[], type[ModulePass]]]:
    def interchange():
        from algeco.transforms.interchange import InterchangePass

        return InterchangePass

    def strip_mine():
        from algeco.transforms.tiling import StripMinePass

        return StripMinePass

    def tiling():
        from algeco.transforms.tiling import TileLoopsPass

        return TileLoopsPass

    def fusion():
        from algeco.transforms.fusion import FuseLoopsPass

        return FuseLoopsPass

    def generalize():
        from algeco.transforms.generalize import GeneralizePass

        return GeneralizePass

    def fuse_generic():
        from algeco.transforms.fuse_generic import FuseGenericPass

        return FuseGenericPass

    def bufferize():
        from algeco.transforms.bufferize import BufferizePass

        return BufferizePass

    def lower_to_loops():
        from algeco.transforms.lower_to_loops import LowerToLoopsPass

        return LowerToLoopsPass

    def to_linalg():
        from algeco.transforms.to_linalg import AlgecoToLinalgPass

        return AlgecoToLinalgPass

    def fold_constants():
        from algeco.transforms.transposes import FoldConstantsPass

        return FoldConstantsPass

    def fuse_copies():
        from algeco.transforms.fuse_copies import FuseCopiesPass

        return FuseCopiesPass

    def layout():
        from algeco.transforms.layout import LayoutPass

        return LayoutPass

    def vectorize():
        from algeco.transforms.vectorize import VectorizeLoopsPass

        return VectorizeLoopsPass

    return {
        "algeco-interchange": interchange,
        "algeco-strip-mine": strip_mine,
        "algeco-tile": tiling,
        "algeco-fuse-loops": fusion,
        "algeco-generalize": generalize,
        "algeco-fuse": fuse_generic,
        "algeco-bufferize": bufferize,
        "algeco-lower-to-loops": lower_to_loops,
        "algeco-to-linalg": to_linalg,
        "algeco-fold-constants": fold_constants,
        "algeco-fuse-copies": fuse_copies,
        "algeco-layout": layout,
        "algeco-vectorize": vectorize,
    }


def get_all_passes() -> dict[str, Callable[[], type[ModulePass]]]:
    """All passes known to algeco: upstream xDSL passes plus our own."""
    return {**get_xdsl_passes(), **_algeco_passes()}
