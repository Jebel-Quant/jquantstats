# SPDX-License-Identifier: MIT
"""Type aliases for narwhals-compatible input frames."""

import narwhals.typing as nw_typing

type NativeFrame = nw_typing.IntoDataFrame
type NativeFrameOrScalar = nw_typing.IntoDataFrame | float
