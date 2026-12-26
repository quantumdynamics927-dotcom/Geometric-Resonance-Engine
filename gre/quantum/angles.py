"""Metallic-angle constants.

Metallic angles follow the self-similarity convention used by the golden
and silver constants:

    Delta_n = (pi / n) * (n + 2 - sqrt(n^2 + 4)),   n = 1, 2, 3, ...

so Delta_1 = pi(3 - sqrt(5)) (golden), Delta_2 = pi(2 - sqrt(2)) (silver),
and Delta_3 = pi(5 - sqrt(13))/3 (bronze).  The old bronze formula
``2*pi*(1 - 1/(2 + cbrt(3)))`` evaluated to about 4.458 rad and the
intermediate 2.471 rad constant were both withdrawn; neither follows this
convention.  The bronze mean itself is ``(3 + sqrt(13))/2``.
"""

from __future__ import annotations

import numpy as np

GOLDEN_ANGLE = (3.0 - np.sqrt(5.0)) * np.pi       # ~2.39996 rad
SILVER_ANGLE = np.pi * (2.0 - np.sqrt(2.0))       # ~1.84030 rad
BRONZE_NUMBER = (3.0 + np.sqrt(13.0)) / 2.0       # bronze mean ~3.30278
BRONZE_ANGLE = (np.pi / 3.0) * (5.0 - np.sqrt(13.0))  # ~1.46026 rad
