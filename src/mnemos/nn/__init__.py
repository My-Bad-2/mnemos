"""
Copyright [2026] [Yash Verma]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations

from mnemos.nn.blocks import (
    FastWeightBlock,
    FastWeightCache,
    FastWeightMixer,
    WindowAttentionBlock,
)
from mnemos.nn.layers import (
    ByteEmbedding,
    Linear,
    NGramCache,
    SwiGLU,
    build_utf8_role_lut,
    utf8_roles,
)

MnemosByteEmbedding = ByteEmbedding

__all__ = [
    "ByteEmbedding",
    "FastWeightBlock",
    "FastWeightCache",
    "FastWeightMixer",
    "Linear",
    "MnemosByteEmbedding",
    "NGramCache",
    "SwiGLU",
    "WindowAttentionBlock",
    "build_utf8_role_lut",
    "utf8_roles",
]
