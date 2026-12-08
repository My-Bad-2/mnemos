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

from enum import IntEnum, StrEnum


class SpecialByte(IntEnum):
    """Control symbols appended after the 256 raw UTF-8 byte values (vocab = 260)."""

    BOS = 256
    EOS = 257
    PAD = 258
    SILENT = 259


class UTF8Role(IntEnum):
    """7 exact UTF-8 byte roles."""

    ASCII = 0
    CONTINUATION = 1
    LEAD_2 = 2
    LEAD_3 = 3
    LEAD_4 = 4
    INVALID = 5
    CONTROL = 6


class SourceTag(IntEnum):
    """8 runtime-enforced per-byte provenance tags."""

    DOCUMENT = 0
    USER = 1
    TOOL = 2
    VERIFIED = 3
    TEACHER = 4
    OWN_OUTPUT = 5
    UNKNOWN = 6
    IMAGINED = 7


class ModeFlag(IntEnum):
    """Runtime factual vs. creative mode flag."""

    FACTUAL = 0
    CREATIVE = 1


class DataBucket(StrEnum):
    """Latin-script corpus buckets for MNEMOS training and held-out evaluation."""

    ENGLISH = "english"
    CODE = "code"
    MATH = "math"
    FRENCH = "french"
    GERMAN = "german"


class LicenseClass(StrEnum):
    """Permitted open-licensed / public-domain classes (NC/ND/proprietary structurally excluded)."""

    PUBLIC_DOMAIN = "public_domain"
    PERMISSIVE = "permissive"
    CC_BY = "cc_by"
    CC_BY_SA = "cc_by_sa"


VOCAB_SIZE: int = 260
NUM_UTF8_ROLES: int = len(UTF8Role)
NUM_SOURCE_TAGS: int = len(SourceTag)
NUM_MODES: int = len(ModeFlag)


def source_loss_weights(mode: ModeFlag | int) -> tuple[float, ...]:
    """Return per-SourceTag loss weights (1.0 trusted, 0.0 own_output/unknown, mode-gated imagined)."""
    resolved = ModeFlag(mode)
    imagined_w = 1.0 if resolved is ModeFlag.CREATIVE else 0.0
    weights = {
        SourceTag.DOCUMENT: 1.0,
        SourceTag.USER: 1.0,
        SourceTag.TOOL: 1.0,
        SourceTag.VERIFIED: 1.0,
        SourceTag.TEACHER: 1.0,
        SourceTag.OWN_OUTPUT: 0.0,
        SourceTag.UNKNOWN: 0.0,
        SourceTag.IMAGINED: imagined_w,
    }
    return tuple(weights[tag] for tag in SourceTag)
