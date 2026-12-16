# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The released dataset: download and verify it (`download`, `verify`), read it (`load`), its storage format (`schema`).

from iztsp.dataset import Dataset
"""

from .load import Dataset

__all__ = ["Dataset"]
