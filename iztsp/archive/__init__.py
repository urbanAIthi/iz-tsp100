# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The simulation logger's format ("archive"), from which the release was built.

`convert` built the release from the logger's output, `reconstruct` rebuilds the logger's tables from the release and
compares them (the check of every converted episode and of replays), `checkpoints` made the released policy files from
the training checkpoints, and `columns` describes every released column (the source of LAYOUT.md).
"""
