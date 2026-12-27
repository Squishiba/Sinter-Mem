# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim re-exporting pure-stdlib ``sinter_hook``."""

from sinter_hook import (
    build_parser,
    handle_antigravity_hook,
    handle_claude_code_hook,
    main,
)

__all__ = [
    "build_parser",
    "handle_antigravity_hook",
    "handle_claude_code_hook",
    "main",
]
