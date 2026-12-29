"""Restore the standard-library aliases expected by timm 0.3.2/PyTorch 1.x code.

"""
import collections.abc
import sys
import types

legacy = types.ModuleType("torch._six")
legacy.container_abcs = collections.abc
legacy.string_classes = (str, bytes)
legacy.int_classes = (int,)
sys.modules.setdefault("torch._six", legacy)
