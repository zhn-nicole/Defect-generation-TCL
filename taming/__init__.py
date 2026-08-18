"""Expose the vendored taming-transformers modules alongside local assets."""

from pathlib import Path

_vendor_package = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "taming-transformers"
    / "taming"
)
if _vendor_package.is_dir():
    __path__.append(str(_vendor_package))
