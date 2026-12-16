"""This module exposes the version of ONTraC as ``__version__``.

The version is not written by hand. setuptools-scm calculates it from git tags when the package is built or
installed, and writes it to the generated ``_version.py`` next to this file. The format follows PEP 440:

- A tagged commit gets the tag's version, without any ``v`` prefix: tag ``v2.2.0`` gives ``2.2.0``.
- An untagged commit gets ``<next version>.devN+g<commit hash>``, where ``N`` counts commits since the last tag,
  for example ``2.2.1.dev3+g36d5f0d35``.
- A build from a tree with uncommitted changes also gets ``.d<YYYYMMDD>`` (UTC date) at the end.

To release, tag the commit (for example ``git tag v2.2.0``) and build from it.
"""

try:
    from ._version import __version__
except ImportError:
    # Only reached when the source tree is imported without being built or installed, so no version was generated.
    __version__ = "0.0.0+unknown"
