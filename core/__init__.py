"""visionforge core: project-agnostic building blocks shared by every demo in ``projects/``.

Modules are imported lazily by the projects that need them, so importing ``core`` (or the
pure-logic modules such as ``core.counting``) never pulls in a deep-learning framework.
"""

__version__ = "0.1.0"
