"""Read-only research dashboard.

**Version 1 cannot change anything.** No mutation routes exist, no Docker socket is
mounted, and the database role it connects with has no write privilege. Search remains
correct and continues if this is stopped, restarted, or never started — which is the
property that makes it safe to deploy alongside a campaign that has been running for
hours on a rented box.

The temptation to add "just a stop button" is the thing this design refuses. Control means
identity, sessions, CSRF, and an attack surface, for a single-user tool whose one
destructive operation — claiming the holdout — must never be one click away.
"""

from .repository import Repository

__all__ = ["Repository"]
