"""Local time for run IDs, metadata and serial logs.

AGENTS.md: timestamps are ISO-8601 with a UTC offset in America/New_York, and the
offset comes from the zone name, never hard-coded.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

LOCAL_ZONE = ZoneInfo("America/New_York")


def local_now() -> datetime:
    """The current time in the project's zone, with its UTC offset."""
    return datetime.now(LOCAL_ZONE)
