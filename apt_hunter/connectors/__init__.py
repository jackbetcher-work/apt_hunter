"""Email and Calendar connectors (Google Gmail + Calendar OAuth2)."""

from .base import CalendarConnector, CalendarEvent, EmailConnector, EmailMessage, TimeSlot, write_ics
from .google_oauth import GoogleCalendarConnector, GoogleGmailConnector, GoogleOAuthClient

__all__ = [
    "CalendarConnector",
    "CalendarEvent",
    "EmailConnector",
    "EmailMessage",
    "GoogleCalendarConnector",
    "GoogleGmailConnector",
    "GoogleOAuthClient",
    "TimeSlot",
    "write_ics",
]
