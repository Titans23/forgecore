class SessionError(RuntimeError):
    '''Base error for persisted sessions.'''


class SessionWriteUncertainError(SessionError):
    """The log may contain an unconfirmed record. Do not retry this writer."""


class SessionNotFoundError(SessionError):
    '''Raised when a requested session does not exist in this project.'''


class SessionCorruptError(SessionError):
    '''Raised when durable session history is internally inconsistent.'''


class UnsupportedDomainError(SessionError):
    """The supplied codec cannot continue a session with this task payload."""
