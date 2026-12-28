"""Only the host can turn domain records into runnable tasks."""

from dataclasses import dataclass
from typing import Protocol

from .errors import UnsupportedDomainError


class DomainCodec[T](Protocol):
    def encode(self, task: T | None) -> dict | None: ...
    def decode(self, payload: dict | None) -> T | None: ...
    def replay(self, current: T | None, previous: T | None) -> T | None: ...


@dataclass(frozen=True, slots=True)
class UnsupportedTask:
    sequence: int
    event_type: str
    payload: dict


class NeutralCodec:
    """An unconfigured reader can inspect opaque records but cannot run or write them."""

    def encode(self, task: None) -> None:
        if task is not None:
            raise UnsupportedDomainError("A domain codec is required to write tasks")

    def decode(self, payload: dict | None) -> None:
        if payload is not None:
            raise UnsupportedDomainError("Unsupported task payload: open with its domain codec")

    def replay(self, current: None, previous: None) -> None:
        if current is not None or previous is not None:
            raise UnsupportedDomainError("A domain codec is required to replay tasks")
