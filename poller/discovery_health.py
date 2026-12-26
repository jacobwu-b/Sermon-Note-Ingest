"""Outcome-level checks: a missed Sunday, a failing feed, or a failing audio download (ADR-0025).

Discovery fails in ways that each look like "no new sermon this week" — a feed that defers
every run, one that parses to nothing, a classifier that rejects the real sermon. Rather than
guard each cause, this asserts the outcome: every church has a sermon for every Sunday its
publish grace has passed, its feed is healthy, and no sermon it lists is stuck behind audio
that won't download. Each incident alerts once; the state that
remembers which incidents have already alerted is a plain dict that ``poller.store`` persists.

Everything here is pure: the runner gathers the inputs and does the sending and saving.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from poller import store
from poller.sources.base import ExcludedItem
from poller.sources.common import sunday_on_or_before

# Not measured: deferrals are only logged, so there is no history to size this from.
FEED_FAILING_AFTER = timedelta(hours=6)
# transcribe.yml retries about every 15 minutes, so this is many failed attempts, not one.
DOWNLOAD_FAILING_AFTER = timedelta(hours=6)

MISSING_SUNDAY = "missing_sunday"
FEED_FAILING = "feed_failing"
DOWNLOAD_FAILING = "download_failing"

State = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class FailedDownload:
    """A sermon still waiting on audio whose last download attempt failed."""

    guid: str
    title: str | None
    audio_url: str | None


@dataclass(frozen=True)
class ChurchStatus:
    """What one tick knows about one church.

    ``feed_healthy`` is ``None`` when the church wasn't polled to completion this tick, which
    leaves its feed state untouched. ``excluded`` is what this tick's poll excluded.
    """

    name: str
    publish_grace: timedelta
    newest_preached_on: date | None
    feed_healthy: bool | None
    snoozed_until: date | None = None
    excluded: tuple[ExcludedItem, ...] = ()
    failed_downloads: tuple[FailedDownload, ...] = ()


@dataclass(frozen=True)
class Alert:
    church: str
    kind: str
    subject: str
    lines: tuple[str, ...]
    sunday: date | None = None
    guids: tuple[str, ...] = ()


def latest_due_sunday(now: datetime, publish_grace: timedelta) -> date:
    """The latest Sunday ``S`` with ``S`` 00:00 UTC + ``publish_grace`` at or before ``now``."""
    return sunday_on_or_before((now - publish_grace).date())


def newest_preached_on(records: Mapping[str, Mapping[str, Any]], *, on_or_before: date) -> date | None:
    """The latest Sunday ``preached_on`` no later than ``on_or_before``, or ``None`` if none.

    A date after today can only be a typo, and counting it would cover every Sunday up to it.
    A midweek service (Christmas, Good Friday) is no evidence the Sunday before it was found.
    """
    newest = None
    for record in records.values():
        try:
            when = date.fromisoformat(record.get("preached_on") or "")
        except ValueError:
            continue
        if when > on_or_before or when != sunday_on_or_before(when):
            continue
        if newest is None or when > newest:
            newest = when
    return newest


def failed_downloads(records: Mapping[str, Mapping[str, Any]]) -> tuple[FailedDownload, ...]:
    """The records still pending transcription because their audio would not download."""
    return tuple(
        FailedDownload(guid, record.get("title"), record.get("audio_url"))
        for guid, record in records.items()
        if record.get("transcription_status") is None
        and record.get("transcription_last_error") == store.DOWNLOAD_ERROR
    )


def evaluate(statuses: Iterable[ChurchStatus], state: State, *, now: datetime) -> tuple[list[Alert], State]:
    """The alerts due this tick, and the next state with none of them marked sent yet.

    The caller marks each alert with :func:`mark_alerted` only once it is delivered, so an
    undelivered alert is raised again on the next tick.
    """
    next_state = {church: dict(entry) for church, entry in state.items()}
    alerts: list[Alert] = []
    for status in statuses:
        entry = next_state.get(status.name, {})
        alert = _missing_sunday(status, entry, now)
        if alert is not None:
            alerts.append(alert)

        if status.feed_healthy is True:
            entry.pop("failing_since", None)
            entry.pop("failing_alerted", None)
        elif status.feed_healthy is False:
            since = entry.setdefault("failing_since", now.isoformat())
            if not entry.get("failing_alerted") and now - datetime.fromisoformat(since) >= FEED_FAILING_AFTER:
                alerts.append(
                    Alert(
                        church=status.name,
                        kind=FEED_FAILING,
                        subject=f"Discovery: {status.name} feed failing since {since}",
                        lines=(
                            (
                                f"{status.name}: every poll since {since} has found the feed unreachable "
                                "or parsed it to no entries."
                            ),
                        ),
                    )
                )

        alert = _download_failing(status, entry, now)
        if alert is not None:
            alerts.append(alert)

        if entry:
            next_state[status.name] = entry
        else:
            next_state.pop(status.name, None)
    return alerts, next_state


def _missing_sunday(status: ChurchStatus, entry: Mapping[str, Any], now: datetime) -> Alert | None:
    # A church with no dated sermon yet has nothing to compare; an empty feed is the
    # feed-failing check's to catch.
    if status.newest_preached_on is None:
        return None
    sunday = latest_due_sunday(now, status.publish_grace)
    if status.newest_preached_on >= sunday:
        return None
    if status.snoozed_until is not None and sunday <= status.snoozed_until:
        return None
    if entry.get("missing_alerted_for") == sunday.isoformat():
        return None
    return Alert(
        church=status.name,
        kind=MISSING_SUNDAY,
        subject=f"Discovery: no sermon from {status.name} for Sunday {sunday.isoformat()}",
        lines=(
            (
                f"{status.name}: the newest ledgered Sunday sermon is {status.newest_preached_on.isoformat()}; "
                f"one for {sunday.isoformat()} was due within {status.publish_grace} of that Sunday."
            ),
            "Check the feed for an item the adapter excluded, or snooze the church in data/alerts/snooze.json.",
            *_excluded_since(status, sunday),
        ),
        sunday=sunday,
    )


def _download_failing(status: ChurchStatus, entry: dict[str, Any], now: datetime) -> Alert | None:
    """Bring ``entry``'s download incidents up to date; one alert for every sermon newly due."""
    known = entry.pop("downloads_failing", {})
    incidents = {
        failed.guid: known.get(failed.guid, {"since": now.isoformat()}) for failed in status.failed_downloads
    }
    if incidents:
        entry["downloads_failing"] = incidents
    due = [
        failed
        for failed in status.failed_downloads
        if not incidents[failed.guid].get("alerted")
        and now - datetime.fromisoformat(incidents[failed.guid]["since"]) >= DOWNLOAD_FAILING_AFTER
    ]
    if not due:
        return None
    noun = "sermon" if len(due) == 1 else "sermons"
    return Alert(
        church=status.name,
        kind=DOWNLOAD_FAILING,
        subject=f"Transcription: audio for {len(due)} {status.name} {noun} won't download",
        lines=(
            *(
                f"{failed.title or '(untitled)'} ({failed.guid}): failing since "
                f"{incidents[failed.guid]['since']}, {failed.audio_url}"
                for failed in due
            ),
            "Each is retried on every transcribe run, and has no transcript until its download succeeds.",
        ),
        guids=tuple(failed.guid for failed in due),
    )


def _excluded_since(status: ChurchStatus, sunday: date) -> list[str]:
    """One line per excluded item dated on or after ``sunday``, the likeliest dropped sermons."""
    # A feed not read this tick says nothing about what it excluded.
    if status.feed_healthy is not True:
        return []
    lines = [
        f"{item.published_on.isoformat()} — {item.raw_title}"
        for item in status.excluded
        if item.published_on is not None and item.published_on >= sunday
    ]
    return lines or [f"The feed has no item excluded with a pubDate on or after {sunday.isoformat()}."]


def mark_alerted(state: State, alert: Alert) -> State:
    """``state`` with ``alert`` recorded as delivered; ``state`` itself is left unchanged."""
    entry = dict(state.get(alert.church, {}))
    if alert.kind == MISSING_SUNDAY and alert.sunday is not None:
        entry["missing_alerted_for"] = alert.sunday.isoformat()
    elif alert.kind == FEED_FAILING:
        entry["failing_alerted"] = True
    elif alert.kind == DOWNLOAD_FAILING:
        entry["downloads_failing"] = {
            guid: {**incident, "alerted": True} if guid in alert.guids else incident
            for guid, incident in entry["downloads_failing"].items()
        }
    return {**state, alert.church: entry}
