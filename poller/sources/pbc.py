"""Peninsula Bible Church: SeriesEngine podcast feed.

PBC organizes its CDN audio by service type; the main Sunday sermon is exactly
an item whose audio is served from the ``Main_Service`` segment and whose
publication day is Sunday.

Two enrichments this adapter does that no other church needs:

- The feed carries no per-episode speaker (it names the church as author, not
  the preacher). ``pbc.org/sermons`` does, in its card markup, keyed by the
  same ``enmse_mid`` the feed uses in its item links — scraped here as a
  best-effort fallback that never blocks discovery if it fails.
- The feed's own ``pubDate`` is a constant nominal value, not the true publish
  time — a placeholder, not real data. The same sermons-page card also shows a
  human-readable air date immediately before its title, keyed by the same
  ``enmse_mid`` — a far more reliable signal than the audio enclosure's CDN
  ``Last-Modified`` header, which a re-encode or cache-bust can rewrite long
  after the sermon actually aired (issue #73). ``resolve_feed_published_at`` prefers
  that scraped date and falls back to the CDN header only for a guid that has
  scrolled off the page's limited recent window by the time it's first seen.

Both pbc.org fetches send the project's own ``DEFAULT_USER_AGENT``: the site
served the feed and sermons page to it identically to a browser agent when
checked (October 2026), so there is no reason to disguise the poller.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import urllib.parse
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import feedparser

from poller.net import FeedFetchError, fetch_feed, http_head_last_modified
from poller.sources.base import ExcludedItem, PollResult, SermonItem, SourceAdapter
from poller.sources.common import SUNDAY, entry_audio_url, entry_has_identity, excluded_entry, parse_pubdate

logger = logging.getLogger("poller")

_MAIN_SERVICE_SEGMENT = "/Main_Service/"
# PBC's audio bucket, by its path-style S3 address and by its public one. The bucket
# refuses anonymous reads at the first (403), but the feed still lists some items there.
_S3_AUDIO_PREFIX = "https://s3.us-west-2.amazonaws.com/cdn.pbc.org/"
_CDN_AUDIO_PREFIX = "https://cdn.pbc.org/"
_TITLE_SERIES_SEP = " - "
_DEFAULT_SERMONS_URL = "https://pbc.org/sermons/"

# The feed's own <link> does not resolve to the episode on pbc.org's current
# site (it 404s through to the homepage); the sermons page's own card links use
# this query shape against /sermons instead, and that shape does land on the
# specific episode.
_EPISODE_URL_TEMPLATE = "https://pbc.org/sermons?enmse=1&enmse_am=1&enmse_mid={mid}"

# Reads the SeriesEngine "card" markup on pbc.org/sermons for the per-episode
# speaker and air date the feed itself omits, keyed by the same enmse_mid the
# feed uses.
_SERMONS_PAGE_CARD_RE = re.compile(
    r"<h6>(?P<date>[^<]*)</h6>\s*"
    r"<h5>(?P<title>[^<]*)</h5>\s*"
    r'<p class="enmse-speaker-name">(?P<speaker>[^<]*)</p>.*?'
    r"enmse_mid=(?P<mid>\d+)",
    re.DOTALL,
)
_SERMONS_PAGE_DATE_FORMAT = "%B %d, %Y"


def _mid_from_url(url: str) -> str | None:
    values = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("enmse_mid")
    return values[0] if values else None


def parse_sermons_page_speakers(content: bytes) -> dict[str, str]:
    """Map each ``enmse_mid`` on the PBC sermons page to its speaker name."""
    text = content.decode("utf-8", errors="replace")
    return {
        match.group("mid"): match.group("speaker").strip() for match in _SERMONS_PAGE_CARD_RE.finditer(text)
    }


def parse_sermons_page_dates(content: bytes) -> dict[str, datetime]:
    """Map each ``enmse_mid`` on the PBC sermons page to its card's air date.

    The card's ``<h6>`` is a bare date with no time of day, so each value is
    midnight UTC on that date. A card whose date doesn't parse is omitted
    rather than raising — this is enrichment, never load-bearing for discovery.
    """
    text = content.decode("utf-8", errors="replace")
    dates: dict[str, datetime] = {}
    for match in _SERMONS_PAGE_CARD_RE.finditer(text):
        try:
            parsed = datetime.strptime(match.group("date").strip(), _SERMONS_PAGE_DATE_FORMAT).replace(
                tzinfo=UTC
            )
        except ValueError:
            continue
        dates[match.group("mid")] = parsed
    return dates


def _split_title(raw_title: str) -> tuple[str, str | None]:
    """Split a ``"{title} - {series}"`` feed title (e.g. "Hear and Do - Luke")."""
    title, sep, series = raw_title.rpartition(_TITLE_SERIES_SEP)
    if not sep:
        return raw_title, None
    return title, series


def episode_url_from_link(raw_link: str) -> str:
    """The episode link to publish: the feed's ``enmse_mid`` rebuilt against ``/sermons``."""
    mid = _mid_from_url(raw_link)
    return _EPISODE_URL_TEMPLATE.format(mid=mid) if mid is not None else raw_link


def canonical_audio_url(url: str) -> str:
    """``url`` at PBC's public audio host, when it names the same object by its S3 address."""
    if url.startswith(_S3_AUDIO_PREFIX):
        return _CDN_AUDIO_PREFIX + url.removeprefix(_S3_AUDIO_PREFIX)
    return url


def _entry_to_item(entry: Any) -> tuple[SermonItem, int, str | None]:
    """Convert a feedparser entry into ``(item, weekday, mid)``."""
    raw_title = (entry.get("title") or "").strip()
    title, series = _split_title(raw_title)
    preached_on, weekday = parse_pubdate(entry.get("published"))
    episode_url = episode_url_from_link(entry.get("link", ""))
    item = SermonItem(
        guid=entry.get("id", ""),
        title=title,
        raw_title=raw_title,
        series=series,
        speaker=None,  # filled in from the sermons-page scrape below, if found
        preached_on=preached_on,
        feed_published_at=None,  # PBC's own pubDate is a placeholder; see module docstring
        episode_url=episode_url,
        audio_url=canonical_audio_url(entry_audio_url(entry)),
        blurb=(entry.get("summary") or "").strip(),
    )
    return item, weekday, _mid_from_url(episode_url)


def _parse(content: bytes) -> tuple[list[tuple[SermonItem, int, str | None]], list[ExcludedItem]]:
    parsed = feedparser.parse(content)
    items: list[tuple[SermonItem, int, str | None]] = []
    skipped: list[ExcludedItem] = []
    for entry in parsed.entries:
        if not entry_has_identity(entry):
            skipped.append(excluded_entry(entry))
            continue
        items.append(_entry_to_item(entry))
    return items, skipped


def is_main_sunday_sermon(audio_url: str, weekday: int) -> bool:
    """Whether an item is PBC's main Sunday sermon: ``Main_Service`` audio + Sunday."""
    return _MAIN_SERVICE_SEGMENT in audio_url and weekday == SUNDAY


class PbcAdapter(SourceAdapter):
    """Ingest Peninsula Bible Church sermons from the SeriesEngine feed."""

    source = "pbc"
    # Measured: 44–92 h after Sunday 00:00 UTC (June–October 2026).
    publish_grace = timedelta(hours=120)

    def __init__(
        self,
        *,
        url: str,
        sermons_url: str = _DEFAULT_SERMONS_URL,
        fetch_last_modified: Callable[[str], datetime | None] = http_head_last_modified,
    ) -> None:
        super().__init__(url=url)
        self._sermons_url = sermons_url
        self._fetch_last_modified = fetch_last_modified
        # Populated by poll()'s single sermons-page fetch; resolve_feed_published_at
        # reads it for the new items poll() just discovered rather than
        # re-fetching the page itself.
        self._page_dates: dict[str, datetime] = {}

    def _fetch_sermons_page(self) -> tuple[dict[str, str], dict[str, datetime]]:
        """Best-effort mid-to-speaker and mid-to-date mappings; never blocks discovery on failure."""
        try:
            content = fetch_feed(self._sermons_url)
        except FeedFetchError as exc:
            logger.warning(
                "pbc: sermons page %s unavailable, polling without speakers or air dates: %s",
                self._sermons_url,
                exc,
            )
            return {}, {}
        return parse_sermons_page_speakers(content), parse_sermons_page_dates(content)

    def resolve_feed_published_at(self, item: SermonItem) -> datetime | None:
        """The real publish instant for a newly-discovered item.

        Prefers the sermons page's own air date (module docstring) — set by the
        most recent ``poll()`` call, whose single page fetch this reuses rather
        than re-fetching per item. Falls back to the CDN audio enclosure's
        ``Last-Modified`` header for a guid the page's limited recent window no
        longer lists; that fallback HEAD is worth its cost only the first time a
        guid is seen, which is exactly when the runner calls this.
        """
        mid = _mid_from_url(item.episode_url)
        page_date = self._page_dates.get(mid) if mid is not None else None
        if page_date is not None:
            return page_date
        return self._fetch_last_modified(item.audio_url)

    def poll(self) -> PollResult:
        try:
            content = fetch_feed(self.url)
        except FeedFetchError:
            return PollResult(deferred=True)

        triples, id_less = _parse(content)
        included: list[SermonItem] = []
        excluded = id_less
        for item, weekday, _mid in triples:
            if is_main_sunday_sermon(item.audio_url, weekday):
                included.append(item)
            else:
                # feed_published_at is None here (module docstring); preached_on is the pubDate's day.
                published_on = date.fromisoformat(item.preached_on) if item.preached_on else None
                excluded.append(ExcludedItem(raw_title=item.raw_title, published_on=published_on))

        speakers, self._page_dates = self._fetch_sermons_page()
        enriched: list[SermonItem] = []
        for item in included:
            mid = _mid_from_url(item.episode_url)
            speaker = speakers.get(mid) if mid is not None else None
            enriched.append(dataclasses.replace(item, speaker=speaker))

        return PollResult(items=enriched, excluded=excluded)
