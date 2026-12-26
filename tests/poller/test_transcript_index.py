"""`transcripts/index.json`: each transcript's metadata for the web corpus (spec 0010).

A pure projection of every church's done records. Web loads each ``path`` as written
and fails its build on a malformed file, so these pin the shape exactly.
"""

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from poller import config, store, transcribe, transcript_index
from poller.sources.base import SermonItem

_TABLE = (
    '{"menlo": {"rss": "https://feed.podbean.com/menlochurchvideo/feed.xml",'
    ' "pipeline": {"enabled": true}, "ingest": {"enabled": true}},'
    ' "hillside": {"rss": "https://podcasts.subsplash.com/82xq2z3/podcast.rss",'
    ' "pipeline": {"enabled": false}, "ingest": {"enabled": false}}}'
)

_CONTRACT_KEYS = {
    "guid",
    "source",
    "preached_on",
    "title",
    "speaker",
    "series",
    "episode_url",
    "blurb",
    "path",
    "sha256",
    "audio_url",
}

# A realistic ledger ``transcript_hash``: a 64-hex sha256 digest.
_TRANSCRIPT_HASH = "2ce57804e7c3a2b5d1f0c9e8b7a6f5e4d3c2b1a09f8e7d6c5b4a39281706f5e4"

# A copy of Content's schema/ (ADR-0029). The push validates against Content's own;
# this one catches a mismatch before merge. Refresh it when Content's schema changes.
_SCHEMA_COPY = Path(__file__).resolve().parents[1] / "fixtures" / "content_schema"


@pytest.fixture(autouse=True)
def churches_env(church_table, tmp_path, monkeypatch):
    church_table(_TABLE)
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)


def _record(guid: str, *, preached_on: str = "2026-09-27", **overrides: str | None) -> dict:
    fields: dict = {
        "title": "The Purity of Reality",
        "raw_title": "The Purity of Reality | Repentance For the Rest Of Us | Mark Swarner",
        "series": "Repentance For the Rest Of Us",
        "speaker": "Mark Swarner",
        "episode_url": "https://menlochurchvideo.podbean.com/e/the-purity-of-reality/",
        "blurb": "Text Our Team (650) 600-0402",
        **overrides,
    }
    item = SermonItem(
        guid=guid,
        preached_on=preached_on,
        feed_published_at=None,
        audio_url="https://mcdn.podbean.com/mf/web/abc/2026-09-27_SermonPodcastAudio.mp3",
        **fields,
    )
    return store.item_to_record(
        item, first_seen_at="2026-09-27T20:12:24+00:00", feed_published_at="2026-09-27T13:08:11-07:00"
    )


def _transcribed(record: dict, content_path: str, *, adopted: bool = False) -> dict:
    store.mark_transcribed(
        record,
        content_path=content_path,
        transcript_hash=_TRANSCRIPT_HASH,
        transcribed_at="2026-09-27T21:34:56+00:00",
        profile=None if adopted else {"model": "large-v3", "domain_prompt": False},
        adopted=adopted,
        transcribed_audio_url=None if adopted else record["audio_url"],
    )
    return record


def _guids(payload: dict) -> list[str]:
    return [entry["guid"] for entry in payload["transcripts"]]


def test_a_transcribed_sermon_is_indexed_with_its_metadata_and_content_path():
    path = "transcripts/menlo/2026-09-27_the-purity-of-reality_menlochurchvideo.podbean.com_3a5d9a10.txt"
    record = _transcribed(_record("menlochurchvideo.podbean.com/3a5d9a10"), path)
    store.save("menlo", {record["guid"]: record})

    payload = transcript_index.build_index(config.load_churches())

    assert payload == {
        "transcripts": [
            {
                "guid": "menlochurchvideo.podbean.com/3a5d9a10",
                "source": "menlo",
                "preached_on": "2026-09-27",
                "title": "The Purity of Reality",
                "speaker": "Mark Swarner",
                "series": "Repentance For the Rest Of Us",
                "episode_url": "https://menlochurchvideo.podbean.com/e/the-purity-of-reality/",
                "blurb": "Text Our Team (650) 600-0402",
                "path": path,
                "sha256": _TRANSCRIPT_HASH,
                "audio_url": "https://mcdn.podbean.com/mf/web/abc/2026-09-27_SermonPodcastAudio.mp3",
            }
        ]
    }


def test_each_entry_names_the_enclosure_its_text_came_from_not_the_feeds_current_one():
    """A re-posted item's text is still the old audio's until it is re-transcribed, and a
    consumer can only tell by comparing this with the feed (ADR-0031)."""
    old_audio = (
        "https://s3.us-west-2.amazonaws.com/cdn.pbc.org/Main_Service/2026/11/15/Sermon+Audio+2026-11-08.mp3"
    )
    record = _transcribed(_record("menlochurchvideo.podbean.com/reposted"), "transcripts/menlo/reposted.txt")
    record["transcribed_audio_url"] = old_audio
    record["audio_url"] = old_audio.replace("2026-11-08", "2026-11-15")
    adopted = _transcribed(
        _record("menlochurchvideo.podbean.com/adopted"), "transcripts/menlo/adopted.txt", adopted=True
    )
    store.save("menlo", {r["guid"]: r for r in (record, adopted)})

    entries = {e["guid"]: e for e in transcript_index.build_index(config.load_churches())["transcripts"]}

    assert entries["menlochurchvideo.podbean.com/reposted"]["audio_url"] == old_audio
    assert entries["menlochurchvideo.podbean.com/adopted"]["audio_url"] is None


def test_only_done_records_are_indexed():
    done = _transcribed(_record("menlochurchvideo.podbean.com/done"), "transcripts/menlo/done.txt")
    adopted = _transcribed(
        _record("menlochurchvideo.podbean.com/adopted"), "transcripts/menlo/adopted.txt", adopted=True
    )
    pending = _record("menlochurchvideo.podbean.com/pending")
    download_failed = _record("menlochurchvideo.podbean.com/no-download")
    store.mark_download_failed(download_failed)
    failed = _record("menlochurchvideo.podbean.com/failed")
    store.mark_transcription_failed(failed, error=store.EMPTY_TRANSCRIPT_ERROR)
    store.save("menlo", {r["guid"]: r for r in (done, adopted, pending, download_failed, failed)})

    payload = transcript_index.build_index(config.load_churches())

    assert sorted(_guids(payload)) == [
        "menlochurchvideo.podbean.com/adopted",
        "menlochurchvideo.podbean.com/done",
    ]


def test_a_church_with_ingest_disabled_still_has_its_transcripts_indexed():
    """Content keeps a disabled church's transcripts, so the index must still name them."""
    record = _transcribed(_record("hillside:e7dc32"), "transcripts/hillside/2026-09-13_x_hillside_e7dc32.txt")
    store.save("hillside", {record["guid"]: record})

    payload = transcript_index.build_index(config.load_churches())

    assert [(e["source"], e["path"]) for e in payload["transcripts"]] == [
        ("hillside", "transcripts/hillside/2026-09-13_x_hillside_e7dc32.txt")
    ]


def test_absent_metadata_is_null_never_a_missing_key():
    """PBC titles and most gracepres speakers are absent; Web needs the key regardless."""
    record = _transcribed(
        _record(
            "https://pbc.org?enmse_mid=4696",
            title=None,
            speaker=None,
            series=None,
            episode_url=None,
            blurb=None,
        ),
        "transcripts/menlo/2026-10-04_untitled_https_pbc.org_enmse_mid_4696.txt",
    )
    del record["series"]  # a record saved before the field existed
    store.save("menlo", {record["guid"]: record})

    [entry] = transcript_index.build_index(config.load_churches())["transcripts"]

    assert set(entry) == _CONTRACT_KEYS
    assert {k: entry[k] for k in ("title", "speaker", "series", "episode_url", "blurb")} == {
        "title": None,
        "speaker": None,
        "series": None,
        "episode_url": None,
        "blurb": None,
    }


def test_nothing_but_the_contract_crosses_into_content():
    """Metadata only (ADR-0004): the model, profile and ledger bookkeeping stay out.

    The transcript's own hash is the one ledger hash that crosses, as ``sha256``.
    """
    record = _transcribed(_record("menlochurchvideo.podbean.com/3a5d9a10"), "transcripts/menlo/x.txt")
    store.save("menlo", {record["guid"]: record})

    payload = transcript_index.build_index(config.load_churches())

    assert set(payload) == {"transcripts"}
    assert set(payload["transcripts"][0]) == _CONTRACT_KEYS


def test_sha256_is_the_hash_of_the_transcript_bytes_at_path():
    """Pipeline's ``transcript_sha256`` is sha256 over the same UTF-8 bytes; equality is the join."""
    text = "Grace and peace to you. Today we're in Mark 1 — “Repent and believe.”"
    record = _record("menlochurchvideo.podbean.com/3a5d9a10")
    store.mark_transcribed(
        record,
        content_path="transcripts/menlo/x.txt",
        transcript_hash=transcribe.transcript_hash(text),
        transcribed_at="2026-09-27T21:34:56+00:00",
        profile={"model": "large-v3", "domain_prompt": False},
        transcribed_audio_url=None,
        adopted=False,
    )
    store.save("menlo", {record["guid"]: record})

    [entry] = transcript_index.build_index(config.load_churches())["transcripts"]

    assert entry["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_a_done_record_without_a_hash_publishes_null_sha256():
    """A missing value is null, never a missing key (spec 0010)."""
    record = _transcribed(_record("menlochurchvideo.podbean.com/3a5d9a10"), "transcripts/menlo/x.txt")
    del record["transcript_hash"]
    store.save("menlo", {record["guid"]: record})

    [entry] = transcript_index.build_index(config.load_churches())["transcripts"]

    assert entry["sha256"] is None


def test_a_done_record_without_a_content_path_refuses_to_render():
    """Web loads every path as written; an index naming no file must never be published."""
    record = _transcribed(_record("menlochurchvideo.podbean.com/broken"), "transcripts/menlo/broken.txt")
    del record["content_path"]
    store.save("menlo", {record["guid"]: record})

    with pytest.raises(KeyError):
        transcript_index.build_index(config.load_churches())


def test_records_follow_church_table_order_then_ledger_order():
    menlo = [
        _transcribed(_record(f"menlochurchvideo.podbean.com/{n}"), f"transcripts/menlo/{n}.txt")
        for n in ("b", "a")
    ]
    hillside = _transcribed(_record("hillside:e7dc32"), "transcripts/hillside/e7dc32.txt")
    store.save("hillside", {hillside["guid"]: hillside})
    store.save("menlo", {r["guid"]: r for r in menlo})
    ledger_order = list(store.load("menlo"))

    payload = transcript_index.build_index(config.load_churches())

    assert _guids(payload) == [*ledger_order, "hillside:e7dc32"]


def test_an_unchanged_ledger_renders_byte_identical_index():
    """No timestamp: a tick that changed nothing must render the same bytes, so the push no-ops."""
    record = _transcribed(_record("menlochurchvideo.podbean.com/3a5d9a10"), "transcripts/menlo/x.txt")
    store.save("menlo", {record["guid"]: record})

    first = transcript_index.render_index(config.load_churches())
    second = transcript_index.render_index(config.load_churches())

    assert first == second
    assert json.loads(first)["transcripts"][0]["path"] == "transcripts/menlo/x.txt"
    assert first.endswith("\n")


def test_an_empty_ledger_renders_an_empty_list_not_a_missing_file():
    assert json.loads(transcript_index.render_index(config.load_churches())) == {"transcripts": []}


def test_the_index_fits_contents_schema():
    """Content refuses an index its schema rejects (ADR-0029); catch it here first."""
    done = _transcribed(_record("menlochurchvideo.podbean.com/done"), "transcripts/menlo/done.txt")
    bare = _transcribed(
        _record("https://pbc.org?enmse_mid=4696", title=None, speaker=None, episode_url=None, blurb=None),
        "transcripts/pbc/untitled.txt",
    )
    del bare["transcript_hash"]
    store.save("menlo", {r["guid"]: r for r in (done, bare)})
    schema = json.loads((_SCHEMA_COPY / "transcripts-index.schema.json").read_text())

    Draft202012Validator(schema).validate(json.loads(transcript_index.render_index(config.load_churches())))
