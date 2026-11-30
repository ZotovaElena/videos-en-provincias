"""Offline tests for Phase 6 candidate checks."""
from vmap import config
from vmap.youtube import match

S = {**config.settings()["youtube"]}


def row(**kw):
    base = {"youtube_id": "abcdefghijk", "title": "Naiara - Kenbo (Videoclip Oficial)", "channel_id": "UC1",
            "channel_title": "Naiara", "published_at": "2024-01-01", "category_id": "10", "duration_s": 200,
            "view_count": 50_000, "made_for_kids": False, "views_snapshot_date": "2026-11-27"}
    return {**base, **kw}


def test_ids_from_urls():
    urls = ["https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ",
            "https://www.youtube.com/watch?feature=x&v=AAAAAAAAAAA", "https://www.youtube.com/shorts/BBBBBBBBBBB",
            "https://www.youtube.com/@naiara", "https://m.youtube.com/watch?v=CCCCCCCCCCC&t=3"]
    assert match.ids_from_urls(urls) == ["dQw4w9WgXcQ", "AAAAAAAAAAA", "CCCCCCCCCCC"]
    assert match.watch_url("dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_check_accepts_small_official_video():
    ok, chan, _ = match.check(row(), "Naiara", "Kenbo", S)
    assert ok and chan                                # no 1 M minimum here


def test_check_rejections():
    assert match.check(row(title="Naiara - Kenbo (Lyric Video)"), "Naiara", "Kenbo", S)[2] == "title_not_music_video"
    assert match.check(row(channel_title="Naiara - Topic"), "Naiara", "Kenbo", S)[2] == "topic_channel"
    assert match.check(row(title="Naiara - Otra canción"), "Naiara", "Kenbo", S)[2] == "song_not_in_title"
    assert match.check(row(title="Kenbo (cover)", channel_title="Fan123"), "Naiara", "Kenbo", S)[0] is False
    assert match.check(row(title="Kenbo", channel_title="Fan123"), "Naiara", "Kenbo", S)[2] == "not_artist_channel"
    # fan or TV channels with the artist in the title are not official
    assert match.check(row(title="THALIA - SUDOR", channel_title="THALIASCHILE"), "Thalía", "Sudor", S)[0] is False
    assert match.check(row(title="Naiara - Kenbo (Eurovision)", channel_title="ESC Stuff"), "Naiara", "Kenbo", S)[0] is False
    # guest artist is not the song
    assert match.check(row(title="Romeo Santos - La Diabla/Mi Santa (Official Video) ft. Tomatito",
                         channel_title="RomeoSantosVEVO"), "Romeo Santos", "Tomatito", S)[2] == "song_not_in_title"


def test_channel_rules():
    assert match.channel_is_artist("Kelis", "KelisVEVO") and match.channel_is_artist("Goldfrapp", "GoldfrappTV")
    assert match.channel_is_artist("Romeo Santos", "RomeoSantosVEVO")
    assert not match.channel_is_artist("Thalía", "THALIASCHILE")
    assert match.check(row(title="Gisela - Kenbo"), "Gisela (cantante)", "Kenbo", S)[0] is False   # channel Naiara
    assert match.check(row(title="Gisela - Kenbo", channel_title="Gisela"), "Gisela (cantante)", "Kenbo", S)[0]
    # collaborator's channel
    ok, chan, _ = match.check(row(title="ROSALÍA & Travis Scott - TKN (Official Video)", channel_title="ROSALÍA"),
                            "Travis Scott", "TKN", S)
    assert ok and not chan


def test_choose_prefers_artist_channel_then_views():
    label = row(youtube_id="L" * 11, title="Naiara - Kenbo", channel_title="Sony Music", view_count=900_000)
    own = row(youtube_id="O" * 11, channel_title="NaiaraVEVO", view_count=100_000)
    best, checked = match.choose([label, own], "Naiara", "Kenbo", S)
    assert best["youtube_id"] == "O" * 11 and len(checked) == 2


def test_slash_live_title_excluded():
    assert match.check(row(title='SCHILLER: "Kenbo" // Live // with Unheilig', channel_title="Naiara"),
                     "Naiara", "Kenbo", S)[2] == "title_live"


def test_live_performance_excluded():
    assert match.check(row(title="Naiara - Kenbo (Official Live Performance Video)"), "Naiara", "Kenbo", S)[2] == "title_live"


def test_vevo_channels_are_official():
    gims = row(title="GIMS - Bella (Clip officiel)", channel_title="MaitreGimsVEVO")
    assert match.check(gims, "Gims", "Bella", S)[0]
    label = row(title="Alaska Y Dinarama - A Quién Le Importa (Videoclip)", channel_title="sarqmusicVEVO",
                category_id="22")
    ok, chan, _ = match.check(label, "Alaska y Dinarama", "¿A quién le importa?", S)
    assert ok and not chan
    # still needs the artist in the title, and a non-VEVO channel keeps the category rule
    assert not match.check(row(title="Bella (Clip officiel)", channel_title="SomeLabelVEVO"), "Gims", "Bella", S)[0]
    assert match.check(row(title="Gisela - Kenbo", channel_title="Gisela", category_id="22"),
                     "Gisela", "Kenbo", S)[2] == "category_22"


def test_remix_and_song_named_like_artist_are_rejected():
    assert match.check(row(title="Iñigo Quintero - Si No Estás (IBARA Remix)", channel_title="Iñigo Quintero"),
                     "Iñigo Quintero", "Si No Estás", S)[2] != ""
    rulo = row(title="Rulo y la Contrabanda - 32 escaleras (Videoclip Oficial)", channel_title="Rulo y La Contrabanda")
    assert match.check(rulo, "Rulo y la Contrabanda", "Rulo", S)[2] == "song_not_in_title"


def test_tv_show_and_directo_are_rejected():
    tv = row(title="Cool With You - NewJeans 뉴진스 [Music Bank] | KBS WORLD TV 240607", channel_title="KBS WORLD TV")
    assert not match.check(tv, "NewJeans", "Cool with You", S)[0]
    live = row(title="CORAL SEGOVIA - NO TE RINDAS (Directo Sala Buho)", channel_title="Coral Segovia")
    assert not match.check(live, "Coral Segovia", "No te rindas", S)[0]
