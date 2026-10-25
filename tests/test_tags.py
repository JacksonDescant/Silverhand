import pytest

from server.brain.tags import Body, Dropped, Emotion, TagParser, Text, Vocal, parse_all


def stream(chunks: list[str]) -> list:
    parser = TagParser()
    events = []
    for chunk in chunks:
        events += parser.feed(chunk)
    return events + parser.flush()


def merged(events: list) -> list:
    """Merge adjacent Text events so chunked and whole-string parses compare equal."""
    out = []
    for e in events:
        if out and isinstance(e, Text) and isinstance(out[-1], Text):
            out[-1] = Text(out[-1].text + e.text)
        else:
            out.append(e)
    return out


REPLY = "<emotion=wry>Oh, sure. [laugh] Because that went so well last time. <gesture=shrug> <move=walk_to:couch_1>"


def test_full_reply():
    clean, events = parse_all(REPLY)
    assert clean == "Oh, sure. Because that went so well last time."
    assert events == [Emotion("wry"), Vocal("laugh"), Body("gesture", "shrug"), Body("move", "walk_to:couch_1")]


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7])
def test_chunking_never_changes_the_result(size):
    chunks = [REPLY[i : i + size] for i in range(0, len(REPLY), size)]
    assert merged(stream(chunks)) == merged(stream([REPLY]))


def test_spaces_by_a_colon_dont_become_part_of_a_name():
    assert parse_all("Over there <gesture = Point : Window_1 >.")[1] == [Body("gesture", "point:window_1")]
    assert parse_all("<move=sit_on: couch_1>")[1] == [Body("move", "sit_on:couch_1")]


def test_tag_split_across_chunks_is_buffered():
    assert merged(stream(["that's funny [la", "ugh] yeah"])) == [Text("that's funny "), Vocal("laugh"), Text("yeah")]


def test_plain_text_passes_through_while_streaming():
    parser = TagParser()
    assert parser.feed("Hey there") == [Text("Hey there")]


def test_look_and_emotion_values_are_normalized():
    _, events = parse_all('<look = "User"> <emotion: Amused>')
    assert events == [Body("look", "user"), Emotion("amused")]


def test_tone_and_mood_are_emotion_aliases():
    assert parse_all("<tone=wry> Sure. <mood=tired>")[1] == [Emotion("wry"), Emotion("tired")]


def test_unknown_bracket_tag_is_dropped_not_spoken():
    clean, events = parse_all("Yeah [smiles] okay.")
    assert clean == "Yeah okay."
    assert events == [Dropped("[smiles]")]


def test_bracketed_sound_variants_map_to_known_sounds():
    _, events = parse_all("[laughs softly] no [Chuckling] fine [sighs]")
    assert events == [Vocal("laugh"), Vocal("chuckle"), Vocal("sigh")]


def test_asterisk_stage_directions():
    clean, events = parse_all("*sighs* Fine. *rolls eyes* Whatever.")
    assert clean == "Fine. Whatever."
    assert events == [Vocal("sigh"), Dropped("*rolls eyes*")]


def test_dressed_up_sounds_and_sounds_written_as_tags():
    _, events = parse_all("[light chuckle] okay <sigh> fine")
    assert events == [Vocal("chuckle"), Vocal("sigh")]


def test_stage_directions_that_name_her_gestures_become_gestures():
    _, events = parse_all("[shrugs] sure. *shakes her head* no. [nods slowly] yes. [crosses arms] hm. [settle_in] ok.")
    assert events == [Body("gesture", "shrug"), Body("gesture", "shake_head"), Body("gesture", "nod"),
                      Dropped("[crosses arms]"), Dropped("[settle_in]")]


def test_markdown_bold_is_stripped():
    assert parse_all("That is **not** the point.")[0] == "That is not the point."


def test_closing_and_unknown_angle_tags_are_dropped():
    clean, events = parse_all("<emotion=warm>Hey.</emotion> <voice=deep>Hi.")
    assert clean == "Hey. Hi."
    assert events == [Emotion("warm"), Dropped("</emotion>"), Dropped("<voice=deep>")]


def test_less_than_in_normal_speech_is_literal():
    assert parse_all("If x < 5 then sure.")[0] == "If x < 5 then sure."


def test_unclosed_bracket_that_runs_long_is_literal():
    text = "[this is not a tag, just someone rambling on and on for quite a while"
    assert parse_all(text)[0] == text


def test_stream_ending_mid_tag_drops_the_fragment():
    clean, events = parse_all("Okay then [lau")
    assert clean == "Okay then"
    assert events == [Dropped("[lau")]


def test_whitespace_collapses_where_tags_were_removed():
    assert parse_all("  <emotion=tired> Long   day. [sigh]  Anyway.")[0] == "Long day. Anyway."


def test_garbled_angle_bracket_is_literal():
    assert parse_all("<emotion wry=>hmm")[0] == "<emotion wry=>hmm"


def test_a_tag_in_square_brackets_is_still_a_tag():
    clean, events = parse_all("Alright. [move=walk_to:table_2] [gesture=shrug]")
    assert clean == "Alright."
    assert events == [Body("move", "walk_to:table_2"), Body("gesture", "shrug")]
