from server.voice.minicpm import CLONE_VOICE, clean_transcript, confidence, speech_prompt


class Tokenizer:
    """MiniCPM-o's chat template, reduced to what speech_prompt relies on."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking, use_tts_template):
        assert not tokenize and add_generation_prompt and enable_thinking is False and use_tts_template
        turns = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>"


class Processor:
    tokenizer = Tokenizer()


def test_speech_prompt_teacher_forces_her_words():
    prompt = speech_prompt(Processor(), "Hey. You made it.", heard="hi")
    assert prompt.startswith(f"<|im_start|>system\n{CLONE_VOICE}<|im_end|>\n<|im_start|>user\nhi<|im_end|>")
    assert prompt.endswith("<|tts_bos|>Hey. You made it.<|tts_eos|>")


def test_speech_prompt_puts_what_she_already_said_before_the_spoken_span():
    prompt = speech_prompt(Processor(), "Sit down.", heard="hey", said_before="Hey. You made it.")
    assert prompt.endswith("</think>\n\nHey. You made it. <|tts_bos|>Sit down.<|tts_eos|>")
    assert prompt.count("<|tts_bos|>") == 1


def test_clean_transcript():
    assert clean_transcript('"What would you name it?"<|tts_eos|>') == "What would you name it?"
    assert clean_transcript("<unk> like that <unk> we should go") == "like that we should go"
    assert clean_transcript("<|tts_eos|>") == ""


def test_clean_transcript_drops_the_asr_scoring_trailer():
    trailer = '|||{"wer": 0.0, "ins": 0, "del": 0, "sub": 0, "ref_len": 3, "hyp_len": 3}'
    assert clean_transcript(f"No, not sir. {trailer}") == "No, not sir."
    assert clean_transcript(f'Are you real? |||{{"wer": 0.0, "ins"') == "Are you real?"  # cut off mid-trailer


def test_confidence_is_the_geometric_mean():
    assert confidence([]) == 0.0
    assert abs(confidence([0.9, 0.9]) - 0.9) < 1e-9
    assert confidence([1.0, 0.25]) == 0.5


def test_a_chunks_length_is_estimated_until_its_last_speech_token(monkeypatch):
    import numpy as np

    from server.voice import minicpm
    from server.voice.token2wav import SAMPLES_PER_TOKEN

    class Codec:  # one piece per 10 tokens, the way windows come out
        def stream(self, tokens, speed):
            said = []
            for token in tokens:
                said.append(token)
                if len(said) % 10 == 0:
                    yield np.zeros(10)
            yield np.zeros(len(said) % 10)

    voice = object.__new__(minicpm.Voice)
    voice._model, voice._stream, voice._sampling = type("M", (), {"tts": None}), Codec(), None
    monkeypatch.setattr(voice, "_embeddings", lambda text, heard, said_before: None, raising=False)
    monkeypatch.setattr(minicpm, "_speech_tokens", lambda tts, embeddings, max_tokens, sampling: iter(range(25)))
    lengths = [spoken.length for spoken in voice.stream("Hey. You made it.")]
    estimate = minicpm.expected_samples("Hey. You made it.")
    assert estimate > 25 * SAMPLES_PER_TOKEN
    assert lengths == [estimate, estimate, 25 * SAMPLES_PER_TOKEN]  # exact once the tokens have run out
