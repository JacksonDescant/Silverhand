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
