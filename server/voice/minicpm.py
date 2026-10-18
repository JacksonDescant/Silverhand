"""MiniCPM-o 4.5 as her ears and her voice. Gemma decides every word; MiniCPM never writes any.

openbmb/MiniCPM-o-4_5 (Apache-2.0), converted to MLX by `make models`. Measured on an M5 Pro, 8-bit, 2026-10-16:
- Hearing: one utterance takes ~0.48 s to transcribe. WER 3% on the smoke-test clips; the only miss was
  "kinda" for "kind of".
- Speech, by teacher forcing: Gemma's reply is written into MiniCPM's own assistant turn, between
  <|tts_bos|> and <|tts_eos|>.
  - One forward pass gives the LLM hidden states over those words. The prompt's fixed start (the voice-cloning
    system turn with the reference clip) is read once and kept as a KV cache.
  - MiniCPM's 0.3B speech decoder turns them into speech tokens at ~510 tokens/s (25 tokens per second of audio).
  - StepAudio2 token2wav renders them in the reference voice, streamed in windows as the tokens arrive
    (token2wav.py), so her first sound comes ~0.1 s after the first 23 tokens rather than after the whole chunk.
  - Her replies transcribed back matched Gemma's text word for word (WER 0).
- Listening for sounds: asked separately, it caught every real laugh and cry in the EARS nonverbal recordings and
  the sigh in a smoke-test clip, in ~0.3 s. Screaming and yelling also come back as "laughing", and asking about
  sound and mood in one question got both worse.
- Instructions ("say it amused", "speak slowly") nudged delivery at random, not in the asked direction, so her
  markup isn't passed on.

Everything here runs on the MLX thread. Pinned to mlx-vlm 0.7.2 / mlx-audio 0.5.5 internals; re-check after
upgrading:
- Model: get_input_embeddings, language_model.model with a KVCache, find_tts_bound, build_tts_input_embeddings;
  the loop of tts.generate (_speech_tokens).
- Processor: __call__(text, audios); tokenizer.encode.
- mlx_vlm.generate.dispatch.stream_generate, mlx_vlm.utils.prepare_inputs.
- StepAudio2Token2Wav.prepare_prompt, S3TokenizerV2, and the codec internals listed in token2wav.py.
"""

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from server.voice.token2wav import SAMPLES_PER_TOKEN, StreamingToken2Wav

SAMPLE_RATE = 24000  # token2wav output
HEARING_RATE = 16000  # what the audio encoder and the S3 tokenizer take
TRANSCRIBE = "Please listen to the audio snippet carefully and transcribe the content."  # the model card's ASR prompt
LISTEN = ("Listen to the speaker. Are they laughing, sighing, or crying at any point? "
          "Answer with one word: laughing, sighing, crying, or none.")
SOUNDS = ("laughing", "sighing", "crying")
CLONE_VOICE = (  # mlx-vlm's voice-cloning system prompt; <audio> is the reference clip
    "Clone the voice in the provided audio prompt.\n<audio>\nAs an assistant, you will speak using this voice style."
)
USER_TURN = "<|im_start|>user"  # where a speech prompt stops being the same every time
SPECIAL = re.compile(r"<\|[a-z_]+\|>|<unk>")
# On live mic audio, MiniCPM often follows the transcript with the scoring line from its ASR training data, e.g.
# `|||{"wer": 0.0, "ins": 0, ...}`. It's never part of what was said: transcription stops there.
TRAILER = "|||"


@dataclass(frozen=True)
class Spoken:
    audio: np.ndarray  # the next stretch of her voice: float32 at 24 kHz
    length: int  # the whole chunk's length in samples: estimated from its text until her last speech token, then
    # known (exactly, unless sped up)


def expected_samples(text: str) -> int:
    """How long MiniCPM will take to say `text`, before it has. Over 13 of her chunks (2026-10-17) it took ~2 speech
    tokens per character, give or take ~20% (median)."""
    return round(4 + 2.0 * len(text.strip())) * SAMPLES_PER_TOKEN


@dataclass(frozen=True)
class Heard:
    text: str
    confidence: float  # geometric mean of the transcript's token probabilities


@lru_cache(maxsize=1)
def load(model_dir: Path):
    """(model, processor), loaded once per process. Call on the MLX thread."""
    from mlx_vlm import load as vlm_load

    return vlm_load(str(model_dir))


def chat_prompt(processor, messages: list[dict]) -> str:
    """Thinking off, and the assistant turn opened with <|tts_bos|>.

    Transcription is unreliable without the TTS template: half the clips came back as dataset IDs or
    "The text of the given speech is: …".
    """
    return processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False, use_tts_template=True)


def clean_transcript(text: str) -> str:
    text = SPECIAL.sub(" ", text.split(TRAILER, 1)[0])
    return re.sub(r"\s+", " ", text).strip().strip('"“”').strip()


def confidence(probs: list[float]) -> float:
    """On the smoke-test clips: clean or noisy speech heard right scored 0.81–0.97; noise, reversed speech and
    hiss heard as words scored 0.37–0.72."""
    if not probs:
        return 0.0
    return math.exp(sum(math.log(max(p, 1e-9)) for p in probs) / len(probs))


def _ask(model, processor, audio: np.ndarray, question: str, max_tokens: int):
    """Greedy answer to a question about the audio. Yields (text piece, token probability) per token."""
    from mlx_vlm.generate.dispatch import stream_generate
    from mlx_vlm.utils import prepare_inputs

    prompt = chat_prompt(processor, [{"role": "user", "content": question + "\n<audio>"}])
    inputs = prepare_inputs(processor, audio=[audio], prompts=prompt)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
    for step in stream_generate(model, processor, prompt, input_ids=inputs["input_ids"],
                                mask=inputs.get("attention_mask"), pixel_values=None, max_tokens=max_tokens,
                                temperature=0.0, **extra):
        prob = None
        if step.logprobs is not None and step.token is not None:
            prob = float(mx.exp(step.logprobs.reshape(-1)[step.token]).item())
        yield step.text, prob


def hear(model, processor, audio: np.ndarray, max_tokens: int = 160) -> Heard:
    """Transcribe one utterance (16 kHz mono float32), greedily."""
    pieces, probs = [], []
    for piece, prob in _ask(model, processor, audio, TRANSCRIBE, max_tokens):
        pieces.append(piece)
        if TRAILER in "".join(pieces[-3:]):
            break  # the rest would be the scoring line, and its tokens aren't part of the confidence
        if prob is not None:
            probs.append(prob)
    return Heard(clean_transcript("".join(pieces)), confidence(probs))


def listen(model, processor, audio: np.ndarray) -> str | None:
    """'laughing', 'sighing' or 'crying' if they did, else None."""
    answer = clean_transcript("".join(piece for piece, _ in _ask(model, processor, audio[-HEARING_RATE * 8 :], LISTEN, 4)))
    return next((sound for sound in SOUNDS if sound in answer.lower()), None)


def speech_prompt(processor, text: str, *, heard: str = "", said_before: str = "") -> str:
    """Her reply as MiniCPM's own spoken turn. What they said and what she has already said this reply come
    first, so the LLM hidden states (and with them her prosody) follow the conversation."""
    prompt = chat_prompt(processor, [{"role": "system", "content": CLONE_VOICE},
                                     {"role": "user", "content": heard or "Hi."}])
    if said_before:
        prompt = prompt.removesuffix("<|tts_bos|>") + said_before.strip() + " <|tts_bos|>"
    return prompt + text.strip() + "<|tts_eos|>"


class Voice:
    """Speaks text in the reference voice. Build and call on the MLX thread."""

    def __init__(self, model, processor, *, reference_wav: Path, codec_dir: Path, speech_tokenizer_dir: Path,
                 temperature: float | None = None, top_p: float | None = None):
        from mlx_audio.codec.models.s3 import S3TokenizerV2
        from mlx_audio.codec.models.stepaudio2 import StepAudio2Token2Wav
        from mlx_audio.utils import load_audio

        self._model, self._processor = model, processor
        tok = processor.tokenizer
        self._bos, self._eos = tok.convert_tokens_to_ids("<|tts_bos|>"), tok.convert_tokens_to_ids("<|tts_eos|>")
        self._reference = np.array(load_audio(str(reference_wav), sample_rate=HEARING_RATE))  # for the system prompt
        self._prefix = self._voice_prefix()
        self._codec = StepAudio2Token2Wav.from_pretrained(str(codec_dir), load_speech_tokenizer=False)
        self._codec.speech_tokenizer = S3TokenizerV2("speech_tokenizer_v2_25hz")
        self._codec.speech_tokenizer.load_weights(
            list(mx.load(str(speech_tokenizer_dir / "speech_tokenizer_v2_25hz.safetensors")).items()))
        self._voice = self._codec.prepare_prompt(str(reference_wav))  # the codec's speaker prompt, made once
        mx.eval(self._voice)
        self._stream = StreamingToken2Wav(self._codec, self._voice)  # caches the reference: ~0.4 s, ~320 MB
        config = model.tts.config
        if config.num_vq != 1:
            raise ValueError(f"MiniCPM-o speech with {config.num_vq} codebooks: _speech_tokens assumes 1")
        self._sampling = _sampling(config, temperature, top_p)
        self.speak("Hi.")  # the first call after loading took ~2 s longer (Metal kernels compiling, weights paging in)

    def stream(self, text: str, *, heard: str = "", said_before: str = "", speed: float = 1.0) -> Iterator[Spoken]:
        """Her voice for `text`, a window at a time (a second of speech each, ~0.1 s apart), `speed` times faster
        than MiniCPM says it (token2wav.MelPace)."""
        tokens = _Counted(_speech_tokens(self._model.tts, self._embeddings(text, heard, said_before),
                                         max_tokens=min(2048, 60 + 6 * len(text)), sampling=self._sampling))
        estimate = expected_samples(text)
        for audio in self._stream.stream(tokens, speed):
            said = tokens.count * SAMPLES_PER_TOKEN
            yield Spoken(audio, round((said if tokens.done else max(estimate, said)) / speed))

    def speak(self, text: str, *, heard: str = "", said_before: str = "") -> np.ndarray:
        """float32 audio at 24 kHz, all at once."""
        pieces = [spoken.audio for spoken in self.stream(text, heard=heard, said_before=said_before)]
        return np.concatenate(pieces) if pieces else np.zeros(0, np.float32)

    def _embeddings(self, text: str, heard: str, said_before: str) -> mx.array:
        """The speech decoder's input: MiniCPM's hidden states over her words, in the conversation. The prompt's
        fixed start is read from the cache (_voice_prefix), so only the user turn on is run."""
        from mlx_vlm.models.cache import KVCache

        model = self._model
        ids = self._turns(speech_prompt(self._processor, text, heard=heard, said_before=said_before))
        cache = [KVCache() for _ in self._prefix]
        for layer, (keys, values) in zip(cache, self._prefix):
            layer.update_and_fetch(keys, values)
        hidden = model.language_model.model(ids, cache=cache)
        return model.build_tts_input_embeddings(ids, hidden, model.find_tts_bound(ids, self._bos, self._eos))

    def _turns(self, prompt: str) -> mx.array:
        """Token ids of a speech prompt from the user turn on. There's no audio there, so no processor."""
        return mx.array([self._processor.tokenizer.encode(prompt[prompt.index(USER_TURN) :], add_special_tokens=False)])

    def _voice_prefix(self) -> list[tuple[mx.array, mx.array]]:
        """MiniCPM's keys and values, per layer, over the start every speech prompt shares: the voice-cloning
        system turn with the 10 s reference clip in it. Run once, it saves the audio encoder and most of the
        prefill on every chunk (~0.1–0.25 s)."""
        from mlx_vlm.models.cache import KVCache

        model = self._model
        prompt = speech_prompt(self._processor, "Hi.", heard="Hi.")
        inputs = self._processor(text=prompt, audios=[self._reference])
        ids = mx.array(inputs["input_ids"])
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        extra["audio_features"] = mx.array(extra["audio_features"])
        turns = self._turns(prompt)
        cut = ids.shape[1] - turns.shape[1]
        if cut <= 0 or not mx.array_equal(ids[:, cut:], turns):
            raise RuntimeError("MiniCPM's speech prompt no longer splits cleanly at the user turn")
        embeds = model.get_input_embeddings(input_ids=ids, pixel_values=None, **extra).inputs_embeds
        cache = [KVCache() for _ in model.language_model.model.layers]
        model.language_model.model(ids[:, :cut], inputs_embeds=embeds[:, :cut], cache=cache)
        prefix = [(mx.contiguous(c.keys[..., : c.offset, :]), mx.contiguous(c.values[..., : c.offset, :]))
                  for c in cache]
        mx.eval(prefix)
        return prefix


class _Counted:
    """An iterator that counts what it has handed out and knows when it's done."""

    def __init__(self, items: Iterator[int]):
        self._items, self.count, self.done = items, 0, False

    def __iter__(self) -> Iterator[int]:
        for item in self._items:
            self.count += 1
            yield item
        self.done = True


def _speech_tokens(tts, embeddings: mx.array, *, max_tokens: int, sampling) -> Iterator[int]:
    """MiniCPMTTS.generate (mlx-vlm 0.7.2) one speech token at a time, for one codebook and no minimum length.
    The cap only stops a runaway: her speech takes ~2 tokens per character."""
    from mlx_vlm.models.cache import KVCache

    eos = tts.config.num_audio_tokens - 1
    cache = [KVCache() for _ in tts.model.layers]
    said: list[int] = []
    inputs = embeddings
    for _ in range(max_tokens):
        hidden = tts.model(mx.zeros(inputs.shape[:2], dtype=mx.int32), cache=cache, input_embeddings=inputs)
        logits = tts.head_code[0](hidden[:, -1:, :])[:, 0, :].astype(mx.float32)
        if said:
            logits = tts._apply_repetition_penalty(logits, said, sampling.repetition_penalty,
                                                   sampling.repetition_context_size)
        token = int(tts._sample(logits, sampling).item())
        if token == eos:
            return
        said.append(token)
        yield token
        inputs = tts.emb_code[0](mx.array([[token]], dtype=mx.int32))


def _sampling(config, temperature, top_p):
    from mlx_vlm.models.minicpmo.tts import TTSSamplingParams

    return TTSSamplingParams(top_p=top_p if top_p is not None else config.top_p, top_k=config.top_k,
                             repetition_penalty=config.repetition_penalty,
                             temperature=temperature if temperature is not None else config.temperature)
