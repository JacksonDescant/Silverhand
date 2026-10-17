"""MiniCPM-o 4.5 as her ears and her voice. Gemma decides every word; MiniCPM never writes any.

openbmb/MiniCPM-o-4_5 (Apache-2.0), converted to MLX by `make models`. Measured on an M5 Pro, 8-bit, 2026-10-16:
- Hearing: one utterance takes ~0.48 s to transcribe. WER 3% on the smoke-test clips; the only miss was
  "kinda" for "kind of".
- Speech, by teacher forcing: Gemma's reply is written into MiniCPM's own assistant turn, between
  <|tts_bos|> and <|tts_eos|>.
  - One forward pass gives the LLM hidden states over those words.
  - MiniCPM's 0.3B speech decoder turns them into speech tokens at ~510 tokens/s (25 tokens per second of audio).
  - StepAudio2 token2wav renders them in the reference voice.
  - Whole-utterance real-time factor is ~0.15, so it isn't streamed.
  - Her replies transcribed back matched Gemma's text word for word (WER 0).
- Listening for sounds: asked separately, it caught every real laugh and cry in the EARS nonverbal recordings and
  the sigh in a smoke-test clip, in ~0.3 s. Screaming and yelling also come back as "laughing", and asking about
  sound and mood in one question got both worse.
- Instructions ("say it amused", "speak slowly") nudged delivery at random, not in the asked direction, so her
  markup isn't passed on.

Everything here runs on the MLX thread. Pinned to mlx-vlm 0.7.2 / mlx-audio 0.5.5 internals; re-check after
upgrading:
- Model: find_tts_bound, get_hidden_states, build_tts_input_embeddings, tts.generate.
- Processor: __call__(text, audios).
- mlx_vlm.generate.dispatch.stream_generate, mlx_vlm.utils.prepare_inputs.
- StepAudio2Token2Wav.prepare_prompt / decode, S3TokenizerV2.
"""

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

SAMPLE_RATE = 24000  # token2wav output
HEARING_RATE = 16000  # what the audio encoder and the S3 tokenizer take
TRANSCRIBE = "Please listen to the audio snippet carefully and transcribe the content."  # the model card's ASR prompt
LISTEN = ("Listen to the speaker. Are they laughing, sighing, or crying at any point? "
          "Answer with one word: laughing, sighing, crying, or none.")
SOUNDS = ("laughing", "sighing", "crying")
CLONE_VOICE = (  # mlx-vlm's voice-cloning system prompt; <audio> is the reference clip
    "Clone the voice in the provided audio prompt.\n<audio>\nAs an assistant, you will speak using this voice style."
)
SPECIAL = re.compile(r"<\|[a-z_]+\|>|<unk>")
# On live mic audio, MiniCPM often follows the transcript with the scoring line from its ASR training data, e.g.
# `|||{"wer": 0.0, "ins": 0, ...}`. It's never part of what was said: transcription stops there.
TRAILER = "|||"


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
        self._codec = StepAudio2Token2Wav.from_pretrained(str(codec_dir), load_speech_tokenizer=False)
        self._codec.speech_tokenizer = S3TokenizerV2("speech_tokenizer_v2_25hz")
        self._codec.speech_tokenizer.load_weights(
            list(mx.load(str(speech_tokenizer_dir / "speech_tokenizer_v2_25hz.safetensors")).items()))
        self._voice = self._codec.prepare_prompt(str(reference_wav))  # the codec's speaker prompt, made once
        mx.eval(self._voice)
        config = model.tts.config
        self._sampling = _sampling(config, temperature, top_p)

    def speak(self, text: str, *, heard: str = "", said_before: str = "") -> np.ndarray:
        """float32 audio at 24 kHz."""
        model = self._model
        inputs = self._processor(text=speech_prompt(self._processor, text, heard=heard, said_before=said_before),
                                 audios=[self._reference])
        ids, mask = mx.array(inputs["input_ids"]), mx.array(inputs["attention_mask"])
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        extra["audio_features"] = mx.array(extra["audio_features"])
        bound = model.find_tts_bound(ids, self._bos, self._eos)
        hidden = model.get_hidden_states(ids, pixel_values=None, mask=mask, **extra)
        embeds = model.build_tts_input_embeddings(ids, hidden, bound)
        # ~1.7 speech tokens per character of English; the cap only stops a runaway
        tokens = model.tts.generate(inputs_embeds=embeds, eos_token=model.tts.config.num_audio_tokens - 1,
                                    min_new_token=0, max_new_token=min(2048, 60 + 6 * len(text)),
                                    sampling_params=self._sampling).new_ids
        if tokens.shape[1] == 0:
            return np.zeros(0, np.float32)
        wav = self._codec.decode(tokens[0, :, 0], self._voice)
        return np.array(wav.reshape(-1).astype(mx.float32))


def _sampling(config, temperature, top_p):
    from mlx_vlm.models.minicpmo.tts import TTSSamplingParams

    return TTSSamplingParams(top_p=top_p if top_p is not None else config.top_p, top_k=config.top_k,
                             repetition_penalty=config.repetition_penalty,
                             temperature=temperature if temperature is not None else config.temperature)
