"""The model that hears them, decides what to say, and says it (`omni.model`; server/voice/brain.py drives it).

Gemma writing her words and MiniCPM-o reading them out "is not working" (2026-10-23). An A/B (`make omni-ab`,
decisions row 32) compared two that do all of it, behind the same turn-taking, persona and logging:
- qwen (default): Qwen3-Omni 30B-A3B. Its thinker hears and writes; its talker speaks while the thinker is still
  writing, one text token per audio frame (80 ms). Preset voices only (omni.qwen.speaker).
- minicpm: MiniCPM-o 4.5 (Qwen3-8B inside) hears their audio and writes its own reply; its own speech decoder voices
  it in the cloned reference voice, in the MiniCPMSpeech stage (server/voice/speech.py).

Each turn the model gets the persona, the conversation so far as text, and their latest turn as audio.

Model calls run on the MLX thread (mlx_thread.py), a step at a time, so an interruption stops them within a step.
Pinned to mlx-vlm 0.7.2 internals; re-check after upgrading:
- MiniCPM-o: mlx_vlm.utils.prepare_inputs, Model.get_input_embeddings, language_model(…, cache=) (as minicpm.py).
- Qwen3-Omni: Thinker.get_input_embeddings, its language_model's output_hidden_state_idx, Talker.__call__,
  Talker.prepare_inputs_for_generation, Talker.text_projection/hidden_projection, Code2WavModel.__call__, and
  omni_utils.prepare_omni_inputs.
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx
import numpy as np

from server.config import load_config, local_model_path
from server.voice import minicpm, mlx_thread

MODELS = ("qwen", "minicpm")
QWEN_RATE = 24000  # code2wav output
# Qwen's talker reads her text well ahead of saying it (one token per 80 ms frame, ~4 frames a word), so the
# words in a stretch of audio are estimated from its length: her replies came out at ~1 character per frame.
CHARS_PER_FRAME = 1.0


@dataclass(frozen=True)
class Said:
    """Text she has written, tags and all (server/brain/tags.py). minicpm: voiced afterwards by MiniCPMSpeech;
    qwen: already on its way to her voice, without the tags."""

    text: str


@dataclass(frozen=True)
class Voiced:
    """A stretch of her voice (float32, 24 kHz) and the words in it (qwen)."""

    audio: np.ndarray
    text: str


class PrefixKV:
    """Keys and values over the system turn (the persona), made once and copied into each turn's cache, so a turn
    only reads what came after it: ~0.9-1.3 s of the ~2,000-token prompt otherwise."""

    def __init__(self, make_cache):
        self._make_cache = make_cache
        self._ids: np.ndarray | None = None
        self._kv: list[tuple[mx.array, mx.array]] = []

    def cache(self, ids: mx.array, cut: int, prefill) -> list:
        """A cache holding ids[:, :cut], made by prefill(cache) only when that differs from last time."""
        prefix = np.array(ids[0, :cut])
        if self._ids is None or not np.array_equal(self._ids, prefix):
            cache = self._make_cache()
            prefill(cache)
            self._kv = [(mx.contiguous(c.keys[..., : c.offset, :]), mx.contiguous(c.values[..., : c.offset, :]))
                        for c in cache]
            mx.eval(self._kv)
            self._ids = prefix
        cache = self._make_cache()
        for layer, (keys, values) in zip(cache, self._kv):
            layer.update_and_fetch(keys, values)
        return cache


def system_end(ids: mx.array, im_start: int) -> int:
    """Where the first turn after the system turn starts."""
    return int(np.where(np.array(ids[0]) == im_start)[0][1])


def warm(adapter, stable_prefix: str) -> None:
    """One short reply to a second of quiet noise, thrown away: the persona's cache is made and the GPU kernels
    (audio encoder included) compiled before the first real turn. Cold, the first reply took 2.0 s to start
    instead of ~0.7 s; warmed on text alone, still ~1.3-1.5 s."""
    noise = np.random.default_rng(0).normal(0, 0.003, minicpm.HEARING_RATE).astype(np.float32)
    replies = adapter.reply([{"role": "system", "content": stable_prefix}, {"role": "user", "content": ""}], noise)
    next(replies, None)
    replies.close()


class MiniCPMThinker:
    """MiniCPM-o hears their audio and writes her reply, with thinking off and the TTS template on (minicpm.py).
    Its words then go to MiniCPMSpeech, the same weights, in the cloned voice."""

    name = "MiniCPM-o-4_5"

    def __init__(self, model, processor, *, max_tokens: int, temperature: float, top_p: float):
        from mlx_vlm.models.cache import KVCache

        self._model, self._processor = model, processor
        self._max_tokens, self._temperature, self._top_p = max_tokens, temperature, top_p
        self._prefix = PrefixKV(lambda: [KVCache() for _ in model.language_model.model.layers])
        tok = processor.tokenizer
        self._im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self._stops = {tok.convert_tokens_to_ids(t) for t in ("<|tts_eos|>", "<|im_end|>")}
        self.stats: dict = {}

    def reply(self, messages: list[dict], audio: np.ndarray | None) -> Iterator[Said]:
        from mlx_vlm.sample_utils import make_sampler
        from mlx_vlm.utils import prepare_inputs

        model, start = self._model, time.perf_counter()
        *earlier, last = messages
        content = last["content"] + ("\n<audio>" if audio is not None else "")
        prompt = minicpm.chat_prompt(self._processor, [*earlier, {"role": "user", "content": content}])
        inputs = prepare_inputs(self._processor, audio=[audio] if audio is not None else None, prompts=prompt)
        ids = inputs["input_ids"]
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        embeds = model.get_input_embeddings(input_ids=ids, pixel_values=None, **extra).inputs_embeds
        lm = model.language_model
        cut = system_end(ids, self._im_start)
        cache = self._prefix.cache(ids, cut, lambda c: lm(ids[:, :cut], inputs_embeds=embeds[:, :cut], cache=c))
        logits = lm(ids[:, cut:], inputs_embeds=embeds[:, cut:], cache=cache).logits[:, -1, :]
        sample = make_sampler(temp=self._temperature, top_p=self._top_p)
        tokens, said, first, n = [], "", None, 0
        for n in range(1, self._max_tokens + 1):
            token = int(sample(logits).item())
            first = first or time.perf_counter()
            if token in self._stops:
                break
            tokens.append(token)
            text = minicpm.SPECIAL.sub("", self._processor.tokenizer.decode(tokens))
            if not text.endswith("\ufffd") and len(text) > len(said):  # not half of a multi-byte character
                yield Said(text[len(said):])
                said = text
            logits = lm(mx.array([[token]]), cache=cache).logits[:, -1, :]
        self.stats = {"prompt_tokens": int(ids.shape[1]), "cached_tokens": cut,
                      "prefill_ms": round(((first or start) - start) * 1000),
                      "tokens_per_s": round(n / max(time.perf_counter() - (first or start), 1e-6), 1)}

    def write(self, messages: list[dict]) -> str:
        """Her reply as text only (scripts/persona_check.py)."""
        return "".join(said.text for said in self.reply(messages, None)).strip()


@dataclass
class Thinking:
    """Qwen's thinker partway through a reply: what it has written, and how to write more."""

    ids: mx.array
    cut: int  # tokens of the prompt read from the persona's cache
    out: object  # the prefill's output: logits, and the talker's layer of hidden states over the rest
    written: list[int]
    write: object  # () -> None: one more token
    done: object  # () -> bool
    prefill_ms: int


QWEN_EOS = 151645  # <|im_end|>, the thinker's end of turn


class Reading:
    """What Qwen's talker reads of her writing: the thinker's tokens with her tags taken out (the same TagParser the
    brain stage uses), as token ids. Read aloud, "<gesture=shrug>" came out as words. Also keeps the raw text, tags
    and all, for the brain stage, and her clean words, to tell which are in a stretch of audio."""

    def __init__(self, tokenizer):
        from server.brain.tags import TagParser

        self._tokenizer, self._parser = tokenizer, TagParser()
        self._written: list[int] = []
        self._decoded = ""
        self.raw: list[str] = []  # written since the brain stage last took it
        self.clean = ""
        self.ids: list[int] = []

    def add(self, token: int, final: bool) -> None:
        if token != QWEN_EOS:
            self._written.append(token)
        text = self._tokenizer.decode(self._written, skip_special_tokens=True)
        if final or not text.endswith("\ufffd"):  # not half of a multi-byte character
            piece, self._decoded = text[len(self._decoded):], text
            if piece:
                self.raw.append(piece)
                self._read(self._parser.feed(piece))
        if final:
            self._read(self._parser.flush())
            if token == QWEN_EOS:
                self.ids.append(QWEN_EOS)  # the talker reads her end of turn, then tts_eos, as Qwen's own path does

    def take_raw(self) -> list["Said"]:
        raw, self.raw = self.raw, []
        return [Said(piece) for piece in raw]

    def _read(self, events) -> None:
        from server.brain.tags import Text

        for event in events:
            if isinstance(event, Text):
                self.clean += event.text
                self.ids += self._tokenizer.encode(event.text, add_special_tokens=False)


class QwenOmni:
    """Qwen3-Omni's thinker writes; its talker speaks the words as they come, reading one text token per 80 ms
    frame, and code2wav turns frames into audio: `code_first` for the first stretch, so she starts sooner, then
    stretches twice as long as the last, up to `code_chunk`, each decoded with up to `code_context` frames before
    it. Jumping straight from 6 to 25 frames stalled every reply once: the talker makes a frame in ~25 ms, so a
    stretch more than ~3x the one playing isn't ready when it ends."""

    name = "Qwen3-Omni-30B-A3B"

    def __init__(self, model, processor, *, speaker: str, max_tokens: int, temperature: float, top_p: float,
                 code_first: int, code_chunk: int, code_context: int):
        from mlx_vlm.models import cache as kv_cache

        self._model, self._processor = model, processor
        cfg = model.config
        self._speaker = cfg.talker_config.speaker_id[speaker.lower()]
        self._max_tokens, self._temperature, self._top_p = max_tokens, temperature, top_p
        self._first, self._chunk, self._context = code_first, code_chunk, code_context
        self._prefix = PrefixKV(lambda: kv_cache.make_prompt_cache(model.thinker.language_model))
        c2w = cfg.code2wav_config
        self._upsample = int(np.prod(c2w.upsampling_ratios) * np.prod(c2w.upsample_rates))  # samples per frame
        self.stats: dict = {}

    def _inputs(self, messages: list[dict], audio: np.ndarray | None):
        from mlx_vlm.models.qwen3_omni_moe.omni_utils import prepare_omni_inputs

        *earlier, last = messages
        parts = [{"type": "audio", "audio": audio}] if audio is not None else []
        parts.append({"type": "text", "text": last["content"]})
        conversation = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in earlier]
        inputs, _ = prepare_omni_inputs(self._processor, [*conversation, {"role": "user", "content": parts}])
        return inputs

    def _think(self, messages: list[dict], audio: np.ndarray | None) -> Thinking:
        """The thinker reads the prompt (their audio included), keeping the talker's layer of hidden states, and
        writes its first token."""
        from mlx_vlm.sample_utils import make_sampler

        model, cfg = self._model, self._model.config
        thinker_lm = model.thinker.language_model
        inputs = self._inputs(messages, audio)
        ids = inputs["input_ids"]
        accept = cfg.talker_config.accept_hidden_layer + 1
        start = time.perf_counter()
        media = {k: v for k, v in inputs.items() if k in ("input_features", "feature_attention_mask",
                                                          "audio_feature_lengths")}
        embedded = model.thinker.get_input_embeddings(ids, **media)
        lm_kwargs = {k: v for k, v in embedded.to_dict().items() if k != "inputs_embeds" and v is not None}
        step_kwargs = {k: v for k, v in lm_kwargs.items() if k != "position_ids"}
        embeds = embedded.inputs_embeds
        cut = system_end(ids, cfg.im_start_token_id)
        cache = self._prefix.cache(ids, cut, lambda c: thinker_lm(ids[:, :cut], inputs_embeds=embeds[:, :cut],
                                                                   cache=c, **lm_kwargs))
        out = thinker_lm(ids[:, cut:], inputs_embeds=embeds[:, cut:], cache=cache, output_hidden_state_idx=accept,
                         **lm_kwargs)  # the full prompt's position ids are sliced at the cache's offset
        sample = make_sampler(temp=self._temperature, top_p=self._top_p)
        written: list[int] = [int(sample(out.logits[:, -1, :]).item())]

        def write() -> None:
            """The thinker's next token (written[-1] went in last)."""
            step = thinker_lm(mx.array([[written[-1]]]), cache=cache, output_hidden_state_idx=accept, **step_kwargs)
            written.append(int(sample(step.logits[:, -1, :]).item()))

        def done() -> bool:
            return written[-1] == QWEN_EOS or len(written) >= self._max_tokens

        return Thinking(ids, cut, out, written, write, done, round((time.perf_counter() - start) * 1000))

    def write(self, messages: list[dict]) -> str:
        """Her reply as text only, without the talker (scripts/persona_check.py)."""
        thinking = self._think(messages, None)
        while not thinking.done():
            thinking.write()
        return self._text(thinking.written, QWEN_EOS)

    def reply(self, messages: list[dict], audio: np.ndarray | None) -> Iterator[Said | Voiced]:
        """Her raw text as she writes it (Said, for the brain stage's tags and history), and her voice with the words
        in it (Voiced)."""
        from mlx_vlm.models import cache as kv_cache

        model, cfg = self._model, self._model.config
        talker, thinker_lm = model.talker, model.thinker.language_model
        start = time.perf_counter()
        thinking = self._think(messages, audio)
        ids, cut, out, written, write, done = (thinking.ids, thinking.cut, thinking.out, thinking.written,
                                               thinking.write, thinking.done)
        prefill_ms = thinking.prefill_ms
        reading = Reading(self._processor.tokenizer)
        reading.add(written[0], done())

        def write_more() -> None:
            write()
            reading.add(written[-1], done())

        while not reading.ids and not done():  # a reply can open with tags: the talker starts on her first word
            write_more()
        if not reading.ids:
            yield from reading.take_raw()
            self.stats = {"prompt_tokens": int(ids.shape[1]), "cached_tokens": cut, "prefill_ms": prefill_ms,
                          "tokens": len(written), "frames": 0}
            return

        # The talker's prompt: their last turn (audio as the thinker heard it, text as embeddings), then her
        # turn's opening tokens with the speaker and codec start, as Model._get_talker_assistant_parts.
        last_user = int(np.where(np.array(ids[0]) == cfg.im_start_token_id)[0][-2])
        media_ids = (cfg.thinker_config.audio_token_id, cfg.thinker_config.image_token_id,
                     cfg.thinker_config.video_token_id)
        user_ids = np.array(ids[0, last_user:])
        is_media = np.isin(user_ids, media_ids)
        embed = thinker_lm.model.embed_tokens
        user_part = talker.text_projection(embed(ids[:, last_user:]))
        if is_media.any():
            hidden = talker.hidden_projection(out.hidden_states[:, last_user - cut :])
            user_part = mx.where(mx.array(is_media)[None, :, None], hidden, user_part)
        user_part = user_part[:, : len(user_ids) - 3]  # "<|im_start|>assistant\n" opens her turn below
        specials = talker.text_projection(embed(mx.array([[cfg.tts_bos_token_id, cfg.tts_eos_token_id,
                                                           cfg.tts_pad_token_id]])))
        bos, tts_eos, pad = specials[:, 0:1], specials[:, 1:2], specials[:, 2:3]
        opening = talker.text_projection(embed(mx.concatenate([ids[:, -3:], mx.array([[reading.ids[0]]])], axis=1)))
        text_side = mx.concatenate([opening[:, :3], mx.broadcast_to(pad, (1, 4, pad.shape[-1])), bos,
                                    opening[:, 3:4]], axis=1)
        tc = cfg.talker_config
        codec = talker.model.codec_embedding(mx.array([[tc.codec_nothink_id, tc.codec_think_bos_id,
                                                        tc.codec_think_eos_id, self._speaker, tc.codec_pad_id,
                                                        tc.codec_bos_id]]))
        codec_side = mx.concatenate([mx.zeros((1, 3, codec.shape[-1]), dtype=codec.dtype), codec], axis=1)
        talker_cache = [kv_cache.KVCache() for _ in range(tc.text_config.num_hidden_layers)]
        logits, hidden = talker(inputs_embeds=mx.concatenate([user_part, text_side + codec_side], axis=1),
                                past_key_values=talker_cache, use_cache=True)
        none = mx.zeros((1, 0, pad.shape[-1]), dtype=pad.dtype)

        def next_code(logits) -> mx.array:
            from mlx_vlm.models.qwen3_omni_moe.talker import top_p_sampling

            return top_p_sampling(logits[:, -1, :], 1.0, 0.9)

        token, frames, decoded, said, window = next_code(logits), [], 0, 0, self._first
        first_audio = None
        for step in range(4096):
            if int(token.item()) == tc.codec_eos_token_id:
                break
            # Frame `step` reads her next word token: reading.ids[1 + step], then tts_eos once she's done, then pad.
            while not done() and len(reading.ids) < step + 2:
                write_more()
            k, spoken = 1 + step, reading.ids
            if k < len(spoken):
                trailing = talker.text_projection(embed(mx.array([[spoken[k]]])))
            elif k == len(spoken) and done():
                trailing = tts_eos
            else:
                trailing = none
            embeds, codes = talker.prepare_inputs_for_generation(
                input_ids=token[:, None], past_hidden=hidden[:, -1:], trailing_text_hidden=trailing,
                tts_pad_embed=pad, generation_step=0, temperature=0.9, top_p=0.8)
            logits, hidden = talker(inputs_embeds=embeds, past_key_values=talker_cache, use_cache=True)
            frames.append(codes)
            token = next_code(logits)
            if len(frames) - decoded >= window:
                audio_out, decoded = self._decode(frames, decoded, len(frames))
                window = min(2 * window, self._chunk)
                first_audio = first_audio or time.perf_counter()
                text = " ".join(reading.clean.split())
                upto = text.rfind(" ", 0, round(len(frames) * CHARS_PER_FRAME) + 1)
                upto = max(said, upto if upto > 0 else said)
                yield from reading.take_raw()
                yield Voiced(audio_out, text[said:upto])
                said = upto
        while not done():  # the talker finished before the thinker: the rest is history, not speech
            write_more()
        yield from reading.take_raw()
        text = " ".join(reading.clean.split())
        if len(frames) > decoded:
            audio_out, decoded = self._decode(frames, decoded, len(frames))
            first_audio = first_audio or time.perf_counter()
            yield Voiced(audio_out, text[said:])
        elif text[said:].strip():
            yield Voiced(np.zeros(0, np.float32), text[said:])
        self.stats = {"prompt_tokens": int(ids.shape[1]), "cached_tokens": cut, "prefill_ms": prefill_ms,
                      "first_audio_ms": round(((first_audio or start) - start) * 1000),
                      "tokens": len(written), "frames": len(frames)}

    def _decode(self, frames: list[mx.array], start: int, end: int) -> tuple[np.ndarray, int]:
        """Audio for frames[start:end], decoded with up to `code_context` frames before it."""
        lead = max(0, start - self._context)
        codes = mx.stack(frames[lead:end], axis=1).transpose(0, 2, 1)
        wav = self._model.code2wav(codes=codes)[0, 0, (start - lead) * self._upsample:]
        return np.array(wav.astype(mx.float32)), end

    def _text(self, tokens: list[int], eos: int) -> str:
        text = self._processor.tokenizer.decode([t for t in tokens if t != eos], skip_special_tokens=True)
        return " ".join(text.split())


def configured() -> str:
    """The model to run: SILVERHAND_MODEL (`make … MODEL=`), else omni.model."""
    import os

    which = os.environ.get("SILVERHAND_MODEL") or load_config()["omni"]["model"]
    if which not in MODELS:
        raise SystemExit(f"unknown model {which!r}: {' or '.join(MODELS)}")
    return which


@lru_cache(maxsize=2)
def load(which: str | None = None):
    """The adapter for `which` (default: configured()), loaded once per process on the MLX thread."""
    which = which or configured()
    cfg = load_config()["omni"]
    common = {"max_tokens": cfg["max_reply_tokens"], "temperature": cfg["temperature"], "top_p": cfg["top_p"]}
    if which == "minicpm":
        from server.voice.bot import load_senses

        return MiniCPMThinker(*load_senses(), **common)
    if which == "qwen":
        from mlx_vlm import load as vlm_load

        q = cfg["qwen"]
        model_dir = local_model_path(q["model"])

        def load_qwen():
            model, processor = vlm_load(str(model_dir))
            if bits := q["code_predictor_bits"]:  # shipped unquantized: 49 ms a frame, 14 ms at 8 bits (2026-10-23)
                import mlx.nn as nn

                nn.quantize(model.talker.code_predictor, group_size=64, bits=bits)
            return model, processor

        model, processor = mlx_thread.run_sync(load_qwen)
        return QwenOmni(model, processor, speaker=q["speaker"], code_first=q["code_first"], code_chunk=q["code_chunk"],
                        code_context=q["code_context"], **common)
    raise ValueError(f"unknown omni model {which!r}: minicpm or qwen")
