"""StepAudio2 token2wav, streamed: her voice comes out in windows as MiniCPM's speech tokens arrive.

mlx-audio 0.5.5 decodes only a whole utterance at once (StepAudio2Token2Wav.decode), and every call runs the
reference clip's 502 mel frames through the flow model's DiT again: ~0.35 s of fixed cost before any sound. This
decodes the same model in rolling windows, the chunk-causal way Step-Audio2's own streaming does:
- Flow encoder (cheap): re-run over the reference tokens, every speech token so far and `lookahead` more.
- Flow DiT (16 blocks x 10 Euler steps x 2 for classifier-free guidance; the expensive part): the reference
  frames are denoised once, at startup, attending only to each other, and every block's keys and values at every
  step are kept. A window's new frames are denoised attending to that cache and the last `keep` frames she has
  already said, so a window costs only its own frames.
- Her speaking rate, optionally (`speed`): the mel stream is resampled in time before the vocoder, the way
  CosyVoice changes speed, so the vocoder makes a waveform at the new rate rather than one being cut up and
  overlap-added afterwards (pacing.py). On her replies a 1.2x WSOLA added rough, aperiodic frames (14.4% -> 17.0%
  of voiced frames); this added none (docs/decisions.md row 29).
- HiFT vocoder: each window re-vocodes the previous window's last `overlap` mel frames, which lacked right
  context, with the same excitation signal, and crossfades over them. That audio (160 ms) is held back until the
  next window, or the end.

It isn't bit-identical to a one-shot decode: the reference can't attend to what comes after it, nor a window to
what follows it. Against one-shot on the same tokens the mel differs about as much as a different starting noise
does (23 dB vs 21 dB SNR), seams show no click (waveform steps as in one-shot, mel jumps within an ordinary
frame-to-frame change), and her level stays steadier across lengths (docs/decisions.md row 27).

Pinned to mlx-audio 0.5.5 internals (CausalMaskedDiffWithXvec, CausalConditionalCFM, DiT, DiTBlock,
StepAudio2HiFTGenerator.f0_predictor / decode / m_source); re-check after upgrading. Runs on the MLX thread.
"""

import math
from collections.abc import Iterable, Iterator

import mlx.core as mx
import numpy as np

FRAME = 480  # samples per mel frame at 24 kHz
SAMPLES_PER_TOKEN = 2 * FRAME  # 25 speech tokens a second


class StreamingToken2Wav:
    def __init__(self, codec, prompt: dict, *, first: int = 20, window: int = 25, lookahead: int = 3,
                 keep: int = 100, overlap: int = 8, steps: int = 10):
        """`codec` is a loaded StepAudio2Token2Wav and `prompt` its prepare_prompt() for the reference voice.
        Windows are `first` speech tokens, then `window`; each waits for `lookahead` more tokens (or the end)."""
        self._flow, self._hift = codec.flow, codec.hift
        self._cfm = codec.flow.decoder
        self._dit = self._cfm.estimator
        self._first, self._window, self._lookahead = first, window, lookahead
        self._keep, self._overlap, self._steps = keep, overlap, steps
        embedding = prompt["embedding"]
        embedding = embedding / (mx.linalg.norm(embedding, axis=1, keepdims=True) + 1e-8)
        self._spks = self._flow.spk_embed_affine_layer(embedding)
        self._prompt_tokens = prompt["prompt_token"]
        self._prompt_frames = prompt["prompt_feat"].shape[1]
        mu = self._mu(self._prompt_tokens)[:, :, : self._prompt_frames]
        _, self._prompt_cache = self._denoise(self._noise(0, self._prompt_frames), mu,
                                              mx.transpose(prompt["prompt_feat"], (0, 2, 1)), None, prompt=False)
        mx.eval(self._prompt_cache)
        fade = np.sin(np.linspace(0, np.pi / 2, overlap * FRAME, dtype=np.float32)) ** 2
        self._fade_in, self._fade_out = mx.array(fade), mx.array(1 - fade)

    def stream(self, tokens: Iterable[int], speed: float = 1.0) -> Iterator[np.ndarray]:
        """float32 24 kHz audio, piece by piece, for `tokens` (MiniCPM's speech tokens, in order), `speed` times
        faster than MiniCPM says it."""
        tokens, said, ended = iter(tokens), [], False
        done, size = 0, self._first  # tokens already decoded; the next window's size
        spoken = None  # the cache of frames already said
        pace = MelPace(speed)
        vocoder = _Vocoder(self._hift, self._overlap, self._fade_in, self._fade_out)
        while not (ended and done == len(said)):
            while not ended and len(said) < done + size + self._lookahead:
                token = next(tokens, None)
                if token is None:
                    ended = True
                else:
                    said.append(token)
            end = len(said) if ended else done + size
            if end == done:
                if done:  # possible only without lookahead: the tokens ended right after a window
                    yield vocoder.finish()
                break
            mel, spoken = self._window_mel(said, done, end, spoken)
            last = ended and end == len(said)
            yield vocoder.push(pace.push(mel, last), last)
            done, size = end, self._window

    def _window_mel(self, said: list[int], start: int, end: int, spoken):
        """Mel frames for speech tokens [start, end), and the spoken cache with them added."""
        p = self._prompt_frames
        context = mx.array([said[: end + self._lookahead]], dtype=mx.int32)
        mu = self._mu(mx.concatenate([self._prompt_tokens, context], axis=1))[:, :, p + 2 * start : p + 2 * end]
        x, cache = self._denoise(self._noise(p + 2 * start, p + 2 * end), mu, mx.zeros_like(mu), spoken)
        if spoken is not None:
            cache = [[(mx.concatenate([old_k, k], axis=2)[:, :, -self._keep :],
                       mx.concatenate([old_v, v], axis=2)[:, :, -self._keep :], conv)
                      for (old_k, old_v, _), (k, v, conv) in zip(old_step, new_step)]
                     for old_step, new_step in zip(spoken, cache)]
        return x, cache

    def _mu(self, tokens: mx.array) -> mx.array:
        """The flow encoder over (1, n) speech tokens: (1, 80, 2n)."""
        flow = self._flow
        x = flow.input_embedding(mx.clip(tokens, 0, flow.input_embedding.weight.shape[0] - 1))
        h, _ = flow.encoder(x, mx.array([tokens.shape[1]], dtype=mx.int32))
        return mx.transpose(flow.encoder_proj(h), (0, 2, 1))

    def _noise(self, start: int, end: int) -> mx.array:
        """The CFM's fixed starting noise at those absolute frames, as a one-shot decode would use."""
        return self._cfm.rand_noise[:, :, start:end]

    def _denoise(self, x, mu, cond, spoken, *, prompt: bool = True):
        """10 Euler steps over a window's frames, attending to the reference's cache (if `prompt`) and `spoken`.
        Returns (mel, per step, per block: (keys, values, conv tail))."""
        t_span = 1 - mx.cos(mx.linspace(0, 1, self._steps + 1, dtype=mu.dtype) * 0.5 * math.pi)
        mu2 = mx.concatenate([mu, mx.zeros_like(mu)])
        cond2 = mx.concatenate([cond, mx.zeros_like(cond)])
        spks2 = mx.concatenate([self._spks, mx.zeros_like(self._spks)])
        rate = self._cfm.inference_cfg_rate
        caches = []
        for step in range(self._steps):
            past = self._past(step, spoken) if prompt else None
            t = mx.broadcast_to(t_span[step], (2,))
            v, cache = self._estimate(mx.concatenate([x, x]), mu2, t, spks2, cond2, past)
            x = x + (t_span[step + 1] - t_span[step]) * ((1 + rate) * v[:1] - rate * v[1:])
            caches.append(cache)
        return x, caches

    def _past(self, step: int, spoken):
        """Per block: keys and values to attend to (the reference's, then what she's said), and the conv tail."""
        prompt = self._prompt_cache[step]
        if spoken is None:
            return prompt
        return [(mx.concatenate([pk, sk], axis=2), mx.concatenate([pv, sv], axis=2), sc)
                for (pk, pv, _), (sk, sv, sc) in zip(prompt, spoken[step])]

    def _estimate(self, x, mu, t, spks, cond, past):
        """The DiT on a window, attending to `past` as well. Mirrors DiT.__call__ and DiTBlock.__call__."""
        dit = self._dit
        c = mx.expand_dims(dit.t_embedder(t), 1)
        w = x.shape[-1]
        h = mx.concatenate([x, mu, mx.broadcast_to(mx.expand_dims(spks, -1), (*spks.shape, w)), cond], axis=1)
        h = dit.in_proj(mx.transpose(h, (0, 2, 1)))
        cache = []
        for i, block in enumerate(dit.blocks):
            h, kv = _block(block, h, c, None if past is None else past[i])
            cache.append(kv)
        return mx.transpose(dit.final_layer(h, c), (0, 2, 1)), cache


CACHE_DTYPE = mx.float16  # the reference's keys and values: 330 MB this way, twice that in float32
CONV_TAIL = 4  # frames of conv input a window needs from before it: two causal convs of kernel 3


def _block(block, x, c, past):
    mod = c
    for layer in block.adaLN_modulation:
        mod = layer(mod)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_conv, scale_conv, gate_conv = \
        mx.split(mod, 9, axis=-1)
    attn = block.attn
    a = block.norm1(x) * (1 + scale_msa) + shift_msa
    q = attn.q_norm(attn.to_heads(attn.to_q(a)))
    k = attn.k_norm(attn.to_heads(attn.to_k(a)))
    v = attn.to_heads(attn.to_v(a))
    keys, values = (k, v) if past is None else (mx.concatenate([past[0].astype(k.dtype), k], axis=2),
                                                mx.concatenate([past[1].astype(v.dtype), v], axis=2))
    o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale)
    b, w, _ = x.shape
    x = x + gate_msa * attn.proj(mx.transpose(o, (0, 2, 1, 3)).reshape(b, w, attn.inner_dim))
    conv_in = block.norm3(x) * (1 + scale_conv) + shift_conv
    if past is not None:
        conv_in = mx.concatenate([past[2], conv_in], axis=1)
    x = x + gate_conv * block.conv(conv_in)[:, -w:]
    x = x + gate_mlp * block.mlp(block.norm2(x) * (1 + scale_mlp) + shift_mlp)
    return x, (k.astype(CACHE_DTYPE), v.astype(CACHE_DTYPE), mx.contiguous(conv_in[:, -CONV_TAIL:]))


class MelPace:
    """A mel stream made `speed` times faster, window by window, with the same result as all at once: output frame
    k is input position (k + 0.5) * speed - 0.5, linearly interpolated between the frames either side (CosyVoice's
    F.interpolate, align_corners=False). A frame waits for the next input frame unless the stream has ended."""

    def __init__(self, speed: float):
        self._speed = speed
        self._held = None  # input frames from `_base` on, still needed
        self._base = 0  # absolute index of the first held frame
        self._seen = 0  # input frames so far
        self._made = 0  # output frames so far

    def push(self, mel: mx.array, last: bool) -> mx.array:
        if abs(self._speed - 1.0) < 1e-3:
            return mel
        held = mel if self._held is None else mx.concatenate([self._held, mel], axis=2)
        self._seen += mel.shape[2]
        pos = []
        while True:
            p = max((self._made + len(pos) + 0.5) * self._speed - 0.5, 0.0)
            if p > self._seen - 1 or (not last and int(p) + 1 > self._seen - 1):
                break
            pos.append(p)
        self._made += len(pos)
        lo = np.floor(np.array(pos)).astype(np.int32)
        hi = np.minimum(lo + 1, self._seen - 1)
        weight = mx.array((np.array(pos) - lo).astype(np.float32))
        out = held[:, :, mx.array(lo - self._base)] * (1 - weight) + held[:, :, mx.array(hi - self._base)] * weight
        keep = min(int(max((self._made + 0.5) * self._speed - 0.5, 0.0)), self._seen)  # the next frame's left side
        self._held, self._base = held[:, :, keep - self._base :], keep
        return out


class _Vocoder:
    """HiFT over consecutive mel windows without seams.

    HiFT is driven by a sine excitation at the pitch it predicts from the mel. mlx-audio's own streaming hook
    (`cache_source`) restarts that sine's phase every window; here it carries on from where the last window's
    left off, so the excitation is one continuous signal."""

    def __init__(self, hift, overlap: int, fade_in: mx.array, fade_out: mx.array):
        self._hift, self._overlap = hift, overlap
        self._fade_in, self._fade_out = fade_in, fade_out
        self._mel = self._source = self._speech = None  # the held-back tail of the last window
        sine = hift.m_source.l_sin_gen
        self._phase = mx.concatenate([mx.zeros((1, 1, 1)), mx.random.uniform(shape=(1, 1, sine.harmonic_num))],
                                     axis=2)  # in cycles, per harmonic: the fundamental starts at 0, as in SineGen

    def push(self, mel: mx.array, last: bool) -> np.ndarray:
        held = 0
        if self._mel is not None:
            mel, held = mx.concatenate([self._mel, mel], axis=2), self._mel.shape[2]
        if mel.shape[2] == 0:
            return np.zeros(0, np.float32)
        source = self._excite(self._hift.f0_predictor(mel)[:, held:])
        if self._source is not None:
            source = mx.concatenate([self._source, source], axis=2)
        speech = self._hift.decode(x=mel, s=source).reshape(-1)
        n = self._overlap * FRAME
        if self._speech is not None:
            speech = mx.concatenate([speech[:n] * self._fade_in + self._speech * self._fade_out, speech[n:]])
        if not last:
            self._mel, self._source, self._speech = mel[:, :, -self._overlap :], source[:, :, -n:], speech[-n:]
            speech = speech[:-n]
        return np.array(speech.astype(mx.float32))

    def finish(self) -> np.ndarray:
        """The held-back tail, when the stream ends without another window."""
        tail, self._mel, self._source, self._speech = self._speech, None, None, None
        return np.zeros(0, np.float32) if tail is None else np.array(tail.astype(mx.float32))

    def _excite(self, f0: mx.array) -> mx.array:
        """SourceModuleHnNSF for (1, frames) of pitch, continuing the phase: (1, 1, samples)."""
        module = self._hift.m_source
        sine = module.l_sin_gen
        f0 = mx.expand_dims(mx.repeat(f0, FRAME, axis=1), -1)
        phase = self._phase + mx.cumsum(f0 * mx.arange(1, sine.harmonic_num + 2) / sine.sampling_rate, axis=1)
        self._phase = phase[:, -1:] % 1
        voiced = (f0 > sine.voiced_threshold).astype(mx.float32)
        waves = mx.sin(2 * math.pi * (phase % 1)) * sine.sine_amp * voiced
        noise = (voiced * sine.noise_std + (1 - voiced) * sine.sine_amp / 3) * mx.random.normal(waves.shape)
        return mx.swapaxes(mx.tanh(module.l_linear(waves + noise)), 1, 2)
