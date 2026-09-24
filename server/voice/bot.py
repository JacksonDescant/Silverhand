"""Local voice loop (`make voice`): talk to her from Chrome at http://localhost:7860.

    make server     # the brain, in its own terminal (BRAIN=dense to switch)
    make voice      # then open http://localhost:7860 in Chrome and connect

Pipeline:
    mic → Parakeet STT → user turn (Silero VAD + Smart Turn v3.2) → brain → Qwen3-TTS (cloned voice) → speaker

Chrome's echo cancellation keeps her voice from the laptop speakers out of the mic, so interruptions work
without headphones. Each turn's latency breakdown is written to data/metrics/voice-<brain profile>.jsonl
(`make bench`).

Until a reference voice is picked (`make voice-pick`), you can try a candidate with
SILVERHAND_TRY_VOICE=<candidate name> make voice.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from server.brain.client import BrainClient
from server.brain.prompt import load_stable_prefix
from server.config import load_config, local_model_path, profile_name_for, repo_path
from server.metrics.recorder import record
from server.voice.brain import BrainProcessor
from server.voice.stt import ParakeetSTTService, load_parakeet
from server.voice.tts import CloneTTSService, load_tts


def reference_voice() -> tuple[Path, str]:
    """The picked reference voice, or a candidate named in SILVERHAND_TRY_VOICE."""
    voice_dir = repo_path(load_config()["tts"]["reference_voice_dir"])
    if trial := os.environ.get("SILVERHAND_TRY_VOICE"):
        import yaml

        wav = repo_path(f"data/voice-candidates/{trial}.design.wav")
        if not wav.exists():
            sys.exit(f"no candidate {trial!r} in data/voice-candidates/")
        return wav, yaml.safe_load((voice_dir / "design.yaml").read_text())["sample_text"].strip()
    if not (voice_dir / "reference.wav").exists():
        sys.exit("No reference voice yet. Pick one with `make voice-pick NAME=...`, or try a candidate with "
                 "SILVERHAND_TRY_VOICE=<name> make voice")
    return voice_dir / "reference.wav", (voice_dir / "reference.txt").read_text().strip()


@dataclass
class VoiceStages:
    """Everything between audio in and audio out. The browser bot and scripts/voice_smoke.py share it."""

    stt: ParakeetSTTService
    user_agg: FrameProcessor
    brain: BrainProcessor
    tts: CloneTTSService
    assistant_agg: FrameProcessor

    def pipeline(self, audio_in: FrameProcessor, audio_out: FrameProcessor) -> Pipeline:
        return Pipeline([audio_in, self.stt, self.user_agg, self.brain, self.tts, audio_out, self.assistant_agg])


def build_stages(ref_wav: Path, ref_text: str) -> VoiceStages:
    cfg = load_config()
    stt = ParakeetSTTService(model_dir=local_model_path(cfg["stt"]["model"]), unclear_below=cfg["stt"]["unclear_below"])
    tts = CloneTTSService(
        model_dir=local_model_path(cfg["tts"]["model"]),
        reference_wav=ref_wav,
        reference_text=ref_text,
        streaming_interval=cfg["tts"]["streaming_interval"],
    )
    brain = BrainProcessor(
        client=BrainClient(),
        stable_prefix=load_stable_prefix(repo_path(cfg["persona"]["character_file"])),
        keep_gpu_warm=cfg["voice"]["keep_gpu_warm"],
    )
    vad, turn = cfg["turn"]["vad"], cfg["turn"]["smart_turn"]
    user_agg, assistant_agg = LLMContextAggregatorPair(
        LLMContext(),  # only carries the user's words to the brain; the brain keeps the real history
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(confidence=vad["confidence"], start_secs=vad["start_secs"], stop_secs=vad["stop_secs"])
            ),
            user_turn_strategies=UserTurnStrategies(
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=turn["max_silence_secs"]))
                    )
                ]
            ),
        ),
    )

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        brain.assistant_turn_stopped(message.content, message.interrupted)

    return VoiceStages(stt, user_agg, brain, tts, assistant_agg)


async def bot(runner_args: RunnerArguments):
    stages = build_stages(*reference_voice())
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    brain = stages.brain

    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        stages.pipeline(transport.input(), transport.output()),
        params=PipelineParams(enable_metrics=True, report_only_initial_ttfb=False),
        observers=[latency],
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        await brain.warm_up()

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        await worker.cancel()

    @latency.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(observer, breakdown):
        for line in breakdown.turn_contribution_lines():
            logger.info(line)
        timings = {c.key: c.duration_secs * 1000 for c in breakdown.contributions}
        timings["voice_to_voice"] = breakdown.total_secs * 1000
        stats, brain.turn_stats = brain.turn_stats, {}
        record(f"voice-{profile_name_for(stats.get('brain', '')) or 'custom'}", timings, **stats)

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


def main() -> None:
    cfg = load_config()
    reference_voice()  # fail fast, before loading anything
    logger.info("loading speech models…")
    load_parakeet(local_model_path(cfg["stt"]["model"]))
    load_tts(local_model_path(cfg["tts"]["model"]))
    if "-t" not in sys.argv and "--transport" not in sys.argv:
        sys.argv += ["-t", "webrtc"]
    if "--port" not in sys.argv:
        sys.argv += ["--port", str(cfg["transport"]["port"])]

    from pipecat.runner.run import main as run

    run()


if __name__ == "__main__":
    main()
