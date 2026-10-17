"""Local voice loop (`make voice`): talk to her from Chrome at http://localhost:7860.

    make server     # the brain, in its own terminal (BRAIN=dense to switch)
    make voice      # then open http://localhost:7860 in Chrome and connect

Pipeline:
    mic → MiniCPM-o hearing → user turn (Silero VAD + Smart Turn v3.2) → Gemma (brain) → MiniCPM-o voice → speaker

Gemma writes every word; MiniCPM-o only hears and speaks. Chrome's echo cancellation keeps her voice from the
laptop speakers out of the mic, so interruptions work without headphones. She greets you when you connect.
Each turn (what she heard, what she said, timings) is logged to data/sessions/<start time>.jsonl, and its
timings to data/metrics/voice-<brain profile>.jsonl (`make bench`).
"""

import sys
from dataclasses import dataclass
from functools import lru_cache

from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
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
from server.config import load_config, local_model_path, repo_path, senses_model_dir
from server.voice import minicpm, mlx_thread
from server.voice.brain import BrainProcessor, GreetFrame
from server.voice.hearing import MiniCPMHearing
from server.voice.speech import MiniCPMSpeech
from server.voice.tone import AffectModel, Tone


@lru_cache(maxsize=1)
def load_senses():
    """MiniCPM-o (model, processor), loaded once and shared by hearing, speech and every session."""
    model_dir = senses_model_dir()
    if not model_dir.exists():
        sys.exit(f"{model_dir} is missing: run `make models`")
    return mlx_thread.run_sync(minicpm.load, model_dir)


@lru_cache(maxsize=1)
def load_voice() -> minicpm.Voice:
    model, processor = load_senses()
    senses = load_config()["senses"]
    reference = repo_path(senses["reference_voice"])
    if not reference.exists():
        sys.exit(f"no reference voice at {reference}")
    return mlx_thread.run_sync(lambda: minicpm.Voice(
        model, processor, reference_wav=reference, codec_dir=local_model_path(senses["codec"]),
        speech_tokenizer_dir=local_model_path(senses["speech_tokenizer"])))


@lru_cache(maxsize=1)
def load_affect() -> AffectModel | None:
    model_dir = repo_path(load_config()["senses"]["tone"]["affect_model"])
    if not (model_dir / "model.onnx").exists():
        logger.warning(f"{model_dir} is missing (`make models`): tone of voice without arousal/valence")
        return None
    return AffectModel(model_dir)


@dataclass
class VoiceStages:
    """Everything between audio in and audio out. The browser bot and scripts/voice_smoke.py share it."""

    hearing: MiniCPMHearing
    user_agg: FrameProcessor
    brain: BrainProcessor
    speech: MiniCPMSpeech
    assistant_agg: FrameProcessor

    def pipeline(self, audio_in: FrameProcessor, audio_out: FrameProcessor) -> Pipeline:
        return Pipeline([audio_in, self.hearing, self.user_agg, self.brain, self.speech, audio_out, self.assistant_agg])


def build_stages() -> VoiceStages:
    cfg = load_config()
    model, processor = load_senses()
    hearing = MiniCPMHearing(model=model, processor=processor, unclear_below=cfg["senses"]["hearing"]["unclear_below"],
                             tone=Tone(load_affect()),  # their usual is learned per session
                             listen_for_sounds=cfg["senses"]["hearing"]["listen_for_sounds"])
    brain = BrainProcessor(
        client=BrainClient(),
        stable_prefix=load_stable_prefix(repo_path(cfg["persona"]["character_file"])),
        keep_gpu_warm=cfg["voice"]["keep_gpu_warm"],
        take_readings=hearing.take_readings,
    )
    speech = MiniCPMSpeech(voice=load_voice(), heard=lambda: brain.replying_to,
                           chunk_growth=cfg["senses"]["speech"]["chunk_growth"], speed=cfg["senses"]["speech"]["speed"])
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

    return VoiceStages(hearing, user_agg, brain, speech, assistant_agg)


async def bot(runner_args: RunnerArguments):
    stages = build_stages()
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    worker = PipelineWorker(
        stages.pipeline(transport.input(), transport.output()),
        params=PipelineParams(enable_metrics=True, report_only_initial_ttfb=False),
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        if await stages.brain.warm_up() and load_config()["voice"]["greet_on_connect"]:
            await worker.queue_frame(GreetFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        await worker.cancel()

    logger.info(f"session log: {stages.brain.session.path}")
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


def main() -> None:
    cfg = load_config()
    logger.info("loading MiniCPM-o…")
    load_voice()  # cached: every session shares it
    load_affect()
    if "-t" not in sys.argv and "--transport" not in sys.argv:
        sys.argv += ["-t", "webrtc"]
    if "--host" not in sys.argv:
        sys.argv += ["--host", cfg["transport"]["host"]]
    if "--port" not in sys.argv:
        sys.argv += ["--port", str(cfg["transport"]["port"])]

    from pipecat.runner.run import main as run

    run()


if __name__ == "__main__":
    main()
