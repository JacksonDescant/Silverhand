"""Voice loop: talk to her from Chrome (`make voice`) or from the headset (`make headset`).

    make server     # the brain, in its own terminal (BRAIN=dense to switch)
    make voice      # then open http://localhost:7860 in Chrome and connect
    make livekit    # headset only: the LiveKit server, in its own terminal
    make headset    # like `make voice`, but reachable from the Quest on the LAN, over LiveKit

Pipeline:
    mic → MiniCPM-o hearing → user turn (Silero VAD + Smart Turn v3.2) → Gemma (brain) → body → MiniCPM-o voice → speaker

The headset asks the runner for a session (POST /start {"transport": "livekit"}), gets back a LiveKit url and
token, and joins the room the bot is in. Its data-channel messages (protocol/README.md) go to the body stage
(server/voice/body.py), which sends her intents back. The browser client never says hello, so it gets no body.

Gemma writes every word; MiniCPM-o only hears and speaks. `--omni minicpm|qwen` (`make omni MODEL=…`) puts one
model in place of all three instead: it hears their audio, writes and speaks (server/voice/omni.py). Chrome's echo cancellation keeps her voice from the
laptop speakers out of the mic, so interruptions work without headphones. She greets you when you connect.
Each turn (what she heard, what she said, timings) is logged to data/sessions/<start time>.jsonl, and its
timings to data/metrics/voice-<brain profile>.jsonl (`make bench`).
"""

import asyncio
import os
import socket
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
from pipecat.runner.types import LiveKitRunnerArguments, RunnerArguments
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.livekit.transport import LiveKitParams, LiveKitTransport
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from server.body.world import WorldState
from server.brain.client import BrainClient
from server.brain.prompt import load_stable_prefix
from server.config import load_config, local_model_path, repo_path, senses_model_dir
from server.voice import minicpm, mlx_thread, mouth, omni
from server.voice.body import BodyBridge
from server.voice.brain import BrainProcessor, GreetFrame
from server.voice.hearing import Hearing, load_parakeet, minicpm_ears, parakeet_ears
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


def ears() -> dict:
    """The configured transcriber (senses.hearing.engine) as Hearing's arguments."""
    hearing = load_config()["senses"]["hearing"]
    engine = hearing["engine"]
    if engine == "parakeet":
        model_dir = local_model_path(hearing["parakeet"]["model"])
        if not model_dir.exists():
            sys.exit(f"{model_dir} is missing: run `make models`")
        return {"ears": parakeet_ears(load_parakeet(model_dir)), "engine": "parakeet-tdt-0.6b-v2",
                "unclear_below": hearing["parakeet"]["unclear_below"]}
    if engine == "minicpm":
        model, processor = load_senses()
        return {"ears": minicpm_ears(model, processor, hearing["minicpm"]["listen_for_sounds"]), "engine": "MiniCPM-o-4_5",
                "unclear_below": hearing["minicpm"]["unclear_below"]}
    sys.exit(f"unknown senses.hearing.engine {engine!r}: parakeet or minicpm")


@lru_cache(maxsize=1)
def load_lips() -> mouth.Recogniser | None:
    """The phoneme recogniser her lips are timed by (server/voice/mouth.py), shared by every session."""
    lips = load_config()["senses"]["mouth"]
    model_dir = local_model_path(lips["model"])
    if not (model_dir / "model.onnx").exists():
        logger.warning(f"{model_dir}/model.onnx is missing (`make models`): her lips follow only her loudness")
        return None
    return mouth.Recogniser(model_dir, threads=lips["threads"])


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

    hearing: Hearing
    user_agg: FrameProcessor
    brain: BrainProcessor
    body: BodyBridge
    speech: MiniCPMSpeech | None  # None: the brain speaks for itself (omni qwen)
    assistant_agg: FrameProcessor

    def pipeline(self, audio_in: FrameProcessor, audio_out: FrameProcessor) -> Pipeline:
        stages = [audio_in, self.hearing, self.user_agg, self.brain, self.body, self.speech, audio_out,
                  self.assistant_agg]
        return Pipeline([stage for stage in stages if stage is not None])


def turn_aggregators(cfg: dict) -> tuple[FrameProcessor, FrameProcessor]:
    """The user turn (Silero VAD + Smart Turn v3.2) and her side of it."""
    vad, turn = cfg["turn"]["vad"], cfg["turn"]["smart_turn"]
    return LLMContextAggregatorPair(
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


def speech_stage(heard) -> MiniCPMSpeech:
    cfg = load_config()
    speech_cfg, lips = cfg["senses"]["speech"], cfg["senses"]["mouth"]
    return MiniCPMSpeech(voice=load_voice(), heard=heard, chunk_growth=speech_cfg["chunk_growth"],
                         first_chunk_min=speech_cfg["first_chunk_min"], speed=speech_cfg["speed"],
                         pace=speech_cfg["pace"], sentence_gap=speech_cfg["sentence_gap"],
                         lips=load_lips(), lips_fps=lips["fps"], lips_lead=lips["lead"])


def connect(brain: BrainProcessor, assistant_agg: FrameProcessor) -> None:
    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        brain.assistant_turn_stopped(message.content, message.interrupted)


def build_stages() -> VoiceStages:
    cfg = load_config()
    hearing = Hearing(**ears(), tone=Tone(load_affect()))  # their usual is learned per session
    world = WorldState()
    brain = BrainProcessor(
        client=BrainClient(),
        stable_prefix=load_stable_prefix(repo_path(cfg["persona"]["character_file"])),
        keep_gpu_warm=cfg["voice"]["keep_gpu_warm"],
        take_readings=hearing.take_readings,
        body_context=world.context,
    )
    body = BodyBridge(world=world, cfg=cfg["body"], log_path=brain.session.path.with_suffix(".body.jsonl"))
    speech = speech_stage(lambda: brain.replying_to)
    user_agg, assistant_agg = turn_aggregators(cfg)
    connect(brain, assistant_agg)
    return VoiceStages(hearing, user_agg, brain, body, speech, assistant_agg)


def build_omni_stages(which: str) -> VoiceStages:
    """One model hears, writes and speaks (server/voice/omni.py). Parakeet transcribes only for the log."""
    cfg = load_config()
    hearing = omni.OmniEars(**ears())
    world = WorldState()
    brain = omni.OmniProcessor(omni=omni.load(which), ears=hearing,
                               stable_prefix=omni.load_omni_prefix(repo_path(cfg["persona"]["character_file"])))
    body = BodyBridge(world=world, cfg=cfg["body"], log_path=brain.session.path.with_suffix(".body.jsonl"))
    speech = speech_stage(lambda: brain.replying_to) if which == "minicpm" else None
    user_agg, assistant_agg = turn_aggregators(cfg)
    connect(brain, assistant_agg)
    return VoiceStages(hearing, user_agg, brain, body, speech, assistant_agg)


def make_transport(runner_args: RunnerArguments):
    """LiveKit for the headset, SmallWebRTC for the browser. Returns (transport, uses the RTVI client protocol)."""
    if isinstance(runner_args, LiveKitRunnerArguments):
        params = LiveKitParams(audio_in_enabled=True, audio_out_enabled=True)
        return LiveKitTransport(url=runner_args.url, token=runner_args.token, room_name=runner_args.room_name,
                                params=params), False
    params = TransportParams(audio_in_enabled=True, audio_out_enabled=True)
    return SmallWebRTCTransport(webrtc_connection=runner_args.webrtc_connection, params=params), True


OMNI = os.environ.get("SILVERHAND_OMNI", "")  # set by --omni, read again in each session


async def bot(runner_args: RunnerArguments):
    stages = build_omni_stages(OMNI) if OMNI else build_stages()
    transport, rtvi = make_transport(runner_args)
    worker = PipelineWorker(
        stages.pipeline(transport.input(), transport.output()),
        params=PipelineParams(enable_metrics=True, report_only_initial_ttfb=False),
        enable_rtvi=rtvi,  # the browser's prebuilt client speaks RTVI; the headset speaks protocol/README.md
    )

    @transport.event_handler("on_app_message")
    async def on_app_message(transport, message, sender):
        await stages.body.handle_client_message(message)

    greeted = False

    async def greet():
        nonlocal greeted
        if greeted:
            return
        greeted = True
        warm = await stages.brain.warm_up()
        if not rtvi:  # the headset says hello and sends the room right after joining; greet with the room known
            for _ in range(30):
                if stages.body.world.anchors:
                    break
                await asyncio.sleep(0.1)
        if warm and load_config()["voice"]["greet_on_connect"]:
            await worker.queue_frame(GreetFrame())

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        await greet()

    if not rtvi:  # LiveKit: if the headset joined the room before the bot, only this one fires
        @transport.event_handler("on_first_participant_joined")
        async def on_first_participant(transport, participant_id):
            await greet()

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        await worker.cancel()

    logger.info(f"session log: {stages.brain.session.path}")
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


def lan_ip() -> str:
    """This Mac's address on the local network (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def setup_headset() -> str:
    """Point Pipecat's runner at the local LiveKit server. Returns the address the headset should use."""
    livekit = load_config()["transport"]["livekit"]
    host = lan_ip() if livekit["host"] == "auto" else livekit["host"]
    os.environ.setdefault("LIVEKIT_URL", f"ws://{host}:{livekit['port']}")
    os.environ.setdefault("LIVEKIT_API_KEY", livekit["api_key"])
    os.environ.setdefault("LIVEKIT_API_SECRET", livekit["api_secret"])
    return host


def main() -> None:
    global OMNI
    cfg = load_config()
    headset = "--headset" in sys.argv
    if headset:
        sys.argv.remove("--headset")
    if "--omni" in sys.argv:
        i = sys.argv.index("--omni")
        OMNI = os.environ["SILVERHAND_OMNI"] = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        host = setup_headset()
        logger.info(f"headset: POST http://{host}:{cfg['transport']['port']}/start {{\"transport\": \"livekit\"}}"
                    f" (LiveKit at {os.environ['LIVEKIT_URL']}; run `make livekit` first)")
    if OMNI:
        logger.info(f"loading {OMNI} (omni: one model hears, writes and speaks)…")
        omni.load(OMNI)
        if OMNI == "minicpm":
            load_voice()
    else:
        logger.info("loading MiniCPM-o…")
        load_voice()  # cached: every session shares it
        load_affect()
    ears()  # loads the transcriber now rather than on the first connect
    if not headset and "-t" not in sys.argv and "--transport" not in sys.argv:
        sys.argv += ["-t", "webrtc"]  # browser only; the headset mode serves both
    if "--host" not in sys.argv:
        sys.argv += ["--host", "0.0.0.0" if headset else cfg["transport"]["host"]]
    if "--port" not in sys.argv:
        sys.argv += ["--port", str(cfg["transport"]["port"])]

    from pipecat.runner.run import main as run

    run()


if __name__ == "__main__":
    main()
