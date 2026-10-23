"""Export the phoneme recognizer her lips are timed by (server/voice/mouth.py) to ONNX, so the server runs it on the
CPU with onnxruntime and needs no PyTorch.

    uv run --no-project --with torch --with transformers --with onnx --with onnxscript \\
        python scripts/export_mouth_model.py models/wav2vec2-ljspeech-gruut

`make models` (scripts/download_models.py) downloads the model and runs this. It writes model.onnx next to the
model's vocab.json: raw 16 kHz audio in (normalised by the caller), CTC logits over its phonemes out, one frame
every 20 ms.
"""

import sys
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return self.model(audio).logits


def main() -> None:
    folder = Path(sys.argv[1])
    model = Wav2Vec2ForCTC.from_pretrained(folder).eval()
    out = folder / "model.onnx"
    seconds = torch.export.Dim("samples", min=1600, max=16000 * 60)
    torch.onnx.export(Logits(model), (torch.zeros(1, 16000),), str(out), input_names=["audio"], output_names=["logits"],
                      dynamic_shapes={"audio": {1: seconds}}, dynamo=True, external_data=False)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
