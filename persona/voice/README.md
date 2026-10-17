# Her voice

`reference.wav` is the clip MiniCPM-o clones her voice from (`senses.reference_voice` in `server/config.yaml`).

It's speaker **p056** from Meta's [EARS dataset](https://github.com/facebookresearch/ears_dataset): a real woman,
18–25, native American English, recorded in a studio for speech research and released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which allows personal, non-commercial use with
attribution. The clip is the 10 s cut of her unscripted `freeform_speech_01.wav` from
[kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices) (`ears/p056/`). The user picked it on 2026-10-16
from 13 young women in EARS, after hearing each voice say her lines.

To change her voice, replace `reference.wav` with another clean 5–15 s mono recording and restart `make voice`.
Only use a recording whose speaker agreed to this kind of use.
