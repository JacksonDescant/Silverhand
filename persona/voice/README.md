# Her voice

`reference.wav` is the clip MiniCPM-o clones her voice from (`senses.reference_voice` in `server/config.yaml`).

For now it's a placeholder: MiniCPM-o 4.5's own default assistant voice (`assets/HT_ref_audio.wav` in
[openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5), Apache-2.0). It's a 6 s female voice
(median pitch ~247 Hz). The clip is in Mandarin, but she speaks English with it.

To change her voice, replace `reference.wav` with any clean 5–15 s mono recording and restart `make voice`. Never
use a real person's voice without their consent.
