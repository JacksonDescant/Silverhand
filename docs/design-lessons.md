# Design lessons

The course proposal's outcome is a working prototype plus documented design lessons: what it takes for an
always-present, embodied, fully local agent to feel like someone present, and where the illusion breaks. Each entry
records what broke the illusion (the user's own words where there are any), what changed, and what it suggests.
Entries are dated; "untested" means the change hasn't been judged in the headset yet. Decisions and numbers are
detailed in `docs/decisions.md`, `docs/avatar-fidelity.md` and `docs/animations.md`.

## Conversation

**Waiting breaks it before anything else does (2026-10-17).** The first headset session's replies took 3.4 s
(median, voice to voice), and the user's first complaint was the slow answers, ahead of how she looked. Three
changes took headset replies to 1.1–1.8 s: a fast transcriber (Parakeet), a shorter end-of-turn wait, and streaming
her voice instead of voicing each sentence whole (decisions rows 25–27).
*Lesson:* timing is the base layer of presence. A good body doesn't survive 3 s silences.

**A robotic voice comes from processing, not just from the model (2026-10-17).** "The voice still just sounds
robotic." The main cause was the 1.2× time-stretch (WSOLA) used to speed her up, which roughened her voiced sounds.
Doing the speed-up inside the speech codec removed that. Sentences joined without a gap, and "…" read aloud as
".. .", were fixed too (decisions row 29).
*Lesson:* audit each stage of a voice pipeline separately. "Faster" and "natural" pull against each other in
the post-processing.

**One mind, not a writer and a reader (2026-10-23).** "Our current setup with two models is not working": Gemma wrote
her words and MiniCPM-o read them aloud, so the voice never chose how to say anything, and the model that heard
them never answered. In a scripted A/B, one model hearing their audio, writing and speaking (MiniCPM-o 4.5 alone,
or Qwen3-Omni alone) started speaking sooner than the two-model pipeline. Qwen also answered how the man in the
recording sounded, not only what he said: "Wait, are you good? You sound kinda down." It costs a weaker brain than
Gemma and, for Qwen, her cloned voice (decisions row 32). Untested live and in the headset.
*Lesson (provisional):* hearing and speaking with the same model that thinks lets tone flow in both directions.
A transcript in the middle drops it, however good each half is.

## Staying present

**An always-present agent has to survive the device's own life cycle (2026-10-17).** Twice the user "couldn't
manage to talk to her". Once, the voice link crashed because the headset paused the app mid-connect while waking;
the other time, the waking headset kept the microphone muted past LiveKit's start-up window, and she received only
silence. Neither failure showed anywhere the user could see: she just stopped listening.
*Lesson:* "always present" is a reliability requirement as much as a behaviour. Silent failures read as her
ignoring you, so the client must detect and recover from them itself (`docs/transport-spike.md`).
The same likely held for her face (2026-10-23): she talked with a still mouth, and the meter her mouth listens to
is left in front of LiveKit's audio filter, hearing only silence, whenever the headset's audio restarts.

**A check that skips the real path proves nothing (2026-10-23).** Her lip-sync passed every test: the Mac's tracks
were right, and the before/after videos looked right. On the headset, her mouth "barely moves… still the before
version": the headset never once started a track, because the step that times them to her voice was only ever tested
on paper. Replaying a real captured session through the headset's own code showed it at once (0% of her voice).
*Lesson:* test the part of the pipeline that actually runs on the device, on recorded real input, and measure what
the user would perceive (lips in time with her voice), not each component's output.

## Embodiment

**Constant eye contact is off-putting (2026-10-17).** "Her looking at the user constantly is off-putting." Gaze
now follows conversational norms: she looks away while thinking and in between, back when she hands over the
turn, and around the room in lulls.
*Lesson:* social gaze needs aversion. A locked-on stare reads as surveillance, not attention.

**Acted animation kills immersion; real conversation motion doesn't (2026-10-17).** "The animations really kill
the immersion." Mixamo's acted idle and talking clips were replaced, for standing, by motion capture of a real
conversation (BEAT), and the user found standing "fine". The canned gesture clips (nod, shrug) were flagged next
and became small motions layered on her bones (untested).
*Lesson:* naturalness comes from real behaviour, not from more animation. Acted motion is legible but reads as
performance.

**A bad interaction with the room is worse than none (2026-10-17).** Sitting on the real couch, fitted from
generic clips, looked "really bad". The proposal's gate applies: keep furniture interaction only if it works in 4
of 5 trials.

**Size matters in a shared room (2026-10-17).** At 1.78 m she was "too tall". She's now 1.65 m.

**The AI should direct her body, not animate it (2026-10-22).** The user wanted the AI to make her movement.
HandProxy (IMWUT 2025) shows the workable split: a language model picks *what* and *at what* from a small vocabulary,
and recorded motion annotated with its phases does the moving. Her brain now chooses gestures and their targets
("point at the window"), the stroke is timed to land on her word rather than start on it, and when she's cut off
every gesture lets go at once, the way a person yields the floor. Generated motion can't yet do this here: nothing
released listens, grounds itself in a real room, and reacts within a few hundred milliseconds on a Mac whose GPU
is already busy. Her point had never actually shown (a left-arm clip on a right-arm layer). Untested in the
headset.
*Lesson (provisional):* a gesture's meaning is in its timing and its target. Who decides it (her, not the user) is
what makes it hers.

**A speaker's rest isn't a listener's rest (2026-10-22).** With real conversation mocap and her chest fixed, she
still "holds her arms up much too often and moves them around whether she's talking or not". The recorded speaker
holds her hands up in front of her the whole time, even in her calmest stretches: a presenter's resting position, not
someone hanging out in a room. Her arms now rest at her sides and come up for some of her phrases.
*Lesson:* for an always-present agent, most of the time is spent not talking, so the idle pose sets the impression.
Mocap of people performing for a recording is never truly idle.

**Jerks read as glitches, not as motion (2026-10-23).** Her head "kind of jerks around from time to time", "pretty
random": a glance at something behind her whipped her head round (over 1,000 degrees a second for a few frames),
and her head twitched with each small eye movement. Each was a few frames at a time, at random moments.
*Lesson:* motion needs limits a body has (how fast a head turns, how far it reaches without turning round), not just
smoothing, or rare edge cases come out as glitches.

**"I'm coming," and she didn't (2026-10-25).** Asked to come over, then to sit on the couch, she said "Alright,
alright. I'm coming" and "Okay, okay. I'm going" and stood still. Her new model writes her words and her body's tags
in one stream, and once a few replies went untagged, it kept talking about moving without writing the move. A rule
that her body does only what her tags say, with a plain example, brought the tags back on 85% of move requests.
*Lesson:* a promise to act that isn't kept breaks presence more than no promise. When speech and action come from one
model, saying and doing must be tied together explicitly, or the speech runs on alone.

## Visual fidelity

**More detail doesn't buy presence on its own (2026-10-17).** On the Quest, her MetaHuman lost detail
("it really just looks bad now"). Fuller hair, a higher-detail face and better textures made her look "much
better", but she still felt "just not right", with an "emotionless face".
*Lesson:* past a basic threshold, a moving face matters more than polygons. Her face now plays a real speaker's
recorded expressions, synced with her body (untested).

**Small artefacts carry weight (2026-10-17).** Pink scalp showing through sparse hair cards was enough to make her
look fake. Denser cards and darkening the scalp under the hair fixed it.
*Lesson:* on a headset, the eye goes to the boundaries: hairline, eyes, mouth.

**Hands read as deformed from a single joint (2026-10-22).** Her thumbs "pushed in" made her hands look deformed,
though only one joint per thumb was wrong: the relaxed pose borrowed from Mixamo retargeted past the thumb's range.
*Lesson:* hands are read as a whole shape. A borrowed pose needs checking on this body, at this joint.

**A completed command is not necessarily a completed movement (2026-11-05, simulator).** Sitting and standing
reported success when the root finished sliding, while the body was still in its transition animation. A new
command could arrive during that unfinished transition. Waiting for the settled animation state made the motor
baseline pass without changing placement offsets. *Lesson:* measure the visible state, not just the movement
command's timer.

**Memory needs a way to correct and forget its evidence (2026-11-05).** Deleting a fact alone leaves the original
conversation searchable. The first local memory implementation links facts to their source turns and removes
those sources on deletion. *Lesson:* remembered details should be inspectable and retractable, including the
route by which they were learned.
