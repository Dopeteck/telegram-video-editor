# Telegram Video Editor

A **separate post-processing system** for finished clips produced by Chopify. It turns an already-rendered MP4 into a more deliberate short-form edit using local AI, licensed/owned B-roll, readable captions, and FFmpeg.

> **Isolation rule:** this repository does not modify, call, dispatch, or depend on `Dopeteck/telegram-video-clipper` workflows. The clipper remains the source of the original clips. This editor reads a completed R2 object and writes a new file under `edited/`; it never overwrites the original.

## First version

- Manual GitHub Actions trigger; no automatic coupling to the clipper.
- Reads a completed clip from the existing private R2 bucket.
- Transcribes speech locally with Faster-Whisper (no paid transcription API). Speech is optional: clips with no dialogue, including music, gameplay and silent demonstrations, continue through a visual-only planning path and do not receive invented captions or spoken-word graphics.
- Uses local Ollama model `qwen3:4b-instruct-2507-q4_K_M` as an **adaptive Editorial Director**. It combines the transcript with visual observations to classify content (gaming, sports, tutorials, education, business, news, interviews, vlogs, travel, music, products, entertainment, documentary, or other), choose a visual mode and energy level, and plan edits even when the B-roll library is empty.
- Inspects up to six sampled frames with local vision model `qwen3-vl:2b`, including content type and visual-format signals; detects scene changes with FFmpeg; and samples face positions locally with OpenCV. Visual descriptions and face observations are passed to the editorial planner and stored in the manifest.
- Can render transcript-grounded **impact, statistic, quote and step graphics**. The content profile changes the colour palette, layout, hierarchy and typography sizing instead of applying one universal graphic treatment. On-screen headline and detail text must match spoken words at the proposed timestamps; unsupported or mistimed graphics are rejected.
- Selects B-roll **only** from an asset catalogue whose entries record a source, licence, and `rights_verified: true`.
- Uses B-roll only when its catalogue description/tags match at least two distinctive concepts in an exact, time-aligned transcript quote. Landscape footage is shown in full over a blurred background instead of being center-cropped. Automatic zooms are limited to one subtle emphasis move; a weak visual cue is rejected.
- Detects likely burned-in subtitles with Tesseract OCR. In `auto` mode it preserves existing captions and adds new ones only when no existing text is detected; uncertain OCR fails safe and preserves the source.
- When captions are needed, uses Faster-Whisper word timestamps to render short karaoke-style caption beats with an active-word highlight and safe frame margins. It also normalises dialogue loudness and uploads a separate MP4 plus an edit-plan JSON manifest.
- Adds an optional `podcast_monochrome` treatment for interviews: preserves native portrait footage unless a clearly bounded landscape panel with a plausible 1.2–2.2 aspect ratio is detected inside blurred padding. It crops only when every detected face/head box fits within the horizontal and vertical crop boundaries with safety margin. If panel detection is ambiguous, a face is missing, or any speaker cannot fit, it preserves the full portrait canvas or contains the complete landscape source on a blurred 9:16 background. It never guesses a centre crop. The treatment applies restrained monochrome and compact uppercase phrase captions without decorative overlays.
- Adds a dedicated `viral_shortform` preset that compares the full transcript and selects one honest, high-retention moment with a strong hook, a distinct/useful/emotional insight, a coherent standalone arc, and a payoff. It keeps a single continuous 35–60 second passage at safe sentence boundaries, preserving natural pauses and conversational delivery rather than introducing extra jump cuts. **Every short-form selection now receives an independent story-arc audit** of the final aligned passage: the opening must introduce an understandable topic, the middle must materially develop that same idea, and the ending must resolve it or deliver a natural payoff. Exact, time-checked transcript evidence is required for all three stages; a grammatically complete but context-dependent or prematurely ended excerpt is rejected rather than exported. Campaign cuts still receive their separate campaign-relevance audit after the story-arc check. The **full editorial director** remains available for rights-cleared, transcript-matched B-roll, transcript-grounded callouts and motion graphics, plus the selected visual treatment. Automatic punch-ins, zooms, face-tracking, and crop movement are disabled. A single static opening title appears for 2.8 seconds in the upper safe area, and `auto` caption mode preserves existing burned-in subtitles to avoid duplicates. No campaign brief is required.
- Keeps the separate `social_shortform` campaign preset intact. The operator supplies the campaign objective, target audience, key messages/themes, excluded topics, and desired CTA in plain language. The local planner selects a continuous passage that directly serves that brief; a second, independent local-model compliance pass reviews only the selected timestamped transcript and rejects weak, tangential, or unsupported relevance. The system fails closed when no suitable passage exists instead of choosing an unrelated best-available cut. Deterministic boundary checks also reject lowercase continuation fragments (including split domain endings such as `.com`) and unfinished pause endings. It outputs a separate 35–60 second export.
- Delivers the edited result into Telegram automatically when Telegram secrets are configured.

If the B-roll catalogue is missing or empty, the local AI planner can still choose a content profile, designed transcript-grounded graphics, useful punch-ins and callouts. It does not invent footage or download random stock video. In the manual workflow, `caption_mode` defaults to `auto`; `preserve` never adds subtitles, and `force` is only for a source known to have no burned-in captions.

## Workflow

1. A clip is produced by the existing clipper and uploaded to R2 under `jobs/<job_id>/<filename>.mp4`.
2. Open **Actions → Edit finished clip → Run workflow** in this repository.
3. Enter the exact R2 object key in `clip_key`. Choose `visual_treatment=auto` to let the local editorial planner select a style, or force `podcast_monochrome` for an interview/podcast clip. Choose `edit_preset=viral_shortform` to automatically select the strongest self-contained 35–60 second moment and then apply the full editorial treatment. Choose `edit_preset=social_shortform` for a campaign-specific cut; that mode still requires a campaign brief with the goal, audience, key messages/themes, exclusions, and CTA.
4. The editor transcribes, plans, renders, and writes a new result to `edited/<workflow_run_id>/`.
5. The local vision model inspects sampled frames, while FFmpeg detects scene changes and OpenCV samples face positions. The Editorial Director combines the transcript and visual observations to choose a content profile, visual mode and energy level.
6. The director may propose contextual B-roll, a restrained face-aware punch-in, simple exact-phrase callouts, and designed impact/stat/quote/step graphics. Deterministic validation rejects unsafe timestamps, invented B-roll IDs, unspoken graphic text, mistimed phrases and overlapping graphics.
7. The renderer checks for source subtitles before adding any new captions, applies the selected visual treatments, and normalises dialogue loudness.
8. If Telegram secrets are configured, the editor sends the MP4 to your Telegram chat. Files within 49 MB are sent as native Telegram videos. Larger files arrive as a private download button with a 24-hour signed R2 URL.
9. The original clip remains unchanged.

## Repository secrets

Add these secrets in **Settings → Secrets and variables → Actions**:

**R2 access**
- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`

**Telegram delivery**
- `TELEGRAM_BOT_TOKEN`: the token for your existing Telegram bot (the same bot configured in your Cloudflare Worker).
- `TELEGRAM_CHAT_ID`: your private Telegram chat ID, or an authorized channel/group ID.

For delivery to a private chat, open your bot and send `/start` once so Telegram permits the bot to message you. If Telegram secrets are not configured, the edit still completes and remains in R2, but no Telegram message is sent.

The R2 credentials need permission to read completed clips and B-roll assets, and write under the `edited/` prefix. Do not paste credentials into workflow inputs, code, issues, or chat.

### Campaign brief example

Each social campaign run can use a different brief. For example:

```text
Campaign: Social Media Justice
Goal: Raise awareness of how engagement-driven social platforms can harm young people's wellbeing.
Audience: Young people, parents, educators, and policymakers.
Must communicate: addictive design, attention/reward loops, effects on young people, or platform accountability.
Exclude: company acquisition history, stock prices, unrelated product launches, and finance tangents unless directly connected to the campaign goal.
CTA: Encourage healthier platform design and informed discussion about young people's online wellbeing.
```

For another campaign, replace the content with that campaign's own goal, audience, messages, exclusions, and CTA. The editor does not contain a hard-coded Social Media Justice topic.

## B-roll catalogue

Upload a JSON catalogue to R2 at `broll/catalog.json`. Start from [broll/catalog.example.json](broll/catalog.example.json). Each entry needs a unique ID, a key under `broll/`, a description, tags, a source URL, a licence note, and `rights_verified: true` only after you have checked the actual usage rights. Upload the matching video file to the specified key.

## Local development

Python 3.11+, FFmpeg (with the `subtitles` filter), and Ollama are required for a full render.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
pytest
```

The R2 workflow is manual-only. No clip-processing run is started by a push or pull request.

## Quality roadmap

1. **Adaptive director foundation:** cross-genre content profiling, transcript-grounded graphic moments, content-specific colour/layout systems, evidence-backed B-roll, careful punch-ins, subtitle preservation, and local visual analysis.
2. **Next visual pass:** genuinely animated motion-design components, more reliable subject/object tracking, screen-region understanding for tutorials, scene-aware pacing and cut timing, richer sports/gameplay/action cues, and a preview/approval step.
3. Curated rights-cleared B-roll, sound effects and music with asset-level usage records.
4. Review UX: compare original and edited versions, approve/reject before publishing.
5. Optional automation only after repeatable quality reviews; the clipper stays unchanged.

Editing can improve clarity, retention, and originality, but cannot guarantee recommendation reach or monetization. The source clip and every added asset still need appropriate rights and meaningful editorial value.
