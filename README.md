# docs-to-video

Turns documents into narrated explainer videos: MarkItDown reads them (Claude describes images and the pictures in PDF, Word and PowerPoint), Claude writes a storyboard and HTML scenes
(LangGraph), OpenAI or ElevenLabs reads the voice-over, Playwright and ffmpeg render them to MP4. You approve the storyboard and the scenes in the browser,
or let the app approve them; then it stops only when something is wrong. A video can also be made without a voice.
Format (wide, tall, square), length, look, audience, tone, language and voice are chosen in the form.

Needs ffmpeg, uv and the environment variables `ANTHROPIC_API_KEY` and, for the
voice you choose, `OPENAI_API_KEY` or `ELEVENLABS_API_KEY`. `ELEVENLABS_VOICE_ID` selects another ElevenLabs voice
(the preset one comes from their Voice Library, which free accounts cannot use through the API).

OpenAI requires you to tell viewers that the voice is AI-generated.

```sh
uv sync
uv run playwright install chromium
uv run python main.py   # http://127.0.0.1:8000
```

Tests: `uv run pytest`.

```
main.py             starts the app
videomaker/
  server.py         HTTP API, background runs
  graph.py          the pipeline: LangGraph nodes and state
  models.py         Pydantic models: storyboard, the user's answers, API replies
  documents.py      documents to Markdown, pictures described by Claude
  prompts.py        prompts for the storyboard and the scenes
  voice.py          voice-over: OpenAI, ElevenLabs
  render.py         checks HTML scenes and turns them into MP4
  costs.py          records paid calls; holds the prices
  scene_static/     files the generated scenes may load (GSAP); scenes are untrusted, put nothing else here
  web/              the user interface
tests/
projects/           your documents, videos and state.db (not in git)
```
