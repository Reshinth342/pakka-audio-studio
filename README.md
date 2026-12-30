# Pakka Audio Studio

Clean a voice track, compare it with the original, then export audio or prepare a vertical video. A browser interface brings together microphone capture, drag-and-drop uploads, waveform previews, loudness control, captions and batch processing.

![Pakka Audio Studio desktop editor](preview.png)

## Start on Windows

Install **Python 3.11** and **FFmpeg** with ffprobe, libx264 and libass on PATH. Download the repository ZIP, extract it and open PowerShell in the folder containing run.py.

~~~powershell
ffmpeg -version
ffprobe -version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

Open [Pakka Audio Studio](http://127.0.0.1:8050). Keep the terminal open during processing. Press Ctrl+C to stop.

## Try a first export

Record a few seconds of speech or drop a WAV into the studio. Keep the default voice cleanup settings and AI effects off. Process the clip, compare the original and enhanced tracks, then download the result. No API key is required for this workflow.

## Processing and privacy

- The server listens on this PC by default. Keep it local. For optional phone transfer on a trusted private network only, configure HOST=0.0.0.0 and a strong PAKKA_PIN in .env before starting. Traffic uses HTTP. Never expose the service to the internet.
- Local files and signing material can persist under uploads, outputs, transfers, assets and .env. Keep these private. Use your own media and voices with permission.
- Whisper downloads model weights on first use. Set WHISPER_DEVICE=cpu and WHISPER_COMPUTE_TYPE=int8 for CPU transcription. Install appropriate fonts for subtitle languages.
- Optional Gemini tools may send media or transcripts to Google and incur charges when configured. Leave GEMINI_API_KEY unset for local voice cleanup. Network speech synthesis and separately installed voice models are optional and outside the basic setup.

## Development

Install pytest in the same environment and run python -m pytest. Media tests create temporary clips and can take several minutes. Live integration tests are excluded by default. If encoding fails, verify both FFmpeg executables are accessible in the same terminal and check free disk space.
