# Pakka Audio Studio

[![Python tests](https://github.com/Reshinth342/pakka-audio-studio/actions/workflows/tests.yml/badge.svg)](https://github.com/Reshinth342/pakka-audio-studio/actions/workflows/tests.yml) [![Windows installer](https://github.com/Reshinth342/pakka-audio-studio/actions/workflows/windows.yml/badge.svg)](https://github.com/Reshinth342/pakka-audio-studio/actions/workflows/windows.yml)

Clean a voice track, compare it with the original, then export audio or prepare a vertical video. A browser interface brings together microphone capture, drag-and-drop uploads, waveform previews, loudness control, captions and batch processing.

**[Download for Windows x64](https://github.com/Reshinth342/pakka-audio-studio/releases/download/v1.2.0/PakkaAudioStudio-Setup-x64.exe)** · [SHA-256](https://github.com/Reshinth342/pakka-audio-studio/releases/download/v1.2.0/PakkaAudioStudio-Setup-x64.exe.sha256) · [Release notes](https://github.com/Reshinth342/pakka-audio-studio/releases/tag/v1.2.0)

![Choose an audio range, adjust the end and undo a trim](demo.gif)

[Full-size screenshot](preview.png) · [What changed](CHANGELOG.md) · [Contribute](CONTRIBUTING.md)

## Windows x64 installer

[Get the latest Windows release](https://github.com/Reshinth342/pakka-audio-studio/releases/latest) · [Check the build](https://github.com/Reshinth342/pakka-audio-studio/actions/workflows/windows.yml)

1. Download **PakkaAudioStudio-Setup-x64.exe** and its matching **.sha256** file. This is an unsigned community build. Compare the checksum with the output of the following PowerShell command before running it.

   ~~~powershell
   Get-FileHash .\PakkaAudioStudio-Setup-x64.exe -Algorithm SHA256
   ~~~

2. Install for your Windows account. Open **Pakka Audio Studio** in the Start menu. On first launch the app downloads its pinned Python packages from PyPI. Leave the console open. If FFmpeg and ffprobe are missing, the launcher offers to install FFmpeg Essentials using WinGet. Restart the app afterwards.
3. Your browser opens automatically. Keep the console window open while editing. Press Ctrl+C to stop the local server.

To remove the application, use Windows Settings → Apps. User-created files and browser storage may remain. Back up anything you want to keep first.

## Run from source

After installing the prerequisites below, double-click **Start.cmd** in the extracted folder. It creates a local Python environment and installs dependencies on first use or when requirements change. Open the address printed in the terminal. For manual setup, follow the steps below.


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

## Edit and export

- For browser-decodable mono or stereo audio up to 50 MB, drag across the waveform or move the range sliders. Preview, undo or redo the cut. Enhance uses a 44.1 kHz PCM WAV for trimmed audio. The original file stays on your device.
- After processing, select Podcast, YouTube or Instagram in the mixer and re-render. YouTube and Instagram trim silence. For a distinct delayed repeat, set echo reduction to Light and match the delay from 20 to 500 ms. Incorrect settings may introduce artifacts. Leave it off for general room ambience.
- The speech level score starts at 100, deducts four points per LU away from −16 LUFS and subtracts 25 for any clipping. Use your ears to judge the final take.
- Choose Tamil, English or automatic language detection and download SRT. Whisper transcribes the rendered WAV locally. It requires model weights and does not translate.

## Architecture

~~~mermaid
flowchart LR
  A[Browser selection] --> B[FastAPI job]
  B --> C[FFmpeg decode]
  C --> D[Voice processing]
  D --> E[WAV and MP3]
  D --> F[Whisper captions]
~~~

## Processing and privacy

- The server listens on this PC by default. Keep it local. The installer runs on loopback. For phone transfers, use the source version on a trusted private network and configure HOST=0.0.0.0 and a strong PAKKA_PIN in .env before starting. Traffic uses HTTP. Never expose the service to the internet.
- Local files and signing material can persist under uploads, outputs, transfers, assets and .env. Keep these private. Use your own media and voices with permission.
- Whisper downloads model weights on first use. Set WHISPER_DEVICE=cpu and WHISPER_COMPUTE_TYPE=int8 for CPU transcription. Install appropriate fonts for subtitle languages.
- Optional Gemini tools may send media or transcripts to Google and incur charges when configured. Leave GEMINI_API_KEY unset for local voice cleanup. Network speech synthesis and separately installed voice models are optional and outside the basic setup.

## Development

Install pytest in the same environment and run python -m pytest. Media tests create temporary clips and can take several minutes. Live integration tests are excluded by default. If encoding fails, verify both FFmpeg executables are accessible in the same terminal and check free disk space.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Setup appears to pause on first launch | Keep the console open while the private runtime downloads its packages. If a download fails, check the connection and restart. |
| FFmpeg cannot be found | Verify that both ffmpeg and ffprobe are on PATH, then restart the app. |
| The browser did not open | Wait for the server startup message and open [the local studio](http://127.0.0.1:8050/). |
| The transcript is empty | Check the rendered audio for audible speech, choose the spoken language and allow time for the first model download. |

The Windows release check installs the EXE on a clean runner, uploads synthetic audio through the app and verifies the MP3 response. The model integration test requires separate setup.
