# Expressive TTS Pipeline

A backend automation system for generating expressive AI voice output
locally.

------------------------------------------------------------------------

## Overview

This project is a backend voice automation pipeline that:

-   Converts audio/video files to high-quality WAV format
-   Analyzes vocal style and emotional tone
-   Generates expressive text-to-speech output locally
-   Eliminates dependency on paid TTS platforms

It is designed for automation workflows, content creation, and backend
voice processing.

------------------------------------------------------------------------

## Features

-   Local TTS generation (no subscription required)
-   Audio/video to WAV conversion
-   Emotion/style-aware voice processing
-   Backend-ready (no UI)
-   Automation-friendly pipeline

------------------------------------------------------------------------

## Tech Stack

- Python
- PyTorch
- Coqui TTS
- Whisper (speech analysis)
- Librosa (audio processing)
- FFmpeg (media conversion)
------------------------------------------------------------------------

## Installation

Before starting, make sure you have FFmpeg installed on your system. Check your device specs to ensure compatibility with the version you plan to use, and do a quick research if needed to match your setup.

1.  Clone the repository: git clone
    https://github.com/your-username/your-repo-name.git

2.  Create a virtual environment: python -m venv venv

3.  Activate the environment:

    -   Windows:  venv\Scripts\activate
    -   macOS/Linux: source venv/bin/activate

4.  Install dependencies: pip install -r requirements.txt

------------------------------------------------------------------------

## Usage

Before running anything, make sure you have prepared the text you want the AI voice to say in `say.txt`. Everything in that file will be used as the script for the voice.

### 1. Using `Convert.py`

- Place the file you want to process inside the `ScriptsConvert/` folder.
- Run `Convert.py`.  
- The processed output will be saved to `TestModel/`.

### 2. Using `youtube-style.py`

- Download the audio or video file you want to analyze.
- Decide which style it should use: `calm`, `dramatic`, or `energetic`.
- Run `youtube-style.py`.  
- The results will be saved to `emotion_database/`.

> You can skip this step if you already have a reference file for style/emotion.

### 3. Using `generate.py`

- Make sure `TestModel/` and `emotion_database/` contain the files you need.
- Run `generate.py`.  
- The generated expressive TTS output will appear in the `Result/` folder.  
- Wait for it to finish, then enjoy your AI-generated voice!

> Tip: If you already have processed files or emotion references, you can skip `Convert.py` and `youtube-style.py` and go straight to `generate.py`.
------------------------------------------------------------------------

## Project Structure

├── emotion_database/\
├── Result/\
├── ScriptsConvert/\
├── TestModel/\
├── YouTubeReference/\
    ├── calm/\
    ├── dramatic/\
    ├── energetic/\
├── Convert.py
├── generate.py
├── youtube-style.py
├── say.txt
└── requirements.txt

------------------------------------------------------------------------

## Why This Project

I built this project to automate voice generation and remove dependency on paid TTS services, while keeping the output expressive and dynamic. It’s also a way for me to gain experience and, honestly, it’s just really fun to work on!

