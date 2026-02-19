import subprocess
import sys
from pathlib import Path

# XTTS-v2 friendly reference audio format (widely recommended)
SAMPLE_RATE = "22050"          # 22050 Hz is optimal for conditioning/reference clips
CHANNELS = "1"                 # Mono
BIT_DEPTH = "s16"              # 16-bit signed PCM

# Input folder with your original audio files (mp3, m4a, etc.)
INPUT_FOLDER = Path("ScriptsConvert")

# Output folder where all WAVs will be saved (for XTTS speaker_wav)
OUTPUT_FOLDER = Path("TestModel")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {
    ".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".flac", ".wav"
}


def convert_to_wav(input_path: Path, output_path: Path):
    """Convert any supported audio to 22050 Hz mono 16-bit WAV using FFmpeg."""
    if output_path.exists():
        print(f"⏭️  Skipped (already exists): {output_path.name}")
        return

    cmd = [
        "ffmpeg",
        "-y",                       # Overwrite if needed (but we check existence above)
        "-i", str(input_path),
        "-ar", SAMPLE_RATE,         # Sample rate
        "-ac", CHANNELS,            # Mono
        "-sample_fmt", BIT_DEPTH,   # 16-bit PCM
        "-loglevel", "error",       # Quiet output except errors
        str(output_path)
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"✅ Converted: {input_path.name} → {output_path.name}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to convert {input_path.name}: {e}")
    except FileNotFoundError:
        print("❌ FFmpeg not found! Please install FFmpeg and add it to your PATH.")
        sys.exit(1)


def process_folder():
    print(f"Scanning input folder: {INPUT_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}\n")

    converted_count = 0
    skipped_count = 0
    failed_count = 0

    # Walk through all files recursively
    for file_path in INPUT_FOLDER.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            # Keep original stem, force .wav extension
            relative = file_path.relative_to(INPUT_FOLDER)
            output_name = relative.with_suffix(".wav")
            output_path = OUTPUT_FOLDER / output_name

            # Create subfolders in output if input had any structure
            output_path.parent.mkdir(parents=True, exist_ok=True)

            convert_to_wav(file_path, output_path)

            if output_path.exists():
                converted_count += 1
            else:
                failed_count += 1
        elif file_path.is_file():
            skipped_count += 1  # Not a supported audio file

    print("\nConversion summary:")
    print(f"  Converted: {converted_count}")
    print(f"  Skipped (already exist or not audio): {skipped_count}")
    print(f"  Failed: {failed_count}")
    print(f"All done! Your XTTS reference clips are ready in: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    if not INPUT_FOLDER.exists():
        print(f"Input folder not found: {INPUT_FOLDER}")
        sys.exit(1)

    process_folder()