import sys
import torch
import librosa
import numpy as np
import json
from pathlib import Path
import soundfile as sf

# Fix whisper import conflict
try:
    import openai.whisper as whisper
except ImportError:
    try:
        import whisper
    except Exception as e:
        print("❌ Whisper import failed. Install with: pip install openai-whisper")
        print(f"Error: {e}")
        sys.exit(1)

class EmotionExtractor:
    """
    Extract prosody patterns (pitch, energy, rhythm) from YouTube videos OR audio files.
    NO voice cloning - just emotion patterns!
    """
    
    def __init__(self):
        print("🎙️ Loading Whisper model...")
        try:
            self.whisper_model = whisper.load_model("base")
            print("✅ Whisper model loaded")
        except Exception as e:
            print(f"❌ Failed to load Whisper: {e}")
            sys.exit(1)
        
    def extract_audio_from_video(self, video_path, output_path="temp_audio.wav"):
        """Extract audio from video file."""
        try:
            from moviepy.editor import VideoFileClip
        except ImportError:
            print("❌ moviepy not installed. Install with: pip install moviepy")
            return None
        
        try:
            print(f"  🔊 Extracting audio from video...")
            video = VideoFileClip(str(video_path))
            video.audio.write_audiofile(output_path, fps=22050, logger=None, verbose=False)
            video.close()
            return output_path
        except Exception as e:
            print(f"  ❌ Error extracting audio: {e}")
            return None
    
    def prepare_audio(self, file_path):
        """Prepare audio for analysis."""
        file_path = Path(file_path)
        
        video_extensions = ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv']
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac']
        
        if file_path.suffix.lower() in video_extensions:
            print(f"  🎥 Detected video file: {file_path.suffix}")
            audio_path = self.extract_audio_from_video(file_path)
            return audio_path, True
        
        elif file_path.suffix.lower() in audio_extensions:
            print(f"  🎵 Detected audio file: {file_path.suffix}")
            return str(file_path), False
        
        else:
            print(f"  ⚠️ Unsupported file format: {file_path.suffix}")
            return None, False
    
    def analyze_prosody(self, audio_path):
        """Extract emotion markers."""
        print("  📊 Analyzing emotion patterns...")
        
        y, sr = librosa.load(audio_path, sr=22050)
        
        # Pitch analysis
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=75, fmax=600)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        pitch_mean = np.mean(pitch_values) if pitch_values else 0
        pitch_std = np.std(pitch_values) if pitch_values else 0
        pitch_range = (np.max(pitch_values) - np.min(pitch_values)) if pitch_values else 0
        
        # Energy analysis
        rms = librosa.feature.rms(y=y)[0]
        energy_mean = np.mean(rms)
        energy_std = np.std(rms)
        
        try:
            energy_peaks = len(librosa.util.peak_pick(
                rms, pre_max=3, post_max=3, pre_avg=3, 
                post_avg=5, delta=0.01, wait=10
            ))
        except:
            energy_peaks = 0
        
        # Rhythm analysis
        try:
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        except:
            tempo = 120
        
        # Pause detection
        intervals = librosa.effects.split(y, top_db=30)
        pauses = []
        for i in range(len(intervals) - 1):
            pause_duration = (intervals[i+1][0] - intervals[i][1]) / sr
            if pause_duration > 0:
                pauses.append(pause_duration)
        
        avg_pause = np.mean(pauses) if pauses else 0
        
        prosody = {
            "pitch_mean": float(pitch_mean),
            "pitch_variation": float(pitch_std),
            "pitch_range": float(pitch_range),
            "energy_level": float(energy_mean),
            "energy_variation": float(energy_std),
            "energy_peaks": int(energy_peaks),
            "tempo": float(tempo),
            "avg_pause_duration": float(avg_pause),
            "total_pauses": len(pauses)
        }
        
        print(f"  📈 Prosody stats:")
        print(f"     Pitch variation: {prosody['pitch_variation']:.2f}")
        print(f"     Energy peaks: {prosody['energy_peaks']}")
        print(f"     Tempo: {prosody['tempo']:.1f} BPM")
        print(f"     Avg pause: {prosody['avg_pause_duration']:.2f}s")
        
        return prosody
    
    def transcribe_with_timing(self, audio_path):
        """Get text + word timing."""
        print("  📝 Transcribing...")
        
        try:
            result = self.whisper_model.transcribe(
                audio_path, word_timestamps=True, verbose=False
            )
            
            word_timings = []
            for segment in result['segments']:
                if 'words' in segment:
                    for word in segment['words']:
                        word_timings.append({
                            'word': word['word'].strip(),
                            'start': word['start'],
                            'end': word['end']
                        })
            
            return result['text'], word_timings
        except Exception as e:
            print(f"  ⚠️ Transcription warning: {e}")
            return "", []
    
    def create_emotion_profile(self, file_path, profile_name, category="energetic"):
        """Create reusable emotion profile."""
        print(f"\n🎬 Processing: {Path(file_path).name}")
        
        audio_path, is_temp = self.prepare_audio(file_path)
        if not audio_path:
            print("  ❌ Failed to prepare audio")
            return None
        
        prosody = self.analyze_prosody(audio_path)
        text, timings = self.transcribe_with_timing(audio_path)
        
        profile = {
            "name": profile_name,
            "category": category,
            "source": Path(file_path).name,
            "prosody": prosody,
            "sample_text": text[:500] if text else "",
            "word_count": len(timings),
            "duration": timings[-1]['end'] if timings else 0
        }
        
        output_dir = Path("emotion_database")
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / f"{category}_{profile_name}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(profile, f, indent=2)
        
        print(f"  ✅ Saved: {output_file.name}")
        
        if is_temp:
            try:
                Path(audio_path).unlink(missing_ok=True)
            except:
                pass
        
        return profile
    
    def batch_process(self, media_folder, category="energetic"):
        """Process multiple files."""
        video_extensions = ["*.mp4", "*.mkv", "*.avi", "*.mov", "*.webm", "*.flv"]
        audio_extensions = ["*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.aac"]
        
        all_extensions = video_extensions + audio_extensions
        media_files = []
        
        for ext in all_extensions:
            media_files.extend(Path(media_folder).glob(ext))
        
        if not media_files:
            print(f"❌ No media files found in {media_folder}")
            return []
        
        print(f"\n📂 Found {len(media_files)} files in {media_folder}")
        
        profiles = []
        for i, media_file in enumerate(media_files, 1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(media_files)}] Processing...")
            profile_name = media_file.stem.replace(" ", "_").replace("-", "_")
            
            try:
                profile = self.create_emotion_profile(str(media_file), profile_name, category)
                if profile:
                    profiles.append(profile)
            except Exception as e:
                print(f"  ❌ Error: {e}")
                import traceback
                traceback.print_exc()
        
        return profiles
    
    def process_all_categories(self):
        """
        🆕 Process ALL emotion categories automatically!
        """
        base_folder = Path("YouTubeReference")
        
        if not base_folder.exists():
            print(f"❌ Folder '{base_folder}' does not exist!")
            print("\n📋 Create this structure:")
            print("   YouTubeReference/")
            print("   ├── energetic/")
            print("   ├── calm/")
            print("   └── dramatic/")
            sys.exit(1)
        
        # Find all category folders
        categories = [d.name for d in base_folder.iterdir() if d.is_dir()]
        
        if not categories:
            print(f"❌ No category folders found in {base_folder}")
            sys.exit(1)
        
        print(f"\n📂 Found {len(categories)} categories: {', '.join(categories)}\n")
        
        all_profiles = []
        
        for category in categories:
            print(f"\n{'='*60}")
            print(f"🎭 PROCESSING CATEGORY: {category.upper()}")
            print(f"{'='*60}")
            
            category_folder = base_folder / category
            profiles = self.batch_process(str(category_folder), category)
            all_profiles.extend(profiles)
            
            print(f"\n✅ {category}: Created {len(profiles)} profiles")
        
        return all_profiles


# ============ USAGE ============

if __name__ == "__main__":
    print("="*60)
    print("🎭 EMOTION EXTRACTOR - YouTube Style Transfer")
    print("   Supports: Video (mp4, mkv, etc.) + Audio (wav, mp3, etc.)")
    print("="*60)
    
    extractor = EmotionExtractor()
    
    # 🆕 PROCESS ALL CATEGORIES AT ONCE
    all_profiles = extractor.process_all_categories()
    
    print("\n" + "="*60)
    print(f"✅ COMPLETED! Created {len(all_profiles)} total emotion profiles")
    print("📁 Check emotion_database/ folder")
    print("="*60)
    
    # Summary by category
    if all_profiles:
        from collections import Counter
        category_counts = Counter(p['category'] for p in all_profiles)
        
        print(f"\n📊 Breakdown by category:")
        for category, count in category_counts.items():
            print(f"   • {category}: {count} profiles")