from TTS.api import TTS
import torch
from datetime import datetime
from pathlib import Path
import sys
import time
import wave
import glob
import os
import json
import random
import re

torch.manual_seed(42)

class EmotionalVoiceGenerator:
    """
    Generate speech with YOUR voice + emotions from YouTube videos.
    """
    
    def __init__(self, reference_folder="TestModel"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Using device: {self.device.upper()}")
        
        # Load TTS model
        print("🎙️ Loading TTS model...")
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        
        # Load voice references
        self.reference_clips = self.load_reference_clips(reference_folder)
        
    def split_audio_file(self, wav_file, output_folder, segment_duration=5):
        """Split a WAV file into multiple segments."""
        try:
            from pydub import AudioSegment
        except ImportError:
            print("⚠️  pydub not installed. Installing now...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pydub"])
            from pydub import AudioSegment
        
        print(f"\n✂️  Splitting {os.path.basename(wav_file)} into {segment_duration}s segments...")
        
        audio = AudioSegment.from_wav(wav_file)
        duration_ms = len(audio)
        segment_ms = segment_duration * 1000
        
        segments = []
        segment_count = 0
        
        for start_ms in range(0, duration_ms, segment_ms):
            end_ms = min(start_ms + segment_ms, duration_ms)
            segment = audio[start_ms:end_ms]
            
            # Only save segments that are at least 3 seconds
            if len(segment) >= 3000:
                segment_count += 1
                output_path = Path(output_folder) / f"split_segment_{segment_count}.wav"
                segment.export(output_path, format="wav")
                segments.append(str(output_path))
                print(f"  ✓ Created: {output_path.name} ({len(segment)/1000:.1f}s)")
        
        return segments
    
    def load_reference_clips(self, folder, min_duration=3, max_duration=20):
        """Load YOUR voice samples - works with ANY number of files and ANY length."""
        if not os.path.exists(folder):
            raise ValueError(f"❌ Folder '{folder}' does not exist!")
        
        wav_files = glob.glob(os.path.join(folder, "*.wav"))
        # Filter out previously split segments to avoid duplicates
        wav_files = [f for f in wav_files if not os.path.basename(f).startswith("split_segment_")]
        wav_files = sorted(wav_files)
        
        if not wav_files:
            raise ValueError(f"❌ No .wav files found in '{folder}'!")
        
        valid_clips = []
        files_to_split = []
        
        print("\n📂 Loading reference clips...")
        for f in wav_files:
            try:
                with wave.open(f, 'rb') as wav:
                    duration = wav.getnframes() / wav.getframerate()
                    
                    if min_duration <= duration <= max_duration:
                        valid_clips.append(f)
                        print(f"  ✓ {os.path.basename(f)} ({duration:.1f}s)")
                    elif duration > max_duration:
                        # File is too long - needs splitting
                        print(f"  📌 {os.path.basename(f)} ({duration:.1f}s) - TOO LONG, will split")
                        files_to_split.append(f)
                    else:
                        # File is too short
                        print(f"  ⚠️  {os.path.basename(f)} ({duration:.1f}s) - too short (min: {min_duration}s)")
            except Exception as e:
                print(f"  ✗ {os.path.basename(f)} - error: {e}")
        
        # Handle files that need splitting
        if files_to_split:
            print(f"\n✂️  Processing {len(files_to_split)} long file(s)...")
            for long_file in files_to_split:
                with wave.open(long_file, 'rb') as wav:
                    duration = wav.getnframes() / wav.getframerate()
                
                # Determine optimal segment duration
                if duration > 30:
                    segment_duration = 8  # For very long files
                elif duration > 20:
                    segment_duration = 6
                else:
                    segment_duration = 5
                
                try:
                    split_clips = self.split_audio_file(long_file, folder, segment_duration=segment_duration)
                    if split_clips:
                        valid_clips.extend(split_clips)
                        print(f"  ✅ Split {os.path.basename(long_file)} into {len(split_clips)} segments")
                except Exception as e:
                    print(f"  ❌ Failed to split {os.path.basename(long_file)}: {e}")
        
        # Final validation
        if len(valid_clips) == 0:
            raise ValueError(f"❌ No valid WAV files! Please provide files between {min_duration}-{max_duration}s or longer files that can be split.")
        
        # Handle single clip case
        if len(valid_clips) == 1:
            print(f"\n⚠️  Only 1 clip available. Duplicating for stability...")
            valid_clips = [valid_clips[0], valid_clips[0], valid_clips[0]]
        
        # Show final summary
        print(f"\n✅ Loaded {len(valid_clips)} reference clips total:")
        for i, clip in enumerate(valid_clips, 1):
            try:
                with wave.open(clip, 'rb') as wav:
                    duration = wav.getnframes() / wav.getframerate()
                print(f"   {i}. {os.path.basename(clip)} ({duration:.1f}s)")
            except:
                print(f"   {i}. {os.path.basename(clip)}")
        print()
        
        return valid_clips
    
    def fix_pronunciations(self, text):
        """
        Fix common pronunciation errors.
        TTS struggles with: acronyms, brands, technical terms, numbers
        """
        # Dictionary of problematic words → phonetic replacements
        pronunciation_fixes = {
            # Tech/AI terms
            r'\bChatGPT\b': 'Chat G P T',
            r'\bGPT\b': 'G P T',
            r'\bAI\b': 'A I',
            r'\bAPI\b': 'A P I',
            r'\bURL\b': 'U R L',
            r'\bHTML\b': 'H T LM ',
            r'\bCSS\b': 'C S S',
            r'\bUI\b': 'U I',
            r'\bUX\b': 'U X',
            r'\bCEO\b': 'C E O',
            r'\bCTO\b': 'C T O',
            r'\bSaaS\b': 'sass',  # Software as a Service
            
            # Common brands
            r'\bYouTube\b': 'You Tube',
            r'\bGoogle\b': 'Google',
            r'\bFacebook\b': 'Facebook',
            r'\bInstagram\b': 'Instagram',
            r'\bTikTok\b': 'Tick Tock',
            r'\bLinkedIn\b': 'Linked In',
            r'\bNetflix\b': 'Netflix',
            r'\bSpotify\b': 'Spotify',
            
            # Numbers & ratios
            r'\b80/20\b': 'eighty twenty',
            r'\b50/50\b': 'fifty fifty',
            r'\b100%\b': 'one hundred percent',
            r'\b%\b': ' percent',
            
            # Common abbreviations
            r'\betc\.\b': 'et cetera',
            r'\be\.g\.\b': 'for example',
            r'\bi\.e\.\b': 'that is',
            r'\bvs\.\b': 'versus',
            r'\bMr\.\b': 'Mister',
            r'\bMrs\.\b': 'Missus',
            r'\bDr\.\b': 'Doctor',
            
            # Informal/slang
            r'\byou\'re\b': 'you are',  # Contractions help with flow
            r'\bdon\'t\b': 'do not',
            r'\bcan\'t\b': 'cannot',
            r'\bwon\'t\b': 'will not',
        }
        
        for pattern, replacement in pronunciation_fixes.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def smart_sentence_grouping(self, text):
        """
        IMPROVED: Group sentences into natural thought units with respect for natural pauses.
        
        Key principle: Keep related thoughts together, but RESPECT concluding words as pause points.
        """
        # First, split into individual sentences
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        
        if not sentences:
            return [text]
        
        groups = []
        current_group = []
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
            
            current_group.append(sentence)
            
            # Decide if we should continue grouping or start a new group
            should_continue = False
            
            # Check if current sentence is a "concluding" statement
            # These should ALWAYS end a group (natural pause point)
            current_text_lower = sentence.lower().rstrip('.!?')
            concluding_words = ['simple', 'done', 'period', 'exactly', 'bingo', 'boom', 'perfect', 'easy', 'clear']
            
            # Check if the ENTIRE sentence is just a concluding word, or ends with one
            is_single_word_conclusion = current_text_lower in concluding_words
            ends_with_conclusion = len(current_text_lower.split()) <= 2 and any(word in current_text_lower for word in concluding_words)
            
            if is_single_word_conclusion or ends_with_conclusion:
                # Concluding word = natural pause, ALWAYS end group here
                should_continue = False
            elif i + 1 < len(sentences):
                next_sentence = sentences[i + 1].strip()
                
                # RULE 1: Pronouns at the start = DEFINITELY continue
                if re.match(r'^(It|They|This|That|These|Those|He|She|We|You)\b', next_sentence, re.IGNORECASE):
                    should_continue = True
                
                # RULE 2: Conjunctions = DEFINITELY continue  
                elif re.match(r'^(And|But|So|Or|Yet|However|Therefore|Thus|Meanwhile)\b', next_sentence, re.IGNORECASE):
                    should_continue = True
                
                # RULE 3: Very short question/exclamation followed by answer = continue
                # "No action?" → "No learning."
                elif len(next_sentence.split()) <= 4 and (sentence.endswith('?') or sentence.endswith('!')):
                    should_continue = True
                
                # RULE 4: Current group is still short (< 150 chars) = can continue
                elif len(' '.join(current_group)) < 150:
                    should_continue = True
            
            # If we shouldn't continue, finish this group
            if not should_continue:
                groups.append(' '.join(current_group))
                current_group = []
        
        # Add any remaining sentences
        if current_group:
            groups.append(' '.join(current_group))
        
        return groups
    
    def clean_text(self, text):
        """
        Clean and fix text issues that cause weird TTS artifacts.
        """
        print("\n🧹 Cleaning text...")
        
        # 1. Fix pronunciations FIRST
        text = self.fix_pronunciations(text)
        
        # 2. Remove standalone punctuation marks
        text = re.sub(r'\n\s*[!?.,:;]+\s*\n', '\n', text)
        text = re.sub(r'\s+[!?.,:;]+\s+', ' ', text)
        
        # 3. Fix multiple punctuation
        text = re.sub(r'!{2,}', '!', text)
        text = re.sub(r'\?{2,}', '?', text)
        
        # 4. Remove extra spaces before punctuation
        text = re.sub(r'\s+([.!?,;:])', r'\1', text)
        
        # 5. Process lines
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip empty or punctuation-only lines
            if not line or line in ['!', '?', '.', ',', '...', '..']:
                continue
            
            # Ensure proper ending punctuation
            if line and line[-1] not in '.!?':
                line += '.'
            
            cleaned_lines.append(line)
        
        # 6. Join into coherent text
        text = ' '.join(cleaned_lines)
        
        # 7. Fix spacing issues
        text = re.sub(r'\s+([.,!?])', r'\1', text)  # Remove space before punctuation
        text = re.sub(r'([.,!?])([A-Za-z])', r'\1 \2', text)  # Add space after punctuation
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces → single space
        
        # 8. Remove redundant patterns
        text = text.replace('!.', '!')
        text = text.replace('?.', '?')
        text = text.replace('..!', '!')
        
        print(f"📝 Cleaned text preview:\n{text[:300]}...\n")
        
        return text.strip()
    
    def load_emotion_profile(self, category="energetic", profile_name=None):
        """Load emotion patterns from YouTube video analysis."""
        emotion_dir = Path("emotion_database")
        
        if not emotion_dir.exists():
            print(f"⚠️ No emotion_database/ folder found. Using default settings.")
            return None
        
        if profile_name:
            pattern = f"{category}_{profile_name}.json"
        else:
            pattern = f"{category}_*.json"
        
        profiles = list(emotion_dir.glob(pattern))
        
        if not profiles:
            print(f"⚠️ No emotion profiles found for: {pattern}. Using defaults.")
            return None
        
        selected = random.choice(profiles)
        print(f"\n🎭 Using emotion profile: {selected.name}")
        
        with open(selected, 'r') as f:
            return json.load(f)
    
    def apply_emotion_to_text(self, text, emotion_profile):
        """Apply emotion patterns to text."""
        if not emotion_profile:
            return text
        
        prosody = emotion_profile['prosody']
        
        # HIGH ENERGY
        if prosody['pitch_variation'] > 50 and prosody['energy_peaks'] > 20:
            print("  🔥 Applying: HIGH ENERGY style")
            words_to_emphasize = ["amazing", "incredible", "wow", "check", "look", "here"]
            for word in words_to_emphasize:
                text = re.sub(f"\\b{word}\\b", word.upper(), text, flags=re.IGNORECASE)
        
        # DRAMATIC PAUSES
        elif prosody['avg_pause_duration'] > 0.5:
            print("  🎭 Applying: DRAMATIC PAUSES")
            text = text.replace(". ", "... ")
        
        # FAST PACED
        elif prosody['tempo'] > 120:
            print("  ⚡ Applying: FAST PACING")
            text = text.replace("... ", ". ")
        
        # CALM
        elif prosody['energy_variation'] < 0.05:
            print("  🧘 Applying: CALM style")
            text = text.replace("!", ".")
        
        return text
    
    def generate_tts_params(self, emotion_profile):
        """Generate TTS parameters from emotion profile."""
        if not emotion_profile:
            return {
                'temperature': 0.75,  # Lower for more consistent voice
                'repetition_penalty': 6.0,  # Higher to reduce repetitive artifacts
                'top_p': 0.85,  # Lower for more focused generation
                'top_k': 50
            }
        
        prosody = emotion_profile['prosody']
        
        temperature = 0.65 + (prosody['pitch_variation'] / 100) * 0.25
        temperature = min(max(temperature, 0.65), 0.85)  # Lower range for cleaner audio
        
        top_p = 0.80 + (prosody['energy_level'] * 0.1)
        top_p = min(max(top_p, 0.80), 0.90)
        
        params = {
            'temperature': round(temperature, 2),
            'repetition_penalty': 6.0,  # Increased to reduce artifacts
            'top_p': round(top_p, 2),
            'top_k': 50
        }
        
        print(f"\n⚙️ TTS parameters:")
        for k, v in params.items():
            print(f"  {k}: {v}")
        
        return params
    
    def generate(self, text, emotion_category="energetic", profile_name=None, output_dir="Result"):
        """Main generation function."""
        
        # 1. Clean text
        cleaned_text = self.clean_text(text)
        
        # 2. Load emotion
        emotion_profile = self.load_emotion_profile(emotion_category, profile_name)
        
        # 3. Apply emotion
        print("\n🎬 Applying emotion patterns...")
        enhanced_text = self.apply_emotion_to_text(cleaned_text, emotion_profile)
        
        # 4. Smart sentence grouping (IMPROVED!)
        print("\n🔗 Grouping related sentences into natural thought units...")
        sentence_groups = self.smart_sentence_grouping(enhanced_text)
        
        print(f"\n📋 Created {len(sentence_groups)} thought groups:")
        for i, group in enumerate(sentence_groups, 1):
            preview = group if len(group) <= 100 else group[:100] + "..."
            print(f"  {i}. {preview}")
        
        # Join groups with proper spacing
        final_text = ' '.join(sentence_groups)
        print(f"\n📝 Final text ready ({len(final_text)} chars, {len(sentence_groups)} groups)\n")
        
        # 5. Get TTS params
        tts_params = self.generate_tts_params(emotion_profile)
        
        # 6. Generate filename
        Path(output_dir).mkdir(exist_ok=True)
        today = datetime.now().strftime("%Y%m%d")
        counter = 1
        while True:
            output_file = Path(output_dir) / f"Output_{counter}_{today}.wav"
            if not output_file.exists():
                break
            counter += 1
        
        # 7. Generate speech
        print(f"🎙️ Generating speech with {emotion_category} emotion...")
        print(f"🎤 Using {len(self.reference_clips)} reference voice samples")
        print(f"📊 Processing {len(sentence_groups)} natural thought groups\n")
        start_time = time.time()
        
        # CRITICAL FIX: Always pass as list
        speaker_wav_input = self.reference_clips if isinstance(self.reference_clips, list) else [self.reference_clips]
        
        self.tts.tts_to_file(
            text=final_text,
            speaker_wav=speaker_wav_input,
            language="en",
            file_path=str(output_file),
            split_sentences=True,
            **tts_params,
            # Quality settings for cleaner audio
            gpt_cond_len=30,
            gpt_cond_chunk_len=6,
        )
        
        processing_time = time.time() - start_time
        
        # Stats
        try:
            with wave.open(str(output_file), 'rb') as wav:
                duration = wav.getnframes() / wav.getframerate()
                rtf = processing_time / duration
                print(f"\n✅ Done: {output_file}")
                print(f"⏱️  Duration: {duration:.1f}s | Processing: {processing_time:.1f}s | RTF: {rtf:.3f}x")
        except:
            print(f"\n✅ Done: {output_file}")
        
        return str(output_file)


# ============ USAGE ============

if __name__ == "__main__":
    print("=" * 60)
    print("🎙️  EMOTIONAL VOICE GENERATOR")
    print("=" * 60)
    print(f"\nCurrent directory: {os.getcwd()}")
    print(f"TestModel path: {os.path.abspath('TestModel')}")
    print(f"TestModel exists: {os.path.exists('TestModel')}")
    
    if os.path.exists("TestModel"):
        files = os.listdir("TestModel")
        print(f"Files in TestModel: {files}\n")
    
    print("=" * 60 + "\n")
    
    try:
        generator = EmotionalVoiceGenerator(reference_folder="TestModel")
        
        try:
            with open("say.txt", 'r', encoding='utf-8') as f:
                text = f.read().strip()
        except FileNotFoundError:
            print("❌ No say.txt file found")
            sys.exit(1)
        
        if not text:
            print("❌ say.txt is empty")
            sys.exit(1)
        
        generator.generate(
            text=text,
            emotion_category="energetic",
            profile_name=None,
            output_dir="Result"
        )
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)