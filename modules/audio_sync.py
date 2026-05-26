import os
import pandas as pd
from openai import OpenAI
from pathlib import Path

def sync_scenes_with_audio(df: pd.DataFrame, audio_path: str) -> pd.DataFrame:
    """
    Transcribes the audio file using OpenAI Whisper API and maps
    scene narration chunks to corresponding audio durations.
    Adds 'duration_seconds' and 'start_time' columns to the DataFrame.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    # Check if the audio file exists
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found at {audio_path}")
        
    print(f"Transcribing audio with Whisper: {audio_path}")
    
    with open(audio_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json"
        )
        
    total_audio_duration = getattr(transcript, 'duration', 0.0)
    segments = getattr(transcript, 'segments', [])
    
    if not segments:
        # Fallback if no segments are returned: split duration equally
        print("Whisper returned no segments. Falling back to simple proportional duration allocation.")
        word_counts = df['narration_chunk'].str.split().apply(len)
        total_words = word_counts.sum()
        if total_words > 0:
            df['duration_seconds'] = (word_counts / total_words) * total_audio_duration
        else:
            df['duration_seconds'] = total_audio_duration / len(df)
        return df

    # Map transcription segments sequentially to DataFrame narration chunks
    # Since both the scenes and transcription segments are in chronological order,
    # we can step through them together.
    
    scene_durations = []
    current_segment_idx = 0
    num_segments = len(segments)
    
    for idx, row in df.iterrows():
        chunk = str(row['narration_chunk']).lower().strip()
        chunk_words = set(chunk.split())
        
        start_time = segments[current_segment_idx]['start']
        end_time = segments[current_segment_idx]['end']
        
        # Gather segments that correspond to the current narration chunk
        # We accumulate segments until the accumulated words match or we hit a new scene's text
        accumulated_text = segments[current_segment_idx]['text'].lower()
        
        while current_segment_idx < num_segments - 1:
            next_seg = segments[current_segment_idx + 1]
            next_text = next_seg['text'].lower()
            
            # Check if moving to the next segment makes more sense for the next scene
            # We can compare word overlaps or simply count words.
            # A simple word-overlap check: if the next segment matches more words in this scene,
            # we can include it. Otherwise, if it has no relevance or if we have already matched
            # enough, we stop.
            words_in_current = set(accumulated_text.split())
            words_in_next = set(next_text.split())
            
            # If the next segment is very similar to what's left, or if we haven't matched enough of our chunk yet
            # Let's count words. If current scene chunk is much longer, keep accumulating
            if len(words_in_current) < len(chunk_words) * 0.8:
                current_segment_idx += 1
                accumulated_text += " " + next_text
                end_time = next_seg['end']
            else:
                break
                
        # Advance the segment index for the next scene
        if current_segment_idx < num_segments - 1:
            current_segment_idx += 1
            
        scene_duration = max(end_time - start_time, 1.0) # Ensure a minimum of 1 second per scene
        scene_durations.append(scene_duration)
        
    df['duration_seconds'] = scene_durations
    
    # Adjust durations proportionally so that the sum of scene durations matches the total audio duration exactly.
    sum_durations = df['duration_seconds'].sum()
    if sum_durations > 0:
        scaling_factor = total_audio_duration / sum_durations
        df['duration_seconds'] = df['duration_seconds'] * scaling_factor
        
    # Calculate start times for references
    starts = []
    current_start = 0.0
    for dur in df['duration_seconds']:
        starts.append(current_start)
        current_start += dur
        
    df['start_time'] = starts
    print(f"Audio synced successfully. Total duration: {total_audio_duration:.2f}s across {len(df)} scenes.")
    return df
