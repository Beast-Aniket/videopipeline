import os
import pandas as pd
import numpy as np
from PIL import Image
from moviepy import VideoClip, AudioFileClip, concatenate_videoclips
from pathlib import Path

def create_zoom_clip(image_path: str, duration: float, target_size=(1920, 1080), zoom_in=True) -> VideoClip:
    """
    Creates a VideoClip from a static image with a programmatic Ken Burns effect.
    The image is pre-cropped and resized to target_size, then dynamic center crops
    are generated frame-by-frame using Pillow to prevent aspect-ratio warping.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image scene file not found: {image_path}")
        
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    img_w, img_h = img.size
    target_w, target_h = target_size
    
    # 1. Scale and crop original image to perfectly match target aspect ratio (base canvas)
    scale = max(target_w / img_w, target_h / img_h)
    new_w = int(img_w * scale)
    new_h = int(img_h * scale)
    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    left = (new_w - target_w) / 2
    top = (new_h - target_h) / 2
    img_base = img_resized.crop((left, top, left + target_w, top + target_h))
    
    # 2. Define frame-by-frame Pillow resizing function for Ken Burns effect
    def make_frame(t):
        progress = t / duration if duration > 0 else 0
        
        # Alternating scale factor bounds
        if zoom_in:
            s = 1.0 + 0.08 * progress  # 1.0 -> 1.08
        else:
            s = 1.08 - 0.08 * progress  # 1.08 -> 1.0
            
        w_scaled = int(target_w * s)
        h_scaled = int(target_h * s)
        
        # Resize base canvas by zoom scale
        img_scaled = img_base.resize((w_scaled, h_scaled), Image.Resampling.LANCZOS)
        
        # Center-crop zoomed image back to exact target size
        c_left = (w_scaled - target_w) / 2
        c_top = (h_scaled - target_h) / 2
        img_final = img_scaled.crop((c_left, c_top, c_left + target_w, c_top + target_h))
        
        return np.array(img_final)
        
    return VideoClip(make_frame, duration=duration)

def compile_final_video(
    df: pd.DataFrame,
    audio_path: str,
    output_path: str,
    fps: int = 30,
    aspect_ratio_str: str = "16:9 (Cinematic)",
    progress_bar_callback=None
):
    """
    Concatenates zoom clips sequentially using MoviePy and overlays the voiceover narration.
    Saves final MP4 file.
    """
    print("Compiling final cinematic video...")
    
    # Determine target resolution based on selected aspect ratio
    if "16:9" in aspect_ratio_str:
        target_size = (1920, 1080)
    elif "9:16" in aspect_ratio_str:
        target_size = (1080, 1920)
    else: # 1:1
        target_size = (1080, 1080)
        
    clips = []
    total_scenes = len(df)
    
    try:
        # Load audio clip
        audio_clip = AudioFileClip(audio_path)
        
        for idx, row in df.iterrows():
            scene_num = row['scene_number']
            img_path = row['image_path']
            duration = row['duration_seconds']
            
            if not img_path or not os.path.exists(img_path):
                raise ValueError(f"Image for scene {scene_num} is missing or has a bad path: {img_path}")
                
            if progress_bar_callback:
                progress_bar_callback(idx + 1, total_scenes, f"Compiling scene {scene_num} clip...")
                
            # Alternate Zoom direction
            zoom_in = (scene_num % 2 == 0)
            
            # Generate VideoClip
            clip = create_zoom_clip(img_path, duration, target_size=target_size, zoom_in=zoom_in)
            clips.append(clip)
            
        print("Concatenating all scene clips together...")
        if progress_bar_callback:
            progress_bar_callback(total_scenes, total_scenes, "Concatenating scene clips...")
            
        # Merge all clips
        final_video = concatenate_videoclips(clips, method="compose")
        
        # Overlay original audio narration track
        print("Applying master audio narration track...")
        final_video = final_video.with_audio(audio_clip)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Write final movie file
        print(f"Writing final video to {output_path} at {fps} FPS...")
        if progress_bar_callback:
            progress_bar_callback(total_scenes, total_scenes, "Rendering final MP4 video file...")
            
        final_video.write_videofile(
            output_path,
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            temp_audiofile="workspace/temp_assets/temp-audio.m4a",
            remove_temp=True
        )
        
        print("Video render complete!")
        
        # Close all clips to prevent resource leaks
        final_video.close()
        audio_clip.close()
        for c in clips:
            c.close()
            
        return output_path
        
    except Exception as e:
        print(f"Error during video compilation: {e}")
        # Clean up open resources on error
        for c in clips:
            try:
                c.close()
            except:
                pass
        raise e
