import os
import requests
import replicate
import fal_client
from pathlib import Path
import pandas as pd

def generate_all_images(
    df: pd.DataFrame,
    character_assets: dict,
    background_assets: dict,
    preferred_engine: str,
    progress_bar_callback=None
) -> pd.DataFrame:
    """
    Iterates through the Pandas DataFrame, calling Replicate or Fal.ai
    to generate consistent images using IP-Adapter where reference assets exist.
    """
    os.makedirs("workspace/generated_scenes", exist_ok=True)
    
    total_scenes = len(df)
    
    for idx, row in df.iterrows():
        scene_num = row['scene_number']
        char_id = row['character_id']
        bg_id = row['background_id']
        prompt = row['cinematic_english_prompt']
        
        # Determine local paths for character and background references
        char_ref_path = character_assets.get(char_id) if char_id else None
        bg_ref_path = background_assets.get(bg_id) if bg_id else None
        
        output_file_name = f"workspace/generated_scenes/scene_{scene_num:03d}.png"
        
        # Skip if already generated (helpful for resuming interrupted runs)
        if os.path.exists(output_file_name):
            print(f"Scene {scene_num} already exists at {output_file_name}. Skipping generation.")
            df.at[idx, 'image_path'] = output_file_name
            if progress_bar_callback:
                progress_bar_callback(idx + 1, total_scenes, f"Skipping scene {scene_num} (already cached)")
            continue
            
        if progress_bar_callback:
            progress_bar_callback(idx + 1, total_scenes, f"Generating Scene {scene_num} using {preferred_engine}...")

        print(f"Generating Scene {scene_num}: Prompt = '{prompt}', Character = {char_id}, Background = {bg_id}")
        
        try:
            image_url = None
            
            # Determine API to use (Fal.ai or Replicate)
            if "Fal.ai" in preferred_engine and os.getenv("FAL_KEY"):
                image_url = generate_with_fal(prompt, char_ref_path, bg_ref_path)
            elif os.getenv("REPLICATE_API_TOKEN"):
                image_url = generate_with_replicate(prompt, char_ref_path, bg_ref_path)
            elif os.getenv("FAL_KEY"):
                # Fallback to Fal if Replicate is requested but only Fal is available
                image_url = generate_with_fal(prompt, char_ref_path, bg_ref_path)
            else:
                raise ValueError("No valid API credentials (FAL_KEY or REPLICATE_API_TOKEN) found in environment!")
                
            if image_url:
                # Download image and save locally
                response = requests.get(image_url, stream=True)
                if response.status_code == 200:
                    with open(output_file_name, 'wb') as out_file:
                        out_file.write(response.content)
                    df.at[idx, 'image_path'] = output_file_name
                    print(f"Successfully saved Scene {scene_num} to {output_file_name}")
                else:
                    raise Exception(f"Failed to download image from {image_url}. Status code: {response.status_code}")
            else:
                raise Exception("Generation did not return a valid image URL.")
                
        except Exception as e:
            print(f"Error generating Scene {scene_num}: {e}")
            # Write a solid error handling fallback: create a placeholder image or raise
            raise e
            
    return df

def generate_with_fal(prompt: str, char_path: str = None, bg_path: str = None) -> str:
    """
    Calls Fal.ai API. Uses fal-ai/ip-adapter for character consistency,
    and falls back to fal-ai/flux/schnell for fast text-to-image.
    """
    if char_path and os.path.exists(char_path):
        print(f"Using Fal.ai IP-Adapter with character reference: {char_path}")
        # Upload local file to Fal.ai cloud storage to get a temporary URL
        char_url = fal_client.upload_file(char_path)
        
        # Construct dynamic prompt emphasizing background if provided
        final_prompt = prompt
        if bg_path and os.path.exists(bg_path):
            final_prompt += ". Visual style and background composition should match the uploaded style reference."
            
        arguments = {
            "prompt": final_prompt,
            "image_url": char_url,
            "ip_adapter_scale": 0.85,
            "num_inference_steps": 30,
            "guidance_scale": 7.5,
            "sync_mode": True
        }
        # Run standard IP-Adapter SDXL model
        result = fal_client.subscribe("fal-ai/ip-adapter", arguments=arguments)
        if result and 'images' in result and len(result['images']) > 0:
            return result['images'][0]['url']
            
    # Generic generation using high-quality fast FLUX Schnell model
    print("Using Fal.ai standard FLUX Schnell for general scene generation.")
    final_prompt = prompt
    if bg_path and os.path.exists(bg_path):
        # If background exists but no character, we can use image-to-image or blend references
        bg_url = fal_client.upload_file(bg_path)
        result = fal_client.subscribe("fal-ai/flux/dev/image-to-image", arguments={
            "prompt": final_prompt,
            "image_url": bg_url,
            "strength": 0.7,
            "sync_mode": True
        })
    else:
        result = fal_client.subscribe("fal-ai/flux/schnell", arguments={
            "prompt": final_prompt,
            "num_inference_steps": 4,
            "sync_mode": True
        })
        
    if result and 'images' in result and len(result['images']) > 0:
        return result['images'][0]['url']
        
    return None

def generate_with_replicate(prompt: str, char_path: str = None, bg_path: str = None) -> str:
    """
    Calls Replicate API. Uses SDXL IP-Adapter model for character consistency,
    and falls back to SDXL text-to-image for generic scenes.
    """
    if char_path and os.path.exists(char_path):
        print(f"Using Replicate IP-Adapter with character reference: {char_path}")
        # Run standard SDXL IP-Adapter model
        with open(char_path, "rb") as image_file:
            # We can use lucataco/ip-adapter-sdxl or standard stability-ai models
            output = replicate.run(
                "lucataco/ip-adapter-sdxl:79119a9304a9bf7f918e95089304e2260840b2a7596ff1be55cc66ff9640960d",
                input={
                    "prompt": prompt,
                    "image": image_file,
                    "ip_adapter_weight": 0.85,
                    "negative_prompt": "blurry, low quality, deformed faces, extra limbs, bad proportions",
                    "num_inference_steps": 30
                }
            )
            # Replicate outputs lists or single strings
            if isinstance(output, list) and len(output) > 0:
                return output[0]
            elif isinstance(output, str):
                return output
                
    # Generic SDXL Text-to-Image generation
    print("Using Replicate SDXL for general scene generation.")
    output = replicate.run(
        "stability-ai/sdxl:39cdb06d6d1376021d7392a347985fdc4da92902f77c087068b6b802b74b8ef4",
        input={
            "prompt": prompt,
            "negative_prompt": "blurry, low quality",
            "num_inference_steps": 25,
            "refine": "expert_ensemble_refiner"
        }
    )
    if isinstance(output, list) and len(output) > 0:
        return output[0]
    elif isinstance(output, str):
        return output
        
    return None
