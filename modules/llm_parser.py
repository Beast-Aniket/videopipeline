import os
import pandas as pd
from typing import List, Optional
from pydantic import BaseModel, Field
from openai import OpenAI

class Scene(BaseModel):
    scene_number: int = Field(description="Sequential 1-based index of the scene")
    character_id: Optional[str] = Field(description="Name of the character featured in this scene, or 'None'. Must be one of the allowed character names if specified.")
    background_id: Optional[str] = Field(description="Label of the background featured in this scene, or 'None'. Must be one of the allowed background labels if specified.")
    cinematic_english_prompt: str = Field(description="A highly descriptive, cinematic prompt for the scene image generation. Describe the visual layout, lighting (e.g. dramatic, golden hour), camera angle, character pose, and environment. Avoid text in the image.")
    narration_chunk: str = Field(description="The exact text or segment of narration/dialogue from the script that maps to this scene.")

class VideoGenerationPlan(BaseModel):
    scenes: List[Scene] = Field(description="Sequential list of scenes covering the entire narrative script.")

def parse_script(script_text: str, allowed_characters: List[str], allowed_backgrounds: List[str]) -> pd.DataFrame:
    """
    Parses a raw story script into a sequence of scenes using OpenAI GPT-4o with Structured Outputs.
    Ensures character_id and background_id conform strictly to provided lists.
    Returns a Pandas DataFrame.
    """
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    char_list_str = ", ".join(allowed_characters) if allowed_characters else "None"
    bg_list_str = ", ".join(allowed_backgrounds) if allowed_backgrounds else "None"
    
    system_prompt = f"""You are a professional cinematic director and storyboards editor.
Your objective is to decompose the provided story script into a series of highly visual, sequential scenes.
Each scene represents a single visual shot corresponding to a specific portion of the narration.

CRITICAL CONSTRAINTS:
1. You may ONLY assign character_id from this list of registered characters: [{char_list_str}]. If a scene has no registered character or is a generic scene, set character_id to 'None'.
2. You may ONLY assign background_id from this list of registered backgrounds: [{bg_list_str}]. If a scene has no registered background or a generic background, set background_id to 'None'.
3. The sequential concatenation of the 'narration_chunk' of all scenes MUST perfectly match the complete narrative content of the script without deleting or omitting any story parts.
4. Keep scenes moderately granular. For standard scripts, target between 5 to 20 highly-descriptive scenes depending on length, ensuring each scene gets a reasonable narration segment.
5. Create extremely detailed visual prompts for 'cinematic_english_prompt'. Describe camera compositions, lighting styles (e.g., volumetric lighting, soft ambient, cinematic neon), color grading, and actions, suitable for top-tier image generators like Midjourney or Flux.
"""

    user_content = f"Story Script to parse:\n\n{script_text}"
    
    # Use OpenAI Beta structured completion
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        response_format=VideoGenerationPlan,
        temperature=0.4
    )
    
    # Extract structural result
    parsed_plan = completion.choices[0].message.parsed
    
    # Structure into scene dictionary list
    scene_list = []
    for scene in parsed_plan.scenes:
        scene_list.append({
            "scene_number": scene.scene_number,
            "character_id": scene.character_id if scene.character_id != "None" else None,
            "background_id": scene.background_id if scene.background_id != "None" else None,
            "cinematic_english_prompt": scene.cinematic_english_prompt,
            "narration_chunk": scene.narration_chunk,
            "image_path": None,
            "duration_seconds": 0.0
        })
        
    df = pd.DataFrame(scene_list)
    return df
