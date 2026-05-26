import streamlit as st
import os
import shutil
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

# Import our custom pipeline modules
from modules.llm_parser import parse_script
from modules.audio_sync import sync_scenes_with_audio
from modules.image_gen import generate_all_images
from modules.video_compiler import compile_final_video

# Load API keys from environment
load_dotenv()

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="AI Cinematic Video Generator",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to extract text from PDF
def extract_text_from_pdf(pdf_file) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        st.error(f"Failed to read PDF script: {e}")
        return ""

def is_configured_secret(value: str | None) -> bool:
    """Return True only for real-looking configured secrets, not template placeholders."""
    if not value:
        return False

    normalized = value.strip().lower()
    placeholder_tokens = ("your_", "_here", "placeholder", "replace_me", "changeme")
    return bool(normalized) and not any(token in normalized for token in placeholder_tokens)

def load_secret_from_env_or_sidebar(env_name: str, label: str, placeholder: str = "") -> bool:
    """Load a secret from .env, or accept a temporary value from the Streamlit sidebar."""
    env_value = os.getenv(env_name)
    if is_configured_secret(env_value):
        return True

    typed_value = st.text_input(label, type="password", placeholder=placeholder, key=f"{env_name}_input")
    if is_configured_secret(typed_value):
        os.environ[env_name] = typed_value.strip()
        return True

    return False

# Deep Premium Glassmorphism and Custom CSS styling
st.markdown("""
    <style>
        /* Import Outfit Google Font */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        * {
            font-family: 'Outfit', sans-serif;
        }

        /* Gradient title and subtitle banner */
        .header-container {
            background: linear-gradient(135deg, #1e0533 0%, #11001c 100%);
            padding: 2.5rem;
            border-radius: 16px;
            border: 1px solid #3b0066;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            text-align: center;
        }
        
        .header-title {
            background: linear-gradient(90deg, #dfa2ff, #7f00ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -1px;
        }
        
        .header-subtitle {
            color: #d1bfe3;
            font-size: 1.15rem;
            font-weight: 300;
            margin-top: 0.5rem;
        }

        /* Glassmorphic cards */
        .glass-card {
            background: rgba(25, 10, 45, 0.45);
            border-radius: 12px;
            border: 1px solid rgba(135, 80, 210, 0.2);
            padding: 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.3);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
        }

        .section-title {
            color: #e5ccff;
            font-size: 1.4rem;
            font-weight: 600;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        /* Asset Cards for dynamically loaded assets */
        .asset-card {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 8px;
            border: 1px dashed rgba(255, 255, 255, 0.1);
            padding: 1rem;
            margin-bottom: 0.75rem;
        }

        /* Step checklist indicators */
        .step-container {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(10, 2, 20, 0.6);
            border-radius: 10px;
            padding: 1rem 1.5rem;
            border: 1px solid rgba(120, 50, 180, 0.15);
            margin-bottom: 1.5rem;
        }
        .step-badge {
            padding: 6px 14px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
            text-align: center;
        }
        .step-pending {
            background: rgba(255, 255, 255, 0.05);
            color: #888;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .step-active {
            background: rgba(147, 51, 234, 0.25);
            color: #d8b4fe;
            border: 1px solid rgba(147, 51, 234, 0.6);
            box-shadow: 0 0 15px rgba(147, 51, 234, 0.3);
        }
        .step-done {
            background: rgba(34, 197, 94, 0.2);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.5);
        }

        /* Footer styling */
        .footer {
            text-align: center;
            margin-top: 3rem;
            padding: 1.5rem;
            color: #7b698e;
            font-size: 0.9rem;
            border-top: 1px solid rgba(135, 80, 210, 0.1);
        }
    </style>
""", unsafe_allow_html=True)

# Application Header Banner
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">AI Cinematic Video Pipeline</h1>
        <p class="header-subtitle">Transform your story scripts and narration voiceovers into beautifully synced cinematic videos automatically</p>
    </div>
""", unsafe_allow_html=True)

# Initialize Session States for Dynamic Assets
if 'characters' not in st.session_state:
    st.session_state.characters = [{'id': 0, 'name': 'Navya', 'file': None}]
if 'backgrounds' not in st.session_state:
    st.session_state.backgrounds = [{'id': 0, 'name': 'Living Room', 'file': None}]
if 'pipeline_status' not in st.session_state:
    st.session_state.pipeline_status = {
        'parsing': 'pending', # 'pending', 'active', 'done'
        'syncing': 'pending',
        'generating': 'pending',
        'compiling': 'pending'
    }
if 'generation_df' not in st.session_state:
    st.session_state.generation_df = None
if 'video_ready' not in st.session_state:
    st.session_state.video_ready = False

# Sidebar Configuration and API status
with st.sidebar:
    st.markdown('<div class="section-title">⚙️ API Settings</div>', unsafe_allow_html=True)
    
    # Check for environment variables, with temporary sidebar entry as a fallback.
    openai_present = load_secret_from_env_or_sidebar("OPENAI_API_KEY", "OpenAI API Key", "sk-...")
    replicate_present = load_secret_from_env_or_sidebar("REPLICATE_API_TOKEN", "Replicate API Token")
    fal_present = load_secret_from_env_or_sidebar("FAL_KEY", "Fal.ai API Key")
    
    # Display elegant status markers
    def display_api_status(name, present):
        if present:
            st.success(f"✔️ {name} API Configured")
        else:
            st.error(f"❌ {name} API Missing")
            
    display_api_status("OpenAI", openai_present)
    display_api_status("Replicate", replicate_present)
    display_api_status("Fal.ai", fal_present)

    st.markdown("---")
    st.markdown('<div class="section-title">🎥 Render Settings</div>', unsafe_allow_html=True)
    video_fps = st.slider("Target Video FPS", min_value=24, max_value=60, value=30, step=6)
    aspect_ratio = st.selectbox("Aspect Ratio", ["16:9 (Cinematic)", "9:16 (Shorts/Reels)", "1:1 (Square)"])
    image_api_choice = st.selectbox("Preferred Image Engine", ["Fal.ai (Flux-General)", "Replicate (SDXL IP-Adapter)"])
    
    st.markdown("---")
    st.markdown('<small style="color: #7b698e;">AI Cinematic Pipeline v1.0.0</small>', unsafe_allow_html=True)

# Layout Setup: Left Column (Inputs) & Right Column (Asset Management & Output)
left_col, right_col = st.columns([1, 1.2], gap="large")

# Left Column: Inputs & Files
with left_col:
    # 1. Main Media Uploads
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📂 Upload Core Assets</div>', unsafe_allow_html=True)
    
    script_file = st.file_uploader("Upload Script File (TXT or PDF)", type=["txt", "pdf"])
    audio_file = st.file_uploader("Upload Narration Audio File (MP3)", type=["mp3"])
    
    if script_file:
        st.info(f"📄 Script loaded: {script_file.name}")
    if audio_file:
        st.audio(audio_file, format="audio/mp3")
    st.markdown('</div>', unsafe_allow_html=True)

    # 2. Pipeline Execution Dashboard
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚡ Execution Control</div>', unsafe_allow_html=True)
    
    # Render state indicators
    s = st.session_state.pipeline_status
    
    def get_badge_html(state):
        if state == 'done':
            return '<span class="step-badge step-done">COMPLETED</span>'
        elif state == 'active':
            return '<span class="step-badge step-active">IN PROGRESS</span>'
        else:
            return '<span class="step-badge step-pending">WAITING</span>'

    st.markdown(f"""
        <div style="margin-bottom: 1rem;">
            <div class="step-container">
                <span style="font-weight: 600;">1. Script Parsing (GPT-4o)</span>
                {get_badge_html(s['parsing'])}
            </div>
            <div class="step-container">
                <span style="font-weight: 600;">2. Audio Alignment (Whisper)</span>
                {get_badge_html(s['syncing'])}
            </div>
            <div class="step-container">
                <span style="font-weight: 600;">3. Consistent Image Gen (IP-Adapter)</span>
                {get_badge_html(s['generating'])}
            </div>
            <div class="step-container">
                <span style="font-weight: 600;">4. Movie Compilation & Zoom (MoviePy)</span>
                {get_badge_html(s['compiling'])}
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Process Button
    if st.button("🚀 Generate Cinematic Video", use_container_width=True, type="primary"):
        if not script_file or not audio_file:
            st.warning("⚠️ Please upload both a script and a narration audio file to begin!")
        elif not openai_present:
            st.error("⚠️ OpenAI API Key is missing or still set to the placeholder value. Please add your real key to the .env file!")
        elif "Fal.ai" in image_api_choice and not fal_present:
            st.error("⚠️ Fal.ai API Key is missing or still set to the placeholder value. Please add it in the sidebar or .env file!")
        elif "Replicate" in image_api_choice and not replicate_present:
            st.error("⚠️ Replicate API token is missing or still set to the placeholder value. Please add it in the sidebar or .env file!")
        else:
            st.toast("Starting Cinematic Video Automation Pipeline...")
            
            # Setup dynamic directories in workspace
            Path("workspace/temp_assets").mkdir(parents=True, exist_ok=True)
            Path("workspace/generated_scenes").mkdir(parents=True, exist_ok=True)
            Path("workspace/output").mkdir(parents=True, exist_ok=True)
            
            # Save uploaded audio file locally
            local_audio_path = "workspace/temp_assets/" + audio_file.name
            with open(local_audio_path, "wb") as f:
                f.write(audio_file.getbuffer())
                
            # Extract script text
            if script_file.name.endswith(".txt"):
                script_text = script_file.read().decode("utf-8")
            else:
                script_text = extract_text_from_pdf(script_file)
                
            local_script_path = "workspace/temp_assets/" + script_file.name
            with open(local_script_path, "w", encoding="utf-8") as f:
                f.write(script_text)

            # Process and register Character reference uploaded files
            character_assets = {}
            for c in st.session_state.characters:
                c_name = c['name'].strip()
                if c_name and c['file']:
                    temp_path = f"workspace/temp_assets/char_{c_name}_{c['file'].name}"
                    with open(temp_path, "wb") as f:
                        f.write(c['file'].getbuffer())
                    character_assets[c_name] = temp_path
            
            # Process and register Background reference uploaded files
            background_assets = {}
            for b in st.session_state.backgrounds:
                b_name = b['name'].strip()
                if b_name and b['file']:
                    temp_path = f"workspace/temp_assets/bg_{b_name}_{b['file'].name}"
                    with open(temp_path, "wb") as f:
                        f.write(b['file'].getbuffer())
                    background_assets[b_name] = temp_path

            # Sequential Pipeline execution using st.status
            with st.status("🎬 Processing Cinematic Video Automation Pipeline...", expanded=True) as status:
                
                # --- STEP 1: SCRIPT PARSING ---
                status.write("🔍 Step 1: Parsing story script into structured scene plans (GPT-4o)...")
                st.session_state.pipeline_status['parsing'] = 'active'
                
                allowed_chars = list(character_assets.keys())
                allowed_bgs = list(background_assets.keys())
                
                try:
                    df_scenes = parse_script(script_text, allowed_chars, allowed_bgs)
                    st.session_state.pipeline_status['parsing'] = 'done'
                    status.write(f"✔️ Script parsed successfully. Generated {len(df_scenes)} scenes.")
                except Exception as e:
                    st.session_state.pipeline_status['parsing'] = 'pending'
                    status.update(label="❌ Script Parsing Failed!", state="error")
                    st.error(f"Error during script parsing: {e}")
                    st.stop()
                    
                # --- STEP 2: AUDIO ALIGNMENT ---
                status.write("⏱️ Step 2: Extracting audio timestamps and aligning scene narration (Whisper)...")
                st.session_state.pipeline_status['syncing'] = 'active'
                
                try:
                    df_scenes = sync_scenes_with_audio(df_scenes, local_audio_path)
                    st.session_state.pipeline_status['syncing'] = 'done'
                    status.write("✔️ Audio sync completed. Timestamps successfully aligned to scenes.")
                except Exception as e:
                    st.session_state.pipeline_status['syncing'] = 'pending'
                    status.update(label="❌ Audio Synchronization Failed!", state="error")
                    st.error(f"Error during audio alignment: {e}")
                    st.stop()
                    
                # --- STEP 3: IMAGE GENERATION ---
                status.write("🎨 Step 3: Generating visual-consistent scene images (IP-Adapter)...")
                st.session_state.pipeline_status['generating'] = 'active'
                
                # Progress bar for image generation inside the status box
                image_progress_bar = st.progress(0)
                image_progress_text = st.empty()
                
                def img_progress_callback(current, total, msg):
                    image_progress_bar.progress(current / total)
                    image_progress_text.text(f"Progress: {current}/{total} - {msg}")
                
                try:
                    df_scenes = generate_all_images(
                        df_scenes,
                        character_assets,
                        background_assets,
                        preferred_engine=image_api_choice,
                        progress_bar_callback=img_progress_callback
                    )
                    image_progress_bar.empty()
                    image_progress_text.empty()
                    st.session_state.pipeline_status['generating'] = 'done'
                    status.write("✔️ Consistent character and scene images successfully generated.")
                except Exception as e:
                    st.session_state.pipeline_status['generating'] = 'pending'
                    status.update(label="❌ Image Generation Failed!", state="error")
                    st.error(f"Error during image generation: {e}")
                    st.stop()
                    
                # --- STEP 4: VIDEO COMPILATION ---
                status.write("🎥 Step 4: Compiling Ken Burns scale transforms & final MP4 (MoviePy)...")
                st.session_state.pipeline_status['compiling'] = 'active'
                
                video_progress_bar = st.progress(0)
                video_progress_text = st.empty()
                
                def video_progress_callback(current, total, msg):
                    video_progress_bar.progress(current / total)
                    video_progress_text.text(f"Progress: {current}/{total} - {msg}")
                    
                output_video_path = "workspace/output/final_video.mp4"
                
                try:
                    compile_final_video(
                        df_scenes,
                        local_audio_path,
                        output_video_path,
                        fps=video_fps,
                        aspect_ratio_str=aspect_ratio,
                        progress_bar_callback=video_progress_callback
                    )
                    video_progress_bar.empty()
                    video_progress_text.empty()
                    st.session_state.pipeline_status['compiling'] = 'done'
                    
                    st.session_state.generation_df = df_scenes
                    st.session_state.video_ready = True
                    
                    status.update(label="🎉 Cinematic Video Automation Pipeline Complete!", state="complete", expanded=False)
                    st.success("🎉 Video rendering is complete! See the visual output below.")
                    st.rerun()
                except Exception as e:
                    st.session_state.pipeline_status['compiling'] = 'pending'
                    status.update(label="❌ Video Compilation Failed!", state="error")
                    st.error(f"Error during video compilation: {e}")
                    st.stop()
            
    st.markdown('</div>', unsafe_allow_html=True)

# Right Column: Asset Registration (Characters & Backgrounds)
with right_col:
    # 1. Characters Registration UI Panel
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👥 Register Character Consistency Profiles</div>', unsafe_allow_html=True)
    st.markdown('<small style="color: #bc9dd9; display:block; margin-bottom:1rem;">Provide character names and reference photos. These act as IP-Adapter inputs for face/outfit consistency.</small>', unsafe_allow_html=True)
    
    # Iterate over character states
    for i, char in enumerate(st.session_state.characters):
        st.markdown(f'<div class="asset-card">', unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1.2, 0.4])
        
        with col1:
            char_name = st.text_input(
                "Character Name",
                value=char['name'],
                key=f"char_name_{char['id']}",
                placeholder="e.g. Navya"
            )
            st.session_state.characters[i]['name'] = char_name
            
        with col2:
            char_file = st.file_uploader(
                "Reference Image (PNG/JPG)",
                type=["png", "jpg", "jpeg"],
                key=f"char_file_{char['id']}"
            )
            st.session_state.characters[i]['file'] = char_file
            
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Remove", key=f"remove_char_{char['id']}", use_container_width=True):
                st.session_state.characters = [c for c in st.session_state.characters if c['id'] != char['id']]
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    if st.button("➕ Add Character", type="secondary"):
        new_id = max([c['id'] for c in st.session_state.characters]) + 1 if st.session_state.characters else 0
        st.session_state.characters.append({'id': new_id, 'name': '', 'file': None})
        st.rerun()
        
    st.markdown('</div>', unsafe_allow_html=True)

# Right Column: Backgrounds Registration UI Panel
with right_col:
    # 2. Backgrounds Registration UI Panel
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🖼️ Register Background Consistency Profiles</div>', unsafe_allow_html=True)
    st.markdown('<small style="color: #bc9dd9; display:block; margin-bottom:1rem;">Provide unique scene environment labels and background photos to guarantee accurate styling.</small>', unsafe_allow_html=True)
    
    # Iterate over background states
    for i, bg in enumerate(st.session_state.backgrounds):
        st.markdown(f'<div class="asset-card">', unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1.2, 0.4])
        
        with col1:
            bg_name = st.text_input(
                "Background Label",
                value=bg['name'],
                key=f"bg_name_{bg['id']}",
                placeholder="e.g. Living Room"
            )
            st.session_state.backgrounds[i]['name'] = bg_name
            
        with col2:
            bg_file = st.file_uploader(
                "Reference Image (PNG/JPG)",
                type=["png", "jpg", "jpeg"],
                key=f"bg_file_{bg['id']}"
            )
            st.session_state.backgrounds[i]['file'] = bg_file
            
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Remove", key=f"remove_bg_{bg['id']}", use_container_width=True):
                st.session_state.backgrounds = [b for b in st.session_state.backgrounds if b['id'] != bg['id']]
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    if st.button("➕ Add Background", type="secondary"):
        new_id = max([b['id'] for b in st.session_state.backgrounds]) + 1 if st.session_state.backgrounds else 0
        st.session_state.backgrounds.append({'id': new_id, 'name': '', 'file': None})
        st.rerun()
        
    st.markdown('</div>', unsafe_allow_html=True)

# Full-Width Output Section (Displays once video_ready is True)
if st.session_state.video_ready and st.session_state.generation_df is not None:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">✨ Final Rendered Cinematic Video</div>', unsafe_allow_html=True)
    
    col_v1, col_v2 = st.columns([1.5, 1], gap="medium")
    
    with col_v1:
        st.video("workspace/output/final_video.mp4")
        
    with col_v2:
        st.markdown("""
            <div style="background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.4); border-radius: 8px; padding: 1.25rem; margin-bottom: 1.5rem;">
                <h4 style="color: #4ade80; margin: 0 0 0.5rem 0; font-weight: 600;">🎉 Rendering Successful!</h4>
                <p style="color: #c2ffd4; font-size: 0.95rem; margin: 0;">The story script and narration voiceover have been fully automated into a cinematic 1080p video with alternating Ken Burns zoom effects.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Download button
        try:
            with open("workspace/output/final_video.mp4", "rb") as video_file:
                st.download_button(
                    label="📥 Download final_video.mp4",
                    data=video_file,
                    file_name="final_video.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                    type="primary"
                )
        except Exception as e:
            st.error(f"Could not load video for download: {e}")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Quick stats cards
        total_duration = st.session_state.generation_df['duration_seconds'].sum()
        total_scenes = len(st.session_state.generation_df)
        
        stat_col1, stat_col2 = st.columns(2)
        with stat_col1:
            st.metric(label="⏱️ Total Duration", value=f"{total_duration:.2f}s")
        with stat_col2:
            st.metric(label="🎬 Scenes Compiled", value=f"{total_scenes} scenes")
            
    st.markdown("---")
    st.markdown('<div class="section-title">📊 Storyboard & Scene Breakdown</div>', unsafe_allow_html=True)
    
    # Display beautiful scene collection thumbnails
    st.markdown("##### 🖼️ Scene Thumbnails")
    thumb_cols = st.columns(min(total_scenes, 4))
    for i, (_, row) in enumerate(st.session_state.generation_df.iterrows()):
        col_idx = i % 4
        with thumb_cols[col_idx]:
            if row['image_path'] and os.path.exists(row['image_path']):
                st.image(row['image_path'], caption=f"Scene {row['scene_number']} ({row['duration_seconds']:.1f}s)", use_container_width=True)
                
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Scene plan detailed tabular explorer
    st.markdown("##### 📄 Scene Plan Database")
    st.dataframe(
        st.session_state.generation_df[[
            'scene_number', 
            'character_id', 
            'background_id', 
            'cinematic_english_prompt', 
            'narration_chunk', 
            'duration_seconds'
        ]],
        use_container_width=True
    )
    
    st.markdown('</div>', unsafe_allow_html=True)

# Elegant Footer
st.markdown("""
    <div class="footer">
        ⚡ Powered by Streamlit, OpenAI GPT-4o & Whisper, Fal.ai/Replicate IP-Adapters, and MoviePy 🎬
    </div>
""", unsafe_allow_html=True)
