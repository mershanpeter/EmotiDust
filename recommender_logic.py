import random
from gtts import gTTS
import os
from pygame import mixer
import numpy as np

# --- 1. Master Recommendation Table (Emotion -> Music Mood Key) ---
RECOMMENDATIONS = {
    "happy": {
        "scent": "Light Citrus (Lemon/Orange) - Level 1",
        "freshness": "Low - Energy Boost",
        "music_mood": "Happy", 
        "audio_text": "I see you're happy! Let's enhance that with a light citrus scent and some upbeat music to keep the energy high."
    },
    "neutral": {
        "scent": "Refreshing Green Tea/Rain - Level 2",
        "freshness": "Medium - Focus & Clarity",
        "music_mood": "Neutral", 
        "audio_text": "You look neutral and focused. A refreshing green tea aroma and calming instrumental music will help maintain your clarity."
    },
    "sad": {
        "scent": "Calming Lavender/Vanilla - Level 3",
        "freshness": "High - Comfort & Lift",
        "music_mood": "Sad", 
        "audio_text": "It seems you might be feeling down. I recommend a comforting lavender scent and soft acoustic music to help lift your spirits."
    },
    "angry": {
        "scent": "Strong Mint/Eucalyptus - Level 4",
        "freshness": "Very High - Cooling & Grounding",
        "music_mood": "Angry", 
        "audio_text": "Take a deep breath. A strong mint scent is coming to cool things down, paired with some slow jazz to help you recenter."
    },
    "surprise": {
        "scent": "Spicy Cinnamon/Ginger - Level 2",
        "freshness": "Medium - Alertness",
        "music_mood": "Surprise", 
        "audio_text": "A surprise! Let's keep you alert and engaged with a spicy scent and some uplifting orchestral tunes."
    },
    "fear": {
        "scent": "Earthy Sandalwood - Level 3",
        "freshness": "High - Security & Calm",
        "music_mood": "Fear", 
        "audio_text": "If you're feeling anxious, try this earthy sandalwood scent and warm piano music. Everything is fine."
    },
    "disgust": {
        "scent": "Pine/Cedarwood - Level 4",
        "freshness": "Very High - Purification",
        "music_mood": "Angry", # Fallback to Angry since you have no Disgust.mp3
        "audio_text": "A strong purifying scent will refresh the air. We'll stick to a grounding aroma."
    },
}

# --- 2. Music Files Setup (CRITICAL: Matches your file names) ---
MUSIC_PLAYLISTS = {
    "Happy": os.path.join("music", "Happy.mp3"),
    "Neutral": os.path.join("music", "Neutral.mp3"),
    "Sad": os.path.join("music", "sad.mp3"),
    "Angry": os.path.join("music", "angry.mp3"),
    "Surprise": os.path.join("music", "surprise.mp3"),
    "Fear": os.path.join("music", "fear.mp3"),
    "No Music (Quiet)": None 
}


# --- 3. Utility Functions ---

def get_simulated_environment_data():
    """Simulates real-time sensor data for temperature and humidity."""
    temp = round(random.uniform(18.0, 30.0), 1)
    humidity = random.randint(30, 80)
    return temp, humidity

def get_final_recommendation(dominant_emotion, temp, humidity):
    """Retrieves scent, freshness, music, and audio text based on emotion and environment."""
    reco = RECOMMENDATIONS.get(dominant_emotion.lower(), RECOMMENDATIONS["neutral"])
    
    # Basic Adjustment Logic
    if dominant_emotion.lower() == "angry" and temp > 28:
        reco["scent"] = "EXTREME Ice Mint - Level 5 (MAX)"
        reco["audio_text"] += " The room is warm, which might contribute, so the cooling aroma is set to MAX."
    
    return reco['scent'], reco['freshness'], reco['music_mood'], reco['audio_text']

def play_audio_feedback(text_to_speak, filename="feedback_audio.mp3"):
    """Converts text to speech using gTTS and plays it using pygame.mixer."""
    try:
        tts = gTTS(text=text_to_speak, lang='en')
        tts.save(filename)

        if not mixer.get_init():
            mixer.init()
            
        mixer.music.pause() # Pause any current music
        
        mixer.music.load(filename)
        mixer.music.play()
        
        while mixer.music.get_busy():
            pass 
            
        os.remove(filename) # Clean up generated file
        
    except Exception as e:
        print(f"Error playing audio feedback: {e}. Check gTTS/network or permissions.")
        if os.path.exists(filename):
            os.remove(filename)

def play_recommended_music(music_mood):
    """Starts the new recommended music track after feedback is complete."""
    music_file = MUSIC_PLAYLISTS.get(music_mood)
    
    if not mixer.get_init():
        mixer.init()

    mixer.music.stop()
    
    if music_file and os.path.exists(music_file):
        print(f"*** MUSIC ACTION: Playing {music_file} for mood {music_mood} ***")
        mixer.music.load(music_file)
        mixer.music.play(loops=-1) 
    elif music_file is None:
        if mixer.get_busy():
             mixer.music.stop()
        print("*** MUSIC ACTION: Silence requested. Music stopped. ***")
    else:
        print(f"*** MUSIC ERROR: Music file not found at {music_file}. Skipping playback. ***")