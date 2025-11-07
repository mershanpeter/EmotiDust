import os
import time
import threading
import traceback
import cv2
import numpy as np
from collections import Counter, deque
from deepface import DeepFace
from gtts import gTTS
import pygame
from pygame import mixer

# ----------------------------- Configuration ---------------------------------
WEBCAM_INDEX = 0
WINDOW_NAME = "EmotiDust - v5 Stable (1920x1080)"
TARGET_WIDTH, TARGET_HEIGHT = 1920, 1080
CAM_WIDTH, CAM_HEIGHT = 1280, 1080
SIDEBAR_WIDTH = TARGET_WIDTH - CAM_WIDTH

PREDICTION_INTERVAL = 0.9
PROB_WINDOWSize = 6  # not used; kept for reference
PROB_WINDOW_SIZE = 6
TOP_HISTORY_SIZE = 6
CONF_MIN_CONF = 0.28
CONF_MARGIN = 0.07
EMOTION_HOLD_TIME = 15
EMOTION_LIST = ["happy", "neutral", "sad", "angry", "surprise", "fear", "disgust"]

MUSIC_VOLUME = 0.55
TTS_VOLUME = 1.0
TTS_TEMP_FILE = "emotidust_tts_temp.mp3"

DETECTOR_BACKEND = "opencv"
ENFORCE_DETECTION = False

TRACKER_TYPE = "CSRT"
TRACKER_REINIT_AFTER_LOST = 0.8

# --------------------------- Recommendations --------------------------------
RECOMMENDATIONS = {
    "happy":   {"scent": "Light Citrus (Lemon/Orange) — Refreshing & Energetic", "music": "music/Happy.mp3", "audio": "You look happy! Enjoy a light citrus scent and upbeat music."},
    "neutral": {"scent": "Green Tea / Rain Aroma — Balanced & Calm", "music": "music/Neutral.mp3", "audio": "You look neutral and focused. A green tea aroma will help maintain clarity."},
    "sad":     {"scent": "Lavender or Vanilla — Calm & Comforting", "music": "music/Sad.mp3", "audio": "You seem a bit down. A lavender scent and soothing music may help lift you."},
    "angry":   {"scent": "Mint or Eucalyptus — Cooling & Grounding", "music": "music/Angry.mp3", "audio": "I sense tension. A mint aroma and calming music will help you relax."},
    "surprise":{"scent": "Spicy Ginger / Cinnamon — Energizing", "music": "music/Surprise.mp3", "audio": "That's a surprise! A spicy scent and lively music will match your energy."},
    "fear":    {"scent": "Sandalwood — Warm & Secure", "music": "music/Fear.mp3", "audio": "You seem tense. A sandalwood scent and soft piano will help you feel safe."},
    "disgust": {"scent": "Cedarwood / Pine — Purifying & Fresh", "music": "music/Disgust.mp3", "audio": "Something feels off. A cedar scent and cleansing music will refresh the space."}
}
RECOMMENDATIONS = {k.lower(): v for k, v in RECOMMENDATIONS.items()}

# --------------------------- Initialize audio --------------------------------

def safe_print(*args, **kwargs):
    print(*args, **kwargs, flush=True)

# Attempt to init mixer with reasonable defaults and catch/try alternative init
def init_mixer():
    try:
        # Common defaults that work on many systems
        mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)
        safe_print("[AUDIO] pygame.mixer initialized (22050, -16, 2).")
    except Exception as e:
        safe_print("[AUDIO WARN] mixer.init failed with defaults:", e)
        safe_print("[AUDIO] Trying mixer.init() with no args...")
        try:
            mixer.init()
            safe_print("[AUDIO] pygame.mixer initialized with fallback (no args).")
        except Exception as e2:
            safe_print("[AUDIO ERROR] mixer.init fallback also failed:", e2)
            raise

try:
    pygame.init()
    init_mixer()
except Exception as e:
    safe_print("[AUDIO CRITICAL] Could not initialize audio system:", e)
    # do not exit — script will run but audio functions will be no-ops with warnings

# Reserve channels: tts_channel (1), music_channel (2) — use channel indices 0..n-1 internally.
# set_num_channels must be >= highest channel index + 1
try:
    mixer.set_num_channels(8)
    tts_channel = mixer.Channel(1)
    music_channel = mixer.Channel(2)
    # volumes
    try:
        tts_channel.set_volume(TTS_VOLUME)
        music_channel.set_volume(MUSIC_VOLUME)
    except Exception:
        pass
    _music_lock = threading.Lock()
    _current_music_file = None
except Exception as e:
    safe_print("[AUDIO WARN] Channel setup failed:", e)
    # fallback: use global mixer.music for music and tts_channel may be unavailable
    tts_channel = None
    music_channel = None
    _music_lock = threading.Lock()
    _current_music_file = None


def file_exists(path):
    return os.path.exists(path) and os.path.isfile(path)

# --------------------------- TTS utility -------------------------------------
_tts_lock = threading.Lock()

def speak_nonblocking(text: str, temp_filename: str = TTS_TEMP_FILE):
    """
    Generate TTS with gTTS on a daemon thread and play on tts_channel or mixer.music fallback.
    This will pause any playing music on music_channel while TTS plays, then resume it.
    """
    def _worker(txt):
        with _tts_lock:
            try:
                # ensure previous temp removed
                if file_exists(temp_filename):
                    try:
                        os.remove(temp_filename)
                    except Exception:
                        pass
                # generate TTS mp3
                tts = gTTS(text=txt, lang='en')
                tts.save(temp_filename)
            except Exception as e:
                safe_print("[TTS ERROR] gTTS generation failed:", e)
                traceback.print_exc()
                return

            # Try to play as Sound on tts_channel (most seamless)
            played = False
            try:
                if tts_channel is not None:
                    try:
                        sound = mixer.Sound(temp_filename)
                        # pause music channel safely
                        try:
                            with _music_lock:
                                if music_channel is not None and music_channel.get_busy():
                                    music_channel.pause()
                        except Exception:
                            pass
                        tts_channel.play(sound)
                        # wait while TTS plays
                        while tts_channel.get_busy():
                            time.sleep(0.05)
                        # resume music
                        try:
                            with _music_lock:
                                if music_channel is not None:
                                    music_channel.unpause()
                        except Exception:
                            pass
                        played = True
                    except Exception as e:
                        safe_print("[TTS WARN] pygame Sound playback failed:", e)
                        traceback.print_exc()
                        played = False
            except Exception as e:
                safe_print("[TTS WARN] tts_channel playback error:", e)
                traceback.print_exc()
                played = False

            # Fallback: use global mixer.music to play the TTS mp3
            if not played:
                try:
                    safe_print("[TTS] Using mixer.music fallback for TTS playback.")
                    # Pause/reserve music_channel
                    try:
                        with _music_lock:
                            if music_channel is not None and music_channel.get_busy():
                                music_channel.pause()
                    except Exception:
                        pass
                    # Use mixer.music to play the TTS mp3 (mixer.music supports mp3 more often in some builds)
                    try:
                        mixer.music.load(temp_filename)
                        mixer.music.set_volume(TTS_VOLUME)
                        mixer.music.play()
                        while mixer.music.get_busy():
                            time.sleep(0.05)
                    except Exception as e:
                        safe_print("[TTS ERROR] mixer.music playback failed:", e)
                        traceback.print_exc()
                finally:
                    # resume music_channel
                    try:
                        with _music_lock:
                            if music_channel is not None:
                                music_channel.unpause()
                    except Exception:
                        pass

            # cleanup temp file
            try:
                if file_exists(temp_filename):
                    os.remove(temp_filename)
            except Exception:
                pass

    thread = threading.Thread(target=_worker, args=(text,), daemon=True)
    thread.start()

# --------------------------- Music utility -----------------------------------
def play_music_for_emotion(emotion: str):
    """
    Load and loop background music for the detected emotion on dedicated music_channel.
    If music_channel unavailable, fallback to mixer.music global.
    """
    global _current_music_file
    rec = RECOMMENDATIONS.get(emotion, RECOMMENDATIONS["neutral"])
    music_path = rec.get("music")
    with _music_lock:
        if not music_path or not file_exists(music_path):
            safe_print(f"[MUSIC WARNING] Missing file for emotion '{emotion}': {music_path}")
            # stop any playing
            try:
                if music_channel is not None:
                    music_channel.stop()
                else:
                    mixer.music.stop()
            except Exception:
                pass
            _current_music_file = None
            return
        abs_path = os.path.abspath(music_path)
        try:
            if _current_music_file == abs_path and ((music_channel is not None and music_channel.get_busy()) or mixer.music.get_busy()):
                # already playing
                return
            # Stop any old music
            try:
                if music_channel is not None:
                    music_channel.stop()
                else:
                    mixer.music.stop()
            except Exception:
                pass

            # Try loading as Sound and play on music_channel (preferred)
            if music_channel is not None:
                try:
                    sound = mixer.Sound(music_path)
                    # play loop indefinitely (loops=-1)
                    music_channel.play(sound, loops=-1)
                    music_channel.set_volume(MUSIC_VOLUME)
                    _current_music_file = abs_path
                    safe_print(f"[MUSIC] Playing (channel) {music_path} for emotion '{emotion}'")
                    return
                except Exception as e:
                    safe_print("[MUSIC WARN] Sound playback failed, falling back to mixer.music:", e)
                    traceback.print_exc()
                    # fall through to mixer.music fallback

            # Fallback: use global mixer.music
            try:
                mixer.music.load(music_path)
                mixer.music.set_volume(MUSIC_VOLUME)
                mixer.music.play(loops=-1)
                _current_music_file = abs_path
                safe_print(f"[MUSIC] Playing (mixer.music) {music_path} for emotion '{emotion}'")
                return
            except Exception as e:
                safe_print("[MUSIC ERROR] mixer.music playback failed:", e)
                traceback.print_exc()
                _current_music_file = None
        except Exception as e:
            safe_print("[MUSIC ERROR] Unexpected:", e)
            traceback.print_exc()
            _current_music_file = None


def stop_music():
    global _current_music_file
    with _music_lock:
        try:
            if music_channel is not None:
                music_channel.stop()
            else:
                mixer.music.stop()
        except Exception:
            pass
        _current_music_file = None

# --------------------------- Face utilities ----------------------------------
_haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def haar_detect_face(gray):
    faces = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
    x, y, w, h = faces[0]
    return (int(x), int(y), int(w), int(h))

def create_tracker_by_name(name="CSRT"):
    try:
        if name.upper() == "CSRT":
            return cv2.TrackerCSRT_create()
        if name.upper() == "KCF":
            return cv2.TrackerKCF_create()
        if name.upper() == "MOSSE":
            # different OpenCV versions expose MOSSE differently
            if hasattr(cv2.legacy, "TrackerMOSSE_create"):
                return cv2.legacy.TrackerMOSSE_create()
            if hasattr(cv2, "TrackerMOSSE_create"):
                return cv2.TrackerMOSSE_create()
            return cv2.TrackerMOSSE_create()
    except Exception:
        # fallback to CSRT
        try:
            return cv2.TrackerCSRT_create()
        except Exception as e:
            safe_print("[TRACKER ERROR] Could not create tracker:", e)
            raise

class SmoothBox:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.prev = None
    def update(self, box):
        if box is None:
            return self.prev
        if self.prev is None:
            self.prev = box
            return box
        px, py, pw, ph = self.prev
        nx, ny, nw, nh = box
        sx = int(px + self.alpha * (nx - px))
        sy = int(py + self.alpha * (ny - py))
        sw = int(pw + self.alpha * (nw - pw))
        sh = int(ph + self.alpha * (nh - ph))
        self.prev = (sx, sy, sw, sh)
        return self.prev
    def reset(self):
        self.prev = None

box_smoother = SmoothBox(alpha=0.4)

# --------------------------- DeepFace helpers --------------------------------
def parse_emotion_dict(res) -> dict:
    if res is None:
        return None
    if isinstance(res, list):
        res = res[0]
    em = None
    if isinstance(res, dict):
        if 'emotion' in res and isinstance(res['emotion'], dict):
            em = {k.lower(): float(v) for k,v in res['emotion'].items()}
        elif 'dominant_emotion' in res:
            dom = str(res['dominant_emotion']).lower()
            em = {k: (0.9 if k == dom else 0.1/(len(EMOTION_LIST)-1)) for k in EMOTION_LIST}
    if em is None:
        return None
    normalized = {}
    total = 0.0
    for k in EMOTION_LIST:
        v = em.get(k, 0.0)
        normalized[k] = float(v)
        total += normalized[k]
    if total > 0:
        for k in normalized: normalized[k] = normalized[k] / total
    else:
        for k in normalized: normalized[k] = 1.0/len(normalized)
    return normalized


def wrap_text_lines(text, max_chars=36):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len((cur + " " + w).strip()) <= max_chars:
            cur = (cur + " " + w).strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines

# --------------------------- Main Application --------------------------------
def main():
    safe_print("Starting EmotiDust v5 (stable) — Fullscreen 1920x1080")
    cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam. Check index/permissions.")

    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    except Exception:
        pass

    # Polished welcome text
    welcome_text = (
        "Welcome to EmotiDust — your smart mood companion. "
        "Please sit comfortably, face the camera, and relax. "
        "In a few seconds, I will detect your mood and recommend matching music and scents."
    )
    safe_print("[WELCOME] Speaking welcome message...")
    speak_nonblocking(welcome_text)
    welcome_start = time.time()
    WELCOME_SECONDS = 5.0
    while time.time() - welcome_start < WELCOME_SECONDS:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        left = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
        sidebar = np.ones((CAM_HEIGHT, SIDEBAR_WIDTH, 3), dtype=np.uint8) * 240
        cv2.putText(sidebar, "WELCOME TO EMOTIDUST", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20,80,150), 3)
        cv2.putText(sidebar, "Initializing systems...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,80,0), 2)
        cv2.putText(sidebar, "Please center your face and relax.", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80,0,0), 2)
        cv2.putText(sidebar, "Detection will start shortly...", (20, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,80), 2)
        combined = cv2.hconcat([left, sidebar])
        combined = cv2.resize(combined, (TARGET_WIDTH, TARGET_HEIGHT))
        cv2.imshow(WINDOW_NAME, combined)
        if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
            safe_print("[USER] Quit during welcome.")
            cap.release()
            cv2.destroyAllWindows()
            return

    last_analysis_time = 0.0
    prob_window = deque(maxlen=PROB_WINDOW_SIZE)
    top_history = deque(maxlen=TOP_HISTORY_SIZE)
    accepted_emotion = None
    hold_until = 0.0
    display_emotion = None
    current_scent = "Waiting..."
    current_message = ""
    bbox = (0,0,0,0)
    tracker = None
    tracker_initializing = False
    tracker_box = None
    box_smoother.reset()

    safe_print("[READY] Starting detection loop. Press Q or ESC to exit.")

    try:
        while True:
            ret, full_frame = cap.read()
            if not ret:
                safe_print("[CAMERA] Frame read failed.")
                break
            frame = cv2.flip(full_frame, 1)
            now = time.time()

            cam_frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            gray = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2GRAY)

            face_found = False
            if tracker is not None:
                try:
                    ok, tracked_box = tracker.update(cam_frame)
                except Exception:
                    ok = False
                    tracked_box = None
                if ok and tracked_box is not None:
                    x, y, w, h = tracked_box
                    x = max(0, int(x)); y = max(0, int(y)); w = max(0, int(w)); h = max(0, int(h))
                    if w < 40 or h < 40:
                        face_found = False
                    else:
                        face_found = True
                        tracker_box = (x, y, w, h)
                else:
                    tracker = None
                    tracker_box = None
                    face_found = False

            if not face_found:
                haar_box = haar_detect_face(gray)
                if haar_box is not None:
                    x, y, w, h = haar_box
                    try:
                        tracker = create_tracker_by_name(TRACKER_TYPE)
                        tracker.init(cam_frame, (x, y, w, h))
                        tracker_box = (x, y, w, h)
                        face_found = True
                    except Exception as e:
                        safe_print("[TRACKER INIT ERROR]", e)
                        tracker = None
                        tracker_box = None
                        face_found = False

            smooth_box = box_smoother.update(tracker_box if face_found else None)
            if smooth_box:
                bx, by, bw, bh = smooth_box
                bx = max(0, int(bx)); by = max(0, int(by)); bw = max(0, int(bw)); bh = max(0, int(bh))
                bbox = (bx, by, bw, bh)
            else:
                bbox = (0,0,0,0)

            if bbox != (0,0,0,0) and now >= hold_until and (now - last_analysis_time) >= PREDICTION_INTERVAL:
                last_analysis_time = now
                bx, by, bw, bh = bbox
                pad_x = int(bw * 0.15); pad_y = int(bh * 0.12)
                sx = max(0, bx - pad_x)
                sy = max(0, by - pad_y)
                ex = min(CAM_WIDTH, bx + bw + pad_x)
                ey = min(CAM_HEIGHT, by + bh + pad_y)
                face_roi = cam_frame[sy:ey, sx:ex].copy()
                if face_roi.size > 1000:
                    try:
                        analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=ENFORCE_DETECTION, detector_backend=DETECTOR_BACKEND)
                        em_probs = parse_emotion_dict(analysis)
                    except Exception as e:
                        safe_print("[DEEPFACE ERROR]", e)
                        em_probs = None
                else:
                    em_probs = None

                if em_probs:
                    prob_window.append(em_probs)
                    avg = {}
                    for k in EMOTION_LIST:
                        avg[k] = sum(d.get(k, 0.0) for d in prob_window) / len(prob_window)
                    sorted_avg = sorted(avg.items(), key=lambda kv: kv[1], reverse=True)
                    top_em, top_conf = sorted_avg[0]
                    second_conf = sorted_avg[1][1] if len(sorted_avg) > 1 else 0.0
                    top_history.append(top_em)
                    counter = Counter(top_history)
                    most_common, count = counter.most_common(1)[0]
                    majority_ok = (count >= (len(top_history)//2 + 1)) if len(top_history) > 0 else False

                    accept = False
                    if (top_conf >= CONF_MIN_CONF or (top_conf - second_conf) >= CONF_MARGIN) and majority_ok:
                        accept = True

                    if accept and (accepted_emotion != top_em):
                        accepted_emotion = top_em
                        display_emotion = accepted_emotion
                        rec = RECOMMENDATIONS.get(accepted_emotion, RECOMMENDATIONS["neutral"])
                        current_scent = rec.get("scent", "No suggestion")
                        current_message = rec.get("audio", "")
                        safe_print(f"[ACCEPTED] {accepted_emotion.upper()} (conf={top_conf:.2f})")

                        # 🗣️ Speak the recommendation clearly (includes scent + message)
                        tts_text = (
                            f"I detected that you look {accepted_emotion}. "
                            f"{current_message} "
                            f"The recommended scent is {current_scent}."
                        )
                        speak_nonblocking(tts_text)

                        # 🎵 Then play emotion-specific music
                        play_music_for_emotion(accepted_emotion)

                        hold_until = now + EMOTION_HOLD_TIME
                        prob_window.clear()
                        top_history.clear()
                else:
                    prob_window.clear()
                    top_history.clear()

            if accepted_emotion is not None and now >= hold_until:
                safe_print(f"[HOLD END] Previous emotion '{accepted_emotion}' hold ended.")
                stop_music()
                accepted_emotion = None
                display_emotion = None
                current_message = ""
                current_scent = "Waiting..."
                prob_window.clear()
                top_history.clear()
                box_smoother.reset()

            # UI drawing left area
            left_area = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            dx, dy, dw, dh = bbox
            if dw > 10 and dh > 10:
                color_map = {
                    "happy": (60,220,60),
                    "neutral": (200,200,200),
                    "sad": (200,100,80),
                    "angry": (40,40,220),
                    "surprise": (40,160,255),
                    "fear": (160,80,160),
                    "disgust": (80,180,100)
                }
                color = color_map.get(display_emotion, (0,220,220))
                x1 = max(0, dx); y1 = max(0, dy); x2 = min(CAM_WIDTH, dx+dw); y2 = min(CAM_HEIGHT, dy+dh)
                cv2.rectangle(left_area, (x1, y1), (x2, y2), color, max(2, int(3 * (CAM_WIDTH/1280))))
                label = (display_emotion or "DETECTING").upper()
                cv2.putText(left_area, label, (x1 + 6, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
            else:
                cv2.putText(left_area, "No face detected", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200,200,200), 2)

            sidebar = np.ones((CAM_HEIGHT, SIDEBAR_WIDTH, 3), dtype=np.uint8) * 240
            title_x = 20
            cv2.putText(sidebar, "EMOTIDUST — Smart Mood Recommender", (title_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40,40,60), 2)
            cv2.putText(sidebar, f"Emotion: {(display_emotion or 'DETECTING').upper()}", (title_x, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,120,160), 2)

            cv2.putText(sidebar, "Recommended Scent:", (title_x, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,80,80), 1)
            scent_lines = wrap_text_lines(current_scent, max_chars=28)
            sy = 210
            for ln in scent_lines:
                cv2.putText(sidebar, ln, (title_x, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0,90,0), 1, cv2.LINE_AA)
                sy += 30

            cv2.putText(sidebar, "Suggestion:", (title_x, sy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,80,80), 1)
            msg_lines = wrap_text_lines(current_message, max_chars=30)
            msg_y = sy + 42
            for ln in msg_lines:
                cv2.putText(sidebar, ln, (title_x, msg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80,0,90), 1, cv2.LINE_AA)
                msg_y += 28

            remaining = int(max(0, hold_until - now))
            if remaining > 0:
                cv2.putText(sidebar, f"Music playing — Next detect in: {remaining}s", (title_x, CAM_HEIGHT - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
            else:
                cv2.putText(sidebar, "Ready to detect", (title_x, CAM_HEIGHT - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,120,0), 2)
            cv2.putText(sidebar, "Press Q or ESC to quit", (title_x, CAM_HEIGHT - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,100,100), 1)

            combined = cv2.hconcat([left_area, sidebar])
            combined = cv2.resize(combined, (TARGET_WIDTH, TARGET_HEIGHT))
            cv2.imshow(WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord('q')]:
                safe_print("[USER] Quit requested.")
                break

    except KeyboardInterrupt:
        safe_print("[USER] KeyboardInterrupt.")
    except Exception as e:
        safe_print("[ERROR]", e)
        traceback.print_exc()
    finally:
        safe_print("[CLEANUP] Stopping music and releasing resources.")
        try:
            # Speak goodbye message (blocking briefly to allow TTS to play)
            goodbye_text = "Thank you for using EmotiDust. Goodbye!"
            try:
                speak_nonblocking(goodbye_text)
                # Wait briefly (up to 4 seconds) for TTS to start/play
                t0 = time.time()
                while time.time() - t0 < 4.0:
                    busy = False
                    try:
                        if tts_channel is not None:
                            busy = tts_channel.get_busy()
                        else:
                            busy = mixer.music.get_busy()
                    except Exception:
                        busy = False
                    if not busy:
                        break
                    time.sleep(0.08)
            except Exception:
                pass

            stop_music()
            if tts_channel is not None:
                try:
                    tts_channel.stop()
                except Exception:
                    pass
            try:
                mixer.music.stop()
            except Exception:
                pass
            try:
                mixer.quit()
            except Exception:
                pass
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        safe_print("EmotiDust v5 session ended.")

if __name__ == "__main__":
    main()