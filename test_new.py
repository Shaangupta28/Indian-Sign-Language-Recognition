import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
from gtts import gTTS
import pygame
import tempfile
import os
import threading
from deepface import DeepFace

# ── Config ────────────────────────────────────────────────────────────────────
SIGNS            = ['yes', 'no', 'question', 'repeat', 'ok', 'wait']
FRAMES           = 30
THRESHOLD        = 0.85
MAX_SIGNS        = 1
COOLDOWN_FRAMES  = 30
SILENCE_FRAMES   = 30
MODEL_PATH       = 'isl_model.keras'
TASK_PATH        = '/Users/yuvrajdhamija/Desktop/CVproject/hand_landmarker.task'
EMOTION_INTERVAL = 10   # run emotion detection every 10 frames (not every frame — too slow)

pygame.mixer.init()

def speak(text):
    def run():
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as f:
                tmp_path = f.name
            tts.save(tmp_path)
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            os.remove(tmp_path)
        except Exception as e:
            print(f"TTS error: {e}")
    threading.Thread(target=run, daemon=True).start()


current_emotion = 'neutral'
emotion_lock    = threading.Lock()

def detect_emotion_async(frame):
    """Run DeepFace in background so it doesn't block webcam"""
    def run():
        global current_emotion
        try:
            result = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )
            detected = result[0]['dominant_emotion']
            with emotion_lock:
                current_emotion = detected
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


EMOTION_COLORS = {
    'happy'    : (0, 255, 128),    # green
    'sad'      : (255, 100, 100),  # blue-ish
    'angry'    : (0, 0, 255),      # red
    'fear'     : (128, 0, 255),    # purple
    'surprise' : (0, 200, 255),    # yellow
    'disgust'  : (0, 128, 255),    # orange
    'neutral'  : (200, 200, 200),  # grey
    'confused' : (0, 165, 255),    # orange
}

SIGN_PHRASES = {
    'yes'      : 'Yes',
    'no'       : 'No',
    'question' : 'I have a question',
    'repeat'   : 'Can you repeat that',
    'ok'       : 'Ok understood',
    'wait'     : 'Please wait',
}


EMOTION_PHRASES = {

    ('question', 'confused') : 'I am confused, could you please explain again?',
    ('question', 'sad')      : 'I am struggling to understand, could you help?',
    ('question', 'happy')    : 'I have an interesting question!',
    ('question', 'fear')     : 'Sorry to interrupt, I have a question',
    ('question', 'angry')    : 'I still do not understand, I have a question',
    ('question', 'surprise') : 'Oh wait, I have a question!',
    ('question', 'neutral')  : 'I have a question',


    ('repeat', 'confused')   : 'I did not understand, please repeat slowly',
    ('repeat', 'sad')        : 'I am lost, could you please repeat that?',
    ('repeat', 'angry')      : 'I still cannot hear you, please repeat',
    ('repeat', 'fear')       : 'Sorry, could you please repeat that?',
    ('repeat', 'happy')      : 'That was great, could you repeat it?',
    ('repeat', 'neutral')    : 'Can you repeat that?',


    ('yes', 'happy')         : 'Yes, I completely understand!',
    ('yes', 'sad')           : 'Yes but I am still a bit confused',
    ('yes', 'angry')         : 'Yes I heard you',
    ('yes', 'surprise')      : 'Oh yes, I see now!',
    ('yes', 'neutral')       : 'Yes',
    ('yes', 'confused')      : 'Yes but could you clarify?',


    ('no', 'angry')          : 'No, I strongly disagree',
    ('no', 'sad')            : 'No unfortunately I do not understand',
    ('no', 'happy')          : 'No but I am ok with that!',
    ('no', 'fear')           : 'No please, I am not ready',
    ('no', 'neutral')        : 'No',
    ('no', 'confused')       : 'No I am confused',


    ('wait', 'fear')         : 'Please wait, I am having trouble',
    ('wait', 'angry')        : 'Please wait, this is too fast',
    ('wait', 'sad')          : 'Please wait, I need a moment',
    ('wait', 'neutral')      : 'Please wait',
    ('wait', 'happy')        : 'Wait, something interesting came up!',


    ('ok', 'happy')          : 'Ok, that makes perfect sense!',
    ('ok', 'sad')            : 'Ok, I will try to follow along',
    ('ok', 'confused')       : 'Ok but I am still not fully sure',
    ('ok', 'neutral')        : 'Ok understood',
    ('ok', 'surprise')       : 'Oh ok, I did not know that!',
}

def build_sentence(signs, emotion):

    if len(signs) == 0:
        return ''


    if len(signs) == 1:
        key = (signs[0], emotion)
        return EMOTION_PHRASES.get(key, SIGN_PHRASES.get(signs[0], signs[0]))


    result = []
    for sign in signs:
        key = (sign, emotion)
        phrase = EMOTION_PHRASES.get(key, SIGN_PHRASES.get(sign, sign))
        result.append(phrase)

    return '. '.join(result)


model = load_model(MODEL_PATH)
print("✅ Model loaded!")


BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=TASK_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

def extract_landmarks(result):
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z] for lm in hand]).flatten()
    return np.zeros(63)

def draw_hands(frame, result):
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            for lm in hand:
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)


sequence        = deque(maxlen=FRAMES)
prediction      = ''
confidence      = 0.0
pred_color      = (0, 255, 0)
sentence        = []
last_sign       = ''
sign_cooldown   = 0
silence_counter = 0
frame_counter   = 0   # counts frames to trigger emotion detection interval
senetence_emotion = 'neutral'

# ── Main loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(1)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        frame_counter += 1

        # ── Emotion detection every 10 frames ──
        # DeepFace is slow so we don't run it every frame
        # Every 10 frames = ~3 times per second which is enough
        if frame_counter % EMOTION_INTERVAL == 0:
            detect_emotion_async(frame.copy())

        # Read current emotion safely
        with emotion_lock:
            emotion = current_emotion

        # ── Hand detection ──
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect(mp_image)
        draw_hands(frame, result)

        landmarks    = extract_landmarks(result)
        hand_present = result.hand_landmarks is not None and len(result.hand_landmarks) > 0

        # ── Silence detection ──
        if not hand_present:
            silence_counter += 1
        else:
            silence_counter = 0

        # ── Auto speak on silence ──
        if silence_counter == SILENCE_FRAMES and sentence:
            full_sentence = build_sentence(sentence, sentence_emotion)
            print(f"🔊 [{sentence_emotion.upper()}] Speaking: {full_sentence}")
            speak(full_sentence)
            sentence = []
            last_sign = ''
            silence_counter = 0
            sentence_emotion = 'neutral'  # reset for next sentence

        # ── Cooldown tick ──
        if sign_cooldown > 0:
            sign_cooldown -= 1

        # ── Predict ──
        sequence.append(landmarks)

        if len(sequence) == FRAMES and hand_present:
            input_data  = np.expand_dims(list(sequence), axis=0)
            predictions = model.predict(input_data, verbose=0)[0]
            confidence  = np.max(predictions)
            pred_idx    = np.argmax(predictions)

            if confidence > THRESHOLD:
                prediction = SIGNS[pred_idx]
                pred_color = (0, 255, 0)

                if sign_cooldown == 0 and prediction != last_sign:
                    if len(sentence) < MAX_SIGNS:
                        if len(sentence) == 0:
                            sentence_emotion = emotion
                        sentence.append(prediction)
                        last_sign = prediction
                        sign_cooldown = COOLDOWN_FRAMES
                        print(f"✅ [{sentence_emotion.upper()}] Added: {prediction} → {sentence}")
            else:
                prediction = '...'
                pred_color = (0, 165, 255)
                last_sign  = ''

        elif not hand_present:
            prediction = '...'
            pred_color = (100, 100, 100)
            last_sign  = ''

        # ── UI ────────────────────────────────────────────────────────────────

        emotion_color = EMOTION_COLORS.get(emotion, (200, 200, 200))

        # Top bar — sign prediction
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(frame, f'Sign: {prediction.upper()}', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, pred_color, 3)
        cv2.putText(frame, f'{confidence*100:.1f}%', (w-120, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Emotion bar
        cv2.rectangle(frame, (0, 60), (w, 100), (20, 20, 20), -1)
        cv2.putText(frame, f'Emotion: {emotion.upper()}', (20, 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, emotion_color, 2)

        # Preview of what sentence WILL say
        if sentence:
            preview = build_sentence(sentence, emotion)
            cv2.putText(frame, f'>> {preview[:60]}', (20, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Sentence bar
        cv2.rectangle(frame, (0, 100), (w, 140), (30, 30, 30), -1)
        sentence_display = '  →  '.join(sentence) if sentence else 'waiting for signs...'
        cv2.putText(frame, sentence_display, (20, 128),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f'{len(sentence)}/{MAX_SIGNS}', (w-80, 128),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Silence bar
        if sentence and silence_counter > 0:
            silence_pct = int((silence_counter / SILENCE_FRAMES) * 200)
            cv2.rectangle(frame, (20, h-60), (220, h-40), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, h-60), (20+silence_pct, h-40), (0, 255, 255), -1)
            cv2.putText(frame, 'Auto speak on pause...', (225, h-44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Cooldown bar
        if sign_cooldown > 0:
            bar_len = int(((COOLDOWN_FRAMES - sign_cooldown) / COOLDOWN_FRAMES) * 200)
            cv2.rectangle(frame, (20, h-30), (220, h-10), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, h-30), (20+bar_len, h-10), (0, 165, 255), -1)
            cv2.putText(frame, 'Next sign ready...', (225, h-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.rectangle(frame, (20, h-30), (220, h-10), (0, 255, 0), -1)
            cv2.putText(frame, 'Ready!', (225, h-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.putText(frame, 'Lower hand to speak   Q: quit', (20, h-75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow('ISL Meet — Emotion Aware', frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()