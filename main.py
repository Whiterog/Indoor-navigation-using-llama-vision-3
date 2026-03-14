import cv2
import numpy as np
import requests, base64
import speech_recognition as sr
import pyttsx3
from tkinter import Tk, filedialog
import re
import threading
import queue

# ================== VLM SETTINGS ==================
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
API_KEY = "" # Use your actual key

# ================== GLOBAL VARIABLES & QUEUE ==================
task_queue = queue.Queue()
current_action = "WAITING..."
sent_frame_display = None
is_video = False # Tracks if we are using a video file or live cam

# This event acts as a flag. When set, it tells the video loop to pause.
processing_event = threading.Event() 

# ================== BACKGROUND WORKER THREAD ==================
def background_worker():
    global current_action, sent_frame_display
    
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    def speak(text):
        print("🔊", text)
        engine.say(text)
        engine.runAndWait()

    while True:
        task = task_queue.get()
        if task is None:
            break

        action, frame = task
        sent_frame_display = frame.copy()

        if action == "identify":
            current_action = "Identifying room..."
            result = vlm_identify_place(frame)
            print(result)

            room_match = re.search(r"Room:\s*(.*?)\s*(Side:|$)", result)
            side_match = re.search(r"Side:\s*(.*?)\s*(Before:|$)", result)

            room = room_match.group(1).strip() if room_match else "Unknown"
            side = side_match.group(1).strip() if side_match else "Unknown"

            speak(f"You are at {room}. It is on the {side} side.")
            current_action = f"{room} ({side})"

        elif action == "navigate":
            current_action = "Detecting current location..."
            current_result = vlm_identify_place(frame)
            print("Current Location:", current_result)

            room_match = re.search(r"Room:\s*(.*?)\s*(Side:|$)", current_result)
            current_room = room_match.group(1).strip() if room_match else "Unknown"

            speak(f"You are at {current_room}. Tell me your destination.")
            current_action = "Listening for destination..."

            with mic as source:
                recognizer.adjust_for_ambient_noise(source)
                try:
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                    destination = recognizer.recognize_google(audio)
                    print("Destination:", destination)
                    current_action = f"Routing to {destination}..."

                    nav_result = vlm_navigate(current_room, destination)
                    print("Navigation:", nav_result)

                    speak(nav_result)
                    current_action = "Navigation complete."
                except sr.WaitTimeoutError:
                    speak("I didn't hear anything.")
                    current_action = "Timeout waiting for audio."
                except Exception as e:
                    speak("I could not understand the destination.")
                    current_action = "Failed to understand audio."

        elif action == "describe":
            current_action = "Analyzing surroundings..."
            description = vlm_describe(frame)
            print("Scene Description:", description)
            
            speak(description)
            current_action = "Description complete."

        # Mark the task as done and clear the processing flag so the video resumes
        processing_event.clear()
        task_queue.task_done()

# ================== VLM API FUNCTIONS ==================
def vlm_identify_place(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    image_b64 = base64.b64encode(buffer).decode()
    headers = {"Authorization": API_KEY, "Accept": "application/json"}
    prompt = "You are an indoor navigation assistant.\nIMPORTANT:\n- Identify ONLY ONE room visible.\n- Do NOT list all rooms.\n- If unsure return Unknown.\nFloor layout:\nStarting Lift, LEFT SIDE: Gents Toilet -> Stair(Downward) -> Prof Tanmay De -> Subrata Nandi -> Dr Suvamoy Chandra -> Sujoy Saha -> Dr Abhijit Sharma -> Dr Surajit Das -> Stair(Upward) -> End\nStarting Lift, RIGHT Side:CSE 204 -> CSE 205\nReturn strictly:\nRoom: <name>\nSide: <Left  or Right >\nBefore: <room or None>\nAfter: <room or None>"
    payload = {
        "model": "meta/llama-3.2-11b-vision-instruct",
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}],
        "max_tokens": 150, "temperature": 0.0, "stream": False
    }
    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return "Room: Unknown Side: Unknown Before: None After: None"

def vlm_navigate(current_room, destination):
    headers = {"Authorization": API_KEY, "Accept": "application/json"}
    prompt = f"You are an intelligent indoor navigation assistant.\nFloor Layout:\nLEFT Side: Lift -> Gents Toilet -> Stair(Downward) -> Prof Tanmay De -> Subrata Nandi -> Dr Suvamoy Chandra -> Sujoy Saha -> Dr Abhijit Sharma -> Dr Surajit Das -> Stair(Upward) -> End\nRIGHT Side: Lift -> CSE 204 -> CSE 205\nCurrent location: {current_room}\nDestination: {destination}\nDetermine:\n- If same side or different\n- Whether destination is ahead or behind\n- Fastest walking direction\n- What room comes next\nReply short like a GPS assistant."
    payload = {
        "model": "meta/llama-3.2-11b-vision-instruct",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200, "temperature": 0.2, "stream": False
    }
    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return "Navigation could not be generated."

def vlm_describe(frame):
    """New function to ask the VLM to describe the scene generally."""
    _, buffer = cv2.imencode(".jpg", frame)
    image_b64 = base64.b64encode(buffer).decode()
    headers = {"Authorization": API_KEY, "Accept": "application/json"}
    
    # We ask it to be concise so the text-to-speech doesn't talk forever
    prompt = "Describe briefly what you see in this picture in 1 to 3 short sentences."
    
    payload = {
        "model": "meta/llama-3.2-11b-vision-instruct",
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}],
        "max_tokens": 150, "temperature": 0.4, "stream": False
    }
    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return "I encountered an error trying to describe the image."

# ================== INPUT SOURCE ==================
menu = np.zeros((300, 700, 3), dtype=np.uint8)
cv2.putText(menu, "Press V - Video File", (120, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.putText(menu, "Press D - DroidCam", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

cv2.imshow("Input Selector", menu)
key = cv2.waitKey(0) & 0xFF
cv2.destroyWindow("Input Selector")

if key == ord('v'):
    is_video = True  # Set the flag!
    root = Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename()
    root.destroy()
    cap = cv2.VideoCapture(video_path)
elif key == ord('d'):
    is_video = False
    droid_url = input("Enter DroidCam URL: ").strip()
    cap = cv2.VideoCapture(droid_url)
else:
    exit()

if not cap.isOpened():
    print("❌ Could not open source")
    exit()

print("\nPress B = Detect current room")
print("Press N = Navigate to room")
print("Press M = Describe surroundings")
print("Press ESC to exit\n")

worker_thread = threading.Thread(target=background_worker, daemon=True)
worker_thread.start()

# We need to store the last frame so we can keep drawing it while paused
last_frame = None

# ================== MAIN LOOP ==================
while True:
    # --- PAUSE LOGIC ---
    # Only read a new frame if we are NOT (in video mode AND currently processing)
    if not (is_video and processing_event.is_set()):
        ret, frame = cap.read()
        if not ret:
            break
        last_frame = frame.copy()
    else:
        # Re-use the last frame so the OpenCV window stays responsive and doesn't freeze
        frame = last_frame.copy()

    # Main Live Display
    display = cv2.resize(frame, (960, 540))
    cv2.putText(display, current_action, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Add a visual indicator if the video is paused
    if is_video and processing_event.is_set():
        cv2.putText(display, "VIDEO PAUSED - PROCESSING...", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
    cv2.imshow("Campus Navigation", display)

    # Secondary "Sent Frame" Display
    if sent_frame_display is not None:
        sent_display = cv2.resize(sent_frame_display, (480, 270))
        cv2.imshow("Sent Frame (VLM Target)", sent_display)

    key = cv2.waitKey(15) & 0xFF

    if key == 27: # ESC
        break
    elif key == ord("b"):
        if not processing_event.is_set():
            processing_event.set() # Trigger the pause
            task_queue.put(("identify", frame.copy()))
    elif key == ord("n"):
        if not processing_event.is_set():
            processing_event.set() # Trigger the pause
            task_queue.put(("navigate", frame.copy()))
    elif key == ord("m"):
        if not processing_event.is_set():
            processing_event.set() # Trigger the pause
            task_queue.put(("describe", frame.copy()))

# Cleanup
task_queue.put(None)
cap.release()
cv2.destroyAllWindows()