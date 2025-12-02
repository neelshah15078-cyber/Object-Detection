import cv2
import numpy as np
import google.generativeai as genai
import threading
import time
from PIL import Image

# --- CONFIGURATION ---
API_KEY = "AIzaSyBXoDGX1yHyB_YG_0b7gRSOjjJiFgUBq0w"  # <--- PASTE YOUR KEY HERE
genai.configure(api_key=API_KEY)

# --- HELPER: FIND WORKING MODEL ---
def get_available_model():
    """
    Tries to find the best available Flash model to avoid 404 errors
    if specific versions (like 1.5 or 2.0) are retired.
    """
    try:
        preferred_models = ['gemini-2.5-flash', 'gemini-2.0-flash', 'gemini-1.5-flash']
        available = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        
        # 1. Try to match preferred exact names
        for pref in preferred_models:
            for model_name in available:
                if pref in model_name:
                    print(f"Model found: {model_name}")
                    return genai.GenerativeModel(model_name)
        
        # 2. Fallback: Just grab the first "flash" model available
        for model_name in available:
            if "flash" in model_name:
                print(f"Fallback Model found: {model_name}")
                return genai.GenerativeModel(model_name)

        # 3. Last Resort: Grab the first available model
        print(f"Warning: No 'flash' model found. Using {available[0]}")
        return genai.GenerativeModel(available[0])
        
    except Exception as e:
        print(f"Error listing models: {e}. Defaulting to hardcoded 'gemini-2.5-flash'.")
        return genai.GenerativeModel('gemini-2.5-flash')

# Initialize Model
print("Initializing Gemini AI...")
model = get_available_model()

# CSS Color equivalents
COLOR_BG = (23, 17, 13)       # #0d1117
COLOR_SIDEBAR = (34, 27, 22)  # #161b22
COLOR_ITEM_BG = (45, 38, 33)  # #21262d
COLOR_TEXT = (255, 255, 255)  # White

# Global variables
current_detections = ["Initializing..."]
is_processing = False

def analyze_frame_with_gemini(frame_rgb):
    global current_detections, is_processing
    is_processing = True
    
    try:
        pil_img = Image.fromarray(frame_rgb)
        
        # Prompt
        prompt = "Identify the top 5 physical objects visible in this image. Return ONLY a comma-separated list. Example: Laptop, Coffee Mug, Phone"
        
        response = model.generate_content([prompt, pil_img])
        
        # Process text
        text = response.text.strip()
        items = [item.strip() for item in text.split(',')]
        
        # Clean up empty strings or errors
        items = [i for i in items if i and len(i) < 20]
        
        if items:
            current_detections = items[:6]
        else:
            current_detections = ["Nothing detected"]
            
    except Exception as e:
        print(f"API Error: {e}")
        current_detections = ["Detection Error"]
    
    finally:
        is_processing = False

def draw_sidebar(height, width, objects):
    sidebar = np.zeros((height, width, 3), dtype=np.uint8)
    sidebar[:] = COLOR_SIDEBAR
    
    # Title
    cv2.putText(sidebar, "Detected Objects", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)
    
    # List Items
    y_offset = 80
    for item in objects:
        # Item Background
        cv2.rectangle(sidebar, (10, y_offset - 25), (width - 10, y_offset + 10), COLOR_ITEM_BG, -1)
        # Text
        cv2.putText(sidebar, item.title(), (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1)
        y_offset += 50
        
    return sidebar

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    cap.set(3, 800)
    cap.set(4, 600)

    last_analysis_time = 0
    analysis_interval = 1.5 # Seconds

    print("Starting Video Feed... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        
        # --- API THREADING ---
        current_time = time.time()
        if (current_time - last_analysis_time > analysis_interval) and not is_processing:
            last_analysis_time = current_time
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            thread = threading.Thread(target=analyze_frame_with_gemini, args=(frame_rgb,))
            thread.daemon = True
            thread.start()

        # --- DRAW UI ---
        sidebar_width = 300
        # Resize frame to fit next to sidebar if needed, or just attach
        # Here we just stack them.
        
        sidebar_img = draw_sidebar(h, sidebar_width, current_detections)
        final_display = np.hstack((frame, sidebar_img))
        
        cv2.imshow('Gemini AI Object Detection', final_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
'''[[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQGFcAc95RF-Bcf_xbH4HX86E1eJX3JOIRsF54ZLIQZdj4rGwvJIpJEzEywsekvqDpfJpjMu6l8o1J-ynLg14TxgIqOjESQtu_tjToGY4HRnqZ_rbrxB163vd6rGEQ5ytiE_LKoAtleaSyvIDv-eCFv__p-dhP2RwRcTomE9IoXubfG3gQVq9y2xbZrm4mv-frzWDLPYEIkgkDEDKNFL-7V8quIjziBdx3hWkRVXmSW3je3qHGQM67OQ)]
'''
