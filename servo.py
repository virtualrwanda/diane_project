#!/usr/bin/env python3
import os
import subprocess
import threading
import time
import json
import requests
from collections import deque
from datetime import datetime
from pathlib import Path

import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ================================
# 1. CONFIGURATION
# ================================
# -- API SETTINGS --
API_BASE_URL = "https://smartbin.mgrfcompany.rw/insert_data.php"

# -- GPIO PINS --
IR_OBSTACLE_PIN = 25
BUZZER_PIN = 16
LED_PIN = 18
GAS_SENSOR_PIN = 27
METAL_SENSOR_PIN = 17
# Note: Servos are handled by Arduino, so no GPIO pins needed here.

# Ultrasonic Sensors
BIN_TRIGa = 6
BIN_ECHOa = 13
PROXIMITY_TRIGb = 23
PROXIMITY_ECHOb = 24

# -- BIN DIMENSIONS (cm) --
BIN_EMPTY_HEIGHT_CM = 58.98
BIN_FULL_HEIGHT_CM = 8.0
BIN_EMPTY_HEIGHT_CMb = 38.98
BIN_FULL_HEIGHT_CMb = 8.0

# -- SYSTEM SETTINGS --
MODEL_PATH = "best.pt"
VIDEO_FILE = "video.h264"
FRAME_DIR = "processed_frames"
BAUD_RATE = 9600
RECORD_DURATION_MS = 4000

CLASS_MAPPING = {
    "metal": "METAL", "can": "METAL", "iron": "METAL",
    "plastic": "PLASTICS", "bottle": "PLASTICS",
    "trash": "IMYANDA", "waste": "IMYANDA"
}

os.makedirs(FRAME_DIR, exist_ok=True)
RECORD_CMD = ["libcamera-vid", "-t", str(RECORD_DURATION_MS), "--nopreview", "-o", VIDEO_FILE]

# ================================
# 2. CLOUD SYNC FUNCTION
# ================================
def upload_data_to_cloud(payload):
    """Sends JSON data to the PHP API in a background thread"""
    def _send():
        try:
            print("☁️ Uploading data to cloud...")
            headers = {'Content-Type': 'application/json'}
            response = requests.post(API_BASE_URL, data=json.dumps(payload), headers=headers, timeout=10)
            
            if response.status_code == 200:
                print(f"✅ Cloud Sync Success: {response.text}")
            else:
                print(f"⚠️ Cloud Sync Error {response.status_code}: {response.text}")
        except Exception as e:
            print(f"❌ Cloud Connection Failed: {e}")

    threading.Thread(target=_send, daemon=True).start()

# ================================
# 3. HARDWARE MANAGER
# ================================
class HardwareManager:
    def __init__(self):
        self.gpio_available = False
        self.running = True
        
        # Shared Data Variables
        self.data = {
            "metal": False, "gas": False, "ir": False,
            "dist_a": 0.0, "dist_b": 0.0
        }

        try:
            import RPi.GPIO as GPIO
            self.GPIO = GPIO
            self.GPIO.setmode(self.GPIO.BCM)
            self.GPIO.setwarnings(False)
            
            # Inputs
            self.GPIO.setup(IR_OBSTACLE_PIN, self.GPIO.IN, pull_up_down=self.GPIO.PUD_DOWN)
            self.GPIO.setup(METAL_SENSOR_PIN, self.GPIO.IN, pull_up_down=self.GPIO.PUD_DOWN)
            self.GPIO.setup(GAS_SENSOR_PIN, self.GPIO.IN, pull_up_down=self.GPIO.PUD_DOWN)
            self.GPIO.setup(BIN_ECHOa, self.GPIO.IN)
            self.GPIO.setup(PROXIMITY_ECHOb, self.GPIO.IN)
            
            # Outputs
            self.GPIO.setup(BIN_TRIGa, self.GPIO.OUT)
            self.GPIO.setup(PROXIMITY_TRIGb, self.GPIO.OUT)
            self.GPIO.setup(BUZZER_PIN, self.GPIO.OUT)
            self.GPIO.setup(LED_PIN, self.GPIO.OUT)
            
            self.GPIO.output(BIN_TRIGa, False)
            self.GPIO.output(PROXIMITY_TRIGb, False)
            
            self.gpio_available = True
            print("✅ Hardware Initialized")
            
            self.thread = threading.Thread(target=self._sensor_loop, daemon=True)
            self.thread.start()
            
        except Exception as e:
            print(f"❌ GPIO Error: {e}")

    def _measure_distance(self, trig, echo):
        if not self.gpio_available: return 0.0
        self.GPIO.output(trig, True)
        time.sleep(0.00001)
        self.GPIO.output(trig, False)

        start = time.time()
        stop = time.time()
        timeout = time.time() + 0.04 

        while self.GPIO.input(echo) == 0:
            start = time.time()
            if start > timeout: return 0.0

        while self.GPIO.input(echo) == 1:
            stop = time.time()
            if stop > timeout: return 0.0

        elapsed = stop - start
        return (elapsed * 34300) / 2

    def _sensor_loop(self):
        while self.running and self.gpio_available:
            try:
                self.data["metal"] = (self.GPIO.input(METAL_SENSOR_PIN) == 0)
                self.data["ir"] = (self.GPIO.input(IR_OBSTACLE_PIN) == 1)
                self.data["gas"] = (self.GPIO.input(GAS_SENSOR_PIN) == 0)
                
                self.data["dist_a"] = self._measure_distance(BIN_TRIGa, BIN_ECHOa)
                time.sleep(0.05)
                self.data["dist_b"] = self._measure_distance(PROXIMITY_TRIGb, PROXIMITY_ECHOb)
                
                time.sleep(0.1)
            except Exception as e:
                print(f"Sensor Loop Error: {e}")

    def get_latest(self):
        return self.data

    def get_bin_percentages(self):
        d = self.data
        fill_a = 0
        if d['dist_a'] > 0:
            fill_a = (BIN_EMPTY_HEIGHT_CM - d['dist_a']) / (BIN_EMPTY_HEIGHT_CM - BIN_FULL_HEIGHT_CM) * 100
            fill_a = max(0, min(100, fill_a))
            
        fill_b = 0
        if d['dist_b'] > 0:
            fill_b = (BIN_EMPTY_HEIGHT_CMb - d['dist_b']) / (BIN_EMPTY_HEIGHT_CMb - BIN_FULL_HEIGHT_CMb) * 100
            fill_b = max(0, min(100, fill_b))
            
        return round(fill_a, 2), round(fill_b, 2)

    def cleanup(self):
        self.running = False
        if self.gpio_available:
            self.GPIO.cleanup()

# ================================
# 4. SERIAL & UTILS
# ================================
def send_serial(command):
    try:
        import serial
        for port in ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB0"]:
            if os.path.exists(port):
                with serial.Serial(port, BAUD_RATE, timeout=2) as ser:
                    time.sleep(2) 
                    msg = f"CLASS:{command}\n"
                    ser.write(msg.encode('utf-8'))
                    return True
    except:
        return False
    return False

def draw_overlay(img, text, conf):
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    label = f"{text} {conf:.1%}"
    bbox = draw.textbbox((0, 0), label, font=font)
    w = bbox[2] - bbox[0] + 20
    h = bbox[3] - bbox[1] + 20
    
    draw.rectangle([10, 10, 10+w, 10+h], fill="#00ff00", outline="black", width=2)
    draw.text((20, 20), label, font=font, fill="black")
    return img

# ================================
# 5. PIPELINE LOGIC
# ================================
def process_pipeline(model, hw, update_gui_cb, update_plot_cb):
    video_path = Path(VIDEO_FILE)
    
    # 1. Force Delete OLD video
    if video_path.exists():
        try: video_path.unlink()
        except: pass

    # 2. Record
    try:
        subprocess.run(RECORD_CMD, check=True)
    except:
        update_gui_cb("Camera Error", 0.0, None)
        return

    # 3. Process
    ts = datetime.now().strftime("%H%M%S")
    temp_dir = Path("temp_frames")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    subprocess.run(["ffmpeg", "-i", VIDEO_FILE, "-vf", "fps=2", str(temp_dir / "f_%03d.jpg")], capture_output=True)
    
    best_conf = 0.0
    best_class = "Unknown"
    best_img_display = None 
    frames = sorted(temp_dir.glob("*.jpg"))
    
    if not frames:
        update_gui_cb("Error: No Frames", 0.0, None)
        return

    best_img_display = Image.open(frames[-1])

    # CHECK METAL SENSOR FIRST - BEFORE ANY PROCESSING
    sensor_data = hw.get_latest()
    metal_detected_by_sensor = sensor_data["metal"]
    original_class = "Unknown"
    
    # If metal sensor is true, we'll override ALL detections to metal
    if metal_detected_by_sensor:
        print("🔧 METAL SENSOR ACTIVATED - OVERRIDING ALL DETECTIONS TO METAL")
        
        # Still process frames for display, but force metal classification
        for fp in frames:
            img = Image.open(fp)
            results = model.predict(img, conf=0.5, verbose=False)[0]
            
            c_name = None
            c_conf = 0.0
            
            if hasattr(results, 'probs') and results.probs:
                c_name = results.names[results.probs.top1]
                c_conf = results.probs.top1conf.item()
            elif len(results.boxes) > 0:
                c_name = results.names[int(results.boxes.cls[0])]
                c_conf = results.boxes.conf[0].item()
                
            if c_name and c_conf > best_conf:
                best_conf = c_conf
                original_class = c_name  # Save original for display
                best_class = "metal"     # OVERRIDE to metal
                best_img_display = draw_overlay(img.copy(), "metal", c_conf)
        
        # Add metal sensor confirmation overlay
        if best_img_display:
            draw = ImageDraw.Draw(best_img_display)
            draw.rectangle([10, 60, 400, 110], fill="blue")
            draw.text((20, 70), "METAL SENSOR: DETECTED", fill="white", font=ImageFont.load_default())
            draw.text((20, 90), f"OVERRIDE: {original_class} → METAL", fill="white", font=ImageFont.load_default())
        
        final_cmd = "METAL"
        display_text = "Metal (Sensor Override ✅)"
        is_metal_confirmed = True
        
    else:
        # NORMAL PROCESSING - No metal detected by sensor
        for fp in frames:
            img = Image.open(fp)
            results = model.predict(img, conf=0.5, verbose=False)[0]
            
            c_name = None
            c_conf = 0.0
            
            if hasattr(results, 'probs') and results.probs:
                c_name = results.names[results.probs.top1]
                c_conf = results.probs.top1conf.item()
            elif len(results.boxes) > 0:
                c_name = results.names[int(results.boxes.cls[0])]
                c_conf = results.boxes.conf[0].item()
                
            if c_name and c_conf > best_conf:
                best_conf = c_conf
                best_class = c_name
                best_img_display = draw_overlay(img.copy(), c_name, c_conf)
        
        # Use normal classification mapping
        final_cmd = CLASS_MAPPING.get(best_class.lower(), "IMYANDA")
        display_text = best_class
        is_metal_confirmed = False

    # 5. GUI & Serial Updates
    if best_conf > 0:
        update_plot_cb(best_conf, best_class)

    update_gui_cb(display_text, best_conf, best_img_display)
    send_serial(final_cmd)
    
    # 6. API Data Upload
    bin_a_pct, bin_b_pct = hw.get_bin_percentages()
    
    api_payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "waste_category": final_cmd,
        "confidence": best_conf,
        "is_metal": is_metal_confirmed,
        "is_hazardous": sensor_data["gas"],
        "processing_result": "processed",
        "waste_detected": True,
        "metal_detected": metal_detected_by_sensor,
        "gas_detected": sensor_data["gas"],
        "bin_a_capacity": bin_a_pct,
        "bin_b_capacity": bin_b_pct,
        "original_classification": best_class if not metal_detected_by_sensor else "metal_override",
        "metal_sensor_override": metal_detected_by_sensor
    }
    
    upload_data_to_cloud(api_payload)
    
    # 7. Cleanup
    import shutil
    if temp_dir.exists(): shutil.rmtree(temp_dir)
    if video_path.exists():
        try: video_path.unlink()
        except: pass

# ================================
# 6. MAIN DASHBOARD GUI
# ================================
class SmartWasteDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Smart Waste Management System")
        self.geometry("1000x700")
        
        ctk.set_appearance_mode("Light") 
        ctk.set_default_color_theme("blue")
        
        self.hw = HardwareManager()
        self.model = YOLO(MODEL_PATH)
        self.recording = False
        
        self.plot_data_y = deque(maxlen=20)
        self.plot_data_x = deque(maxlen=20)
        self.plot_counter = 0
        
        self._setup_ui()
        self.update_sensors() 
        self.check_ir_trigger()

    def _setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=3)
        self.grid_rowconfigure(1, weight=1)

        # VIDEO
        self.frame_video = ctk.CTkFrame(self, fg_color="white") 
        self.frame_video.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        ctk.CTkLabel(self.frame_video, text="DETECTION FEED", font=("Arial", 14, "bold"), text_color="black").pack(pady=5)
        self.lbl_camera = ctk.CTkLabel(self.frame_video, text="Waiting for Object...", width=400, height=300, fg_color="#e0e0e0", text_color="black") 
        self.lbl_camera.pack(expand=True, fill="both", padx=10, pady=10)
        self.lbl_result = ctk.CTkLabel(self.frame_video, text="Last Detect: None", font=("Arial", 16, "bold"), text_color="#2980b9")
        self.lbl_result.pack(pady=10)

        # PLOT
        self.frame_plot = ctk.CTkFrame(self, fg_color="white")
        self.frame_plot.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        ctk.CTkLabel(self.frame_plot, text="MODEL PERFORMANCE", font=("Arial", 14, "bold"), text_color="black").pack(pady=5)
        self.fig, self.ax = plt.subplots(figsize=(5, 4), dpi=100)
        self.fig.patch.set_facecolor('white')
        self.ax.set_facecolor('white')
        self.ax.tick_params(axis='x', colors='black')
        self.ax.tick_params(axis='y', colors='black')
        self.ax.spines['bottom'].set_color('black')
        self.ax.spines['left'].set_color('black')
        self.ax.spines['top'].set_color('white')
        self.ax.spines['right'].set_color('white')
        self.line, = self.ax.plot([], [], 'o-', color='#27ae60', linewidth=2)
        self.ax.set_ylim(0, 1.1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame_plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # SENSORS
        self.frame_sensors = ctk.CTkFrame(self, fg_color="#f0f0f0")
        self.frame_sensors.grid(row=1, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        self.create_sensor_card("BIN A (Recycle)", "0%", "#d35400", 0) 
        self.create_sensor_card("BIN B (General)", "0%", "#8e44ad", 1) 
        self.create_sensor_card("METAL SENSOR", "SAFE", "#27ae60", 2) 
        self.create_sensor_card("GAS SENSOR", "CLEAN", "#2980b9", 3) 

    def create_sensor_card(self, title, value, color, col_idx):
        f = ctk.CTkFrame(self.frame_sensors, border_width=2, border_color=color, fg_color="white")
        f.grid(row=0, column=col_idx, padx=10, pady=10, sticky="ew")
        ctk.CTkLabel(f, text=title, font=("Arial", 10, "bold"), text_color="gray30").pack(pady=2)
        lbl = ctk.CTkLabel(f, text=value, font=("Arial", 20, "bold"), text_color=color)
        lbl.pack(pady=5)
        if "BIN A" in title: self.lbl_bin_a = lbl
        elif "BIN B" in title: self.lbl_bin_b = lbl
        elif "METAL" in title: self.lbl_metal = lbl
        elif "GAS" in title: self.lbl_gas = lbl

    def update_plot(self, conf, label):
        self.plot_counter += 1
        self.plot_data_x.append(self.plot_counter)
        self.plot_data_y.append(conf)
        self.line.set_data(self.plot_data_x, self.plot_data_y)
        self.ax.set_xlim(max(0, self.plot_counter - 20), self.plot_counter + 1)
        self.canvas.draw()

    def update_gui_result(self, text, conf, img):
        self.lbl_result.configure(text=f"{text} ({conf:.0%})")
        if img:
            ctk_img = ctk.CTkImage(img, size=(400, 300))
            self.lbl_camera.configure(image=ctk_img, text="")

    def check_ir_trigger(self):
        readings = self.hw.get_latest()
        if not self.recording and readings['ir']:
            self.start_detection_cycle()
        self.after(200, self.check_ir_trigger)

    def start_detection_cycle(self):
        self.recording = True
        self.lbl_result.configure(text="ANALYZING...", text_color="#e67e22")
        threading.Thread(target=process_pipeline, 
                         args=(self.model, self.hw, self.update_gui_result, self.update_plot)).start()
        self.after(6000, lambda: setattr(self, 'recording', False))

    def update_sensors(self):
        fill_a, fill_b = self.hw.get_bin_percentages()
        data = self.hw.get_latest()

        self.lbl_metal.configure(text="DETECTED" if data['metal'] else "SAFE", 
                                 text_color="#c0392b" if data['metal'] else "#27ae60")

        self.lbl_gas.configure(text="DANGER" if data['gas'] else "CLEAN", 
                               text_color="#c0392b" if data['gas'] else "#2980b9")

        self.lbl_bin_a.configure(text=f"{int(fill_a)}%")
        self.lbl_bin_b.configure(text=f"{int(fill_b)}%")

        self.after(500, self.update_sensors)
        
    def on_close(self):
        self.hw.cleanup()
        self.destroy()

if __name__ == "__main__":
    app = SmartWasteDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()