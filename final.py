#!/usr/bin/env python3
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from io import BytesIO
import requests  # Add this import
import json      # Add this import

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ================================
# CONFIGURATION
# ================================
MODEL_PATH = "best.pt"
VIDEO_FILE = "video.h264"
FRAME_DIR = "processed_frames"
PREVIEW_SIZE = (320, 180)  # Optimized for 800x480
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OVERLAY_FONT_SIZE = 30
PROCESS_EVERY_N_FRAMES = 3
RECORD_DURATION_MS = 5000

# API Configuration
API_BASE_URL = "https://smartbin.mgrfcompany.rw/insert_data.php"

# GPIO Pins
IR_OBSTACLE_PIN = 25
BUZZER_PIN = 16
LED_PIN = 18
GAS_SENSOR_PIN = 27
SERVO1_PIN = 12
SERVO2_PIN = 5
METAL_SENSOR_PIN = 17
BIN_TRIGa = 6
BIN_ECHOa = 13
PROXIMITY_TRIGb = 23
PROXIMITY_ECHOb = 24

# Bin Configuration
BIN_EMPTY_HEIGHT_CM = 58.98
BIN_FULL_HEIGHT_CM = 8.0
BIN_EMPTY_HEIGHT_CMb = 38.98
BIN_FULL_HEIGHT_CMb = 8.0

# Servo angles
CENTER_ANGLE = 90
SERVO1_MAX = 180
SERVO1_MIN = 0
SERVO2_CENTER = 123
SERVO2_MAX = 180
SERVO2_MIN = 0

# Categories
METAL_CATEGORIES = ["metal_can", "metal_bottle", "metal_container"]
NON_METAL_CATEGORIES = ["plastic", "paper", "glass"]
HAZARDOUS_CATEGORIES = ["battery", "chemical", "medical", "hazardous"]

os.makedirs(FRAME_DIR, exist_ok=True)

# RECORD COMMAND
RECORD_CMD = [
    "libcamera-vid",
    "-t", str(RECORD_DURATION_MS),
    "--nopreview",
    "-o", VIDEO_FILE
]

# Light white theme optimized for 800x480
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

# ================================
# Light White Color Palette for 800x480
# ================================
COLORS = {
    "primary": "#3B82F6",
    "primary_light": "#60A5FA",
    "secondary": "#EC4899",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "bg_light": "#FFFFFF",
    "bg_lighter": "#F8FAFC",
    "bg_card": "#F1F5F9",
    "text_primary": "#1E293B",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "border": "#E2E8F0"
}

# ================================
# GPIO Setup
# ================================
import RPi.GPIO as GPIO
GPIO.setmode(GPIO.BCM)

# Input pins - IR sensor detects when LOW
GPIO.setup(IR_OBSTACLE_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)  # Normally HIGH, goes LOW when object detected
GPIO.setup(METAL_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(GAS_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# Output pins
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.setup(LED_PIN, GPIO.OUT)

# Ultrasonic sensor pins
GPIO.setup(BIN_TRIGa, GPIO.OUT)
GPIO.setup(BIN_ECHOa, GPIO.IN)
GPIO.setup(PROXIMITY_TRIGb, GPIO.OUT)
GPIO.setup(PROXIMITY_ECHOb, GPIO.IN)

# Setup PWM for servos
GPIO.setup(SERVO1_PIN, GPIO.OUT)
GPIO.setup(SERVO2_PIN, GPIO.OUT)

servo1 = GPIO.PWM(SERVO1_PIN, 50)
servo2 = GPIO.PWM(SERVO2_PIN, 50)

# Start PWM
servo1.start(0)
servo2.start(0)

# Initialize outputs
GPIO.output(BUZZER_PIN, GPIO.LOW)
GPIO.output(LED_PIN, GPIO.LOW)
GPIO.output(BIN_TRIGa, GPIO.LOW)
GPIO.output(PROXIMITY_TRIGb, GPIO.LOW)

print("🤖 Smart Waste System Initialized")

# ================================
# Global State Variables
# ================================
processing_active = False
recording_active = False
current_record_process = None
waste_available_for_processing = False
hazardous_gas_detected = False

# ================================
# DATA REPORTING FUNCTION
# ================================
def report_all_data(waste_data=None):
    """
    Report all system data to the API endpoint
    """
    try:
        # Get current sensor readings
        waste_detected = check_ir_sensor()
        metal_detected = check_metal_sensor()
        gas_detected = check_gas_sensor()
        bin_a_capacity, bin_b_capacity = check_bin_levels()
        
        # Prepare the data payload
        data_payload = {
            "timestamp": datetime.now().isoformat(),
            "waste_detected": waste_detected,
            "metal_detected": metal_detected,
            "gas_detected": gas_detected,
            "bin_a_capacity": bin_a_capacity,
            "bin_b_capacity": bin_b_capacity,
            "system_status": "active",
            "hazardous_gas": hazardous_gas_detected
        }
        
        # Add waste classification data if available
        if waste_data:
            data_payload.update({
                "waste_category": waste_data.get("category", ""),
                "confidence": waste_data.get("confidence", 0),
                "is_metal": waste_data.get("is_metal", False),
                "is_hazardous": waste_data.get("is_hazardous", False),
                "processing_result": waste_data.get("result", "")
            })
        
        # Send data to API
        response = requests.post(
            API_BASE_URL,
            json=data_payload,
            timeout=10
        )
        
        # Log the result
        if response.status_code == 200:
            print(f"✅ Data reported successfully: {response.text}")
            return True
        else:
            print(f"❌ Failed to report data: HTTP {response.status_code}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Network error reporting data: {e}")
        return False
    except Exception as e:
        print(f"❌ Error reporting data: {e}")
        return False

def report_periodic_data():
    """
    Periodically report system status data (called every 30 seconds)
    """
    try:
        report_all_data()
    except Exception as e:
        print(f"❌ Periodic data report failed: {e}")
    
    # Schedule next periodic report (every 30 seconds)
    threading.Timer(30.0, report_periodic_data).start()

# ================================
# SENSOR FUNCTIONS
# ================================
def check_ir_sensor():
    try:
        # IR sensor detects object when LOW
        return GPIO.input(IR_OBSTACLE_PIN) == GPIO.HIGH
    except:
        return False

def check_metal_sensor():
    try:
        return GPIO.input(METAL_SENSOR_PIN) == GPIO.LOW
    except:
        return False

def check_gas_sensor():
    global hazardous_gas_detected
    try:
        gas_detected = GPIO.input(GAS_SENSOR_PIN) == GPIO.HIGH
        if gas_detected and not hazardous_gas_detected:
            activate_led(True)
        elif not gas_detected and hazardous_gas_detected:
            activate_led(False)
        hazardous_gas_detected = gas_detected
        return gas_detected
    except:
        return False

def measure_distance(trig_pin, echo_pin):
    try:
        GPIO.output(trig_pin, GPIO.HIGH)
        time.sleep(0.00001)
        GPIO.output(trig_pin, GPIO.LOW)
        pulse_start = time.time()
        timeout = pulse_start + 0.1
        while GPIO.input(echo_pin) == GPIO.LOW and time.time() < timeout:
            pulse_start = time.time()
        pulse_end = time.time()
        timeout = pulse_end + 0.1
        while GPIO.input(echo_pin) == GPIO.HIGH and time.time() < timeout:
            pulse_end = time.time()
        pulse_duration = pulse_end - pulse_start
        distance = (pulse_duration * 34300) / 2
        return max(0, distance)
    except Exception as e:
        return -1

def calculate_bin_capacity_a():
    distance = measure_distance(BIN_TRIGa, BIN_ECHOa)
    if distance < 0: return -1
    if distance >= BIN_EMPTY_HEIGHT_CM: return 0
    elif distance <= BIN_FULL_HEIGHT_CM: return 100
    else:
        fill_percentage = 100 * (1 - (distance - BIN_FULL_HEIGHT_CM) / (BIN_EMPTY_HEIGHT_CM - BIN_FULL_HEIGHT_CM))
        return max(0, min(100, fill_percentage))

def calculate_bin_capacity_b():
    distance = measure_distance(PROXIMITY_TRIGb, PROXIMITY_ECHOb)
    if distance < 0: return -1
    if distance >= BIN_EMPTY_HEIGHT_CMb: return 0
    elif distance <= BIN_FULL_HEIGHT_CMb: return 100
    else:
        fill_percentage = 100 * (1 - (distance - BIN_FULL_HEIGHT_CMb) / (BIN_EMPTY_HEIGHT_CMb - BIN_FULL_HEIGHT_CMb))
        return max(0, min(100, fill_percentage))

def check_bin_levels():
    return calculate_bin_capacity_a(), calculate_bin_capacity_b()

def activate_buzzer(duration=2):
    try:
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(duration)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
    except:
        pass

def activate_led(state):
    try:
        GPIO.output(LED_PIN, state)
    except:
        pass

def set_servo_angle(servo, angle):
    duty_cycle = 2 + (angle / 180) * 10
    servo.ChangeDutyCycle(duty_cycle)
    time.sleep(0.5)
    servo.ChangeDutyCycle(0)

def reset_servos():
    set_servo_angle(servo1, CENTER_ANGLE)
    set_servo_angle(servo2, SERVO2_CENTER)

def sort_waste(is_metal, dominant_category):
    try:          
        if dominant_category == "metal" and is_metal:
                set_servo_angle(servo1, SERVO1_MAX)
                time.sleep(4)
                set_servo_angle(servo1, CENTER_ANGLE)
                time.sleep(1)
                
        elif dominant_category == "plastics":
                set_servo_angle(servo1, SERVO1_MIN)
                time.sleep(4)
                set_servo_angle(servo1, CENTER_ANGLE)
                set_servo_angle(servo2, SERVO2_MAX)
        elif dominant_category == "imyanda":
                 set_servo_angle(servo1, SERVO1_MIN)
                 time.sleep(4)
                 set_servo_angle(servo1, CENTER_ANGLE)
                 time.sleep(1)
                 set_servo_angle(servo2, SERVO2_MIN)
        reset_servos()
        
    except Exception as e:
        reset_servos()

def check_bin_full():
    capacity_a, capacity_b = check_bin_levels()
    bin_a_full = capacity_a >= 95
    bin_b_full = capacity_b >= 95
    if bin_a_full or bin_b_full:
        activate_buzzer(3)
        return True
    return False

def stop_current_operations():
    global recording_active, processing_active, current_record_process, waste_available_for_processing
    was_processing = processing_active
    was_recording = recording_active
    processing_active = False
    recording_active = False
    waste_available_for_processing = False
    if current_record_process and current_record_process.poll() is None:
        current_record_process.terminate()
        try: 
            current_record_process.wait(timeout=2)
        except: 
            current_record_process.kill()
        current_record_process = None
    return was_processing or was_recording

# ================================
# Compact Card Widget for 800x480
# ================================
class CompactCard(ctk.CTkFrame):
    def __init__(self, master, title="", icon="", height=None, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"]
        )
        
        if height:
            self.configure(height=height)
        
        # Compact header
        if title or icon:
            self.header_frame = ctk.CTkFrame(self, fg_color="transparent", height=28)
            self.header_frame.pack(fill="x", padx=12, pady=(8, 4))
            self.header_frame.pack_propagate(False)
            
            if icon:
                self.icon_label = ctk.CTkLabel(self.header_frame, text=icon, 
                                             font=ctk.CTkFont(size=12),
                                             text_color=COLORS["primary"])
                self.icon_label.pack(side="left", padx=(0, 6))
            
            if title:
                self.title_label = ctk.CTkLabel(self.header_frame, text=title,
                                              font=ctk.CTkFont(size=11, weight="bold"),
                                              text_color=COLORS["text_primary"])
                self.title_label.pack(side="left")
        
        # Compact content area
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))

# ================================
# Compact Status Indicator
# ================================
class CompactStatus(ctk.CTkFrame):
    def __init__(self, master, title, initial_status="Idle", **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        
        self.status_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.status_frame.pack(fill="x")
        
        # Compact title
        self.title_label = ctk.CTkLabel(self.status_frame, text=title,
                                      font=ctk.CTkFont(size=10),
                                      text_color=COLORS["text_secondary"])
        self.title_label.pack(side="left", anchor="w")
        
        # Compact status indicator
        self.indicator_frame = ctk.CTkFrame(self.status_frame, fg_color="transparent")
        self.indicator_frame.pack(side="right", padx=(6, 0))
        
        self.dot = ctk.CTkLabel(self.indicator_frame, text="●", 
                              font=ctk.CTkFont(size=12),
                              text_color=COLORS["warning"])
        self.dot.pack(side="left", padx=(0, 4))
        
        self.status_label = ctk.CTkLabel(self.indicator_frame, text=initial_status,
                                       font=ctk.CTkFont(size=10, weight="bold"),
                                       text_color=COLORS["text_primary"])
        self.status_label.pack(side="left")
        
    def update_status(self, status, color=None):
        status_colors = {
            "Idle": COLORS["text_muted"],
            "Ready": COLORS["success"],
            "Recording": COLORS["danger"],
            "Processing": COLORS["warning"],
            "Sorting": COLORS["secondary"],
            "DETECTED": COLORS["danger"],
            "Safe": COLORS["success"],
            "HAZARDOUS": COLORS["danger"],
            "No Waste": COLORS["success"],
            "No Metal": COLORS["text_muted"],
            "METAL DETECTED": COLORS["warning"]
        }
        
        color = color or status_colors.get(status, COLORS["text_primary"])
        self.status_label.configure(text=status, text_color=color)
        self.dot.configure(text_color=color)

# ================================
# Compact Progress Bar
# ================================
class CompactProgressBar(ctk.CTkFrame):
    def __init__(self, master, title, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        
        # Compact header
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.pack(fill="x", pady=(0, 4))
        
        title_label = ctk.CTkLabel(header_frame, text=title,
                                 font=ctk.CTkFont(size=9, weight="bold"),
                                 text_color=COLORS["text_secondary"])
        title_label.pack(side="left")
        
        self.percentage_label = ctk.CTkLabel(header_frame, text="0%",
                                           font=ctk.CTkFont(size=9, weight="bold"),
                                           text_color=COLORS["text_primary"])
        self.percentage_label.pack(side="right")
        
        # Compact progress bar
        self.progress_container = ctk.CTkFrame(self, 
                                             fg_color=COLORS["bg_lighter"],
                                             corner_radius=8,
                                             height=14,
                                             border_width=1,
                                             border_color=COLORS["border"])
        self.progress_container.pack(fill="x", pady=1)
        self.progress_container.pack_propagate(False)
        
        self.progress_bar = ctk.CTkFrame(self.progress_container,
                                       fg_color=COLORS["primary"],
                                       corner_radius=6,
                                       height=10)
        self.progress_bar.place(relx=0, rely=0.5, relwidth=0, anchor="w", y=0)
    
    def update_progress(self, percentage):
        self.percentage_label.configure(text=f"{percentage:.0f}%")
        
        if percentage >= 95:
            color = COLORS["danger"]
        elif percentage >= 80:
            color = COLORS["warning"]
        else:
            color = COLORS["success"]
        
        self.progress_bar.configure(fg_color=color)
        self.progress_bar.place(relwidth=percentage/100)

# ================================
# Compact Sensor Grid
# ================================
class CompactSensorGrid(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        
        # Compact sensor status indicators
        self.ir_status = CompactStatus(self, "Waste Detection", "No Waste")
        self.ir_status.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=2)
        
        self.metal_status = CompactStatus(self, "Metal Sensor", "No Metal")
        self.metal_status.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=2)
        
        self.gas_status = CompactStatus(self, "Air Quality", "Safe")
        self.gas_status.grid(row=1, column=0, columnspan=2, sticky="ew", pady=2)
    
    def update_sensors(self, waste_detected, metal_detected, gas_detected):
        self.ir_status.update_status("WASTE DETECTED" if waste_detected else "No Waste")
        self.metal_status.update_status("METAL DETECTED" if metal_detected else "No Metal")
        self.gas_status.update_status("HAZARDOUS GAS" if gas_detected else "Safe")

# ================================
# Compact Live Preview
# ================================
class CompactLivePreview(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"]
        )
        
        # Compact header
        header_frame = ctk.CTkFrame(self, fg_color="transparent", height=24)
        header_frame.pack(fill="x", padx=12, pady=(6, 4))
        header_frame.pack_propagate(False)
        
        ctk.CTkLabel(header_frame, text="📸", 
                    font=ctk.CTkFont(size=11),
                    text_color=COLORS["primary"]).pack(side="left", padx=(0, 6))
        
        ctk.CTkLabel(header_frame, text="LIVE PREVIEW",
                    font=ctk.CTkFont(size=10, weight="bold"),
                    text_color=COLORS["text_primary"]).pack(side="left")
        
        # Compact preview container
        self.preview_container = ctk.CTkFrame(self,
                                            fg_color=COLORS["bg_lighter"],
                                            corner_radius=8,
                                            border_width=1,
                                            border_color=COLORS["border"])
        self.preview_container.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        
        # Compact preview label
        self.preview_label = ctk.CTkLabel(self.preview_container,
                                        text="🔄 AWAITING\nWASTE DETECTION",
                                        font=ctk.CTkFont(size=10),
                                        text_color=COLORS["text_secondary"],
                                        fg_color="transparent")
        self.preview_label.pack(expand=True, fill="both", padx=10, pady=10)
    
    def update_preview(self, ctk_image=None):
        if ctk_image:
            self.preview_label.configure(image=ctk_image, text="")
        else:
            self.preview_label.configure(image=None, 
                                       text="🔄 AWAITING\nWASTE DETECTION")

# ================================
# Compact Results Display
# ================================
class CompactResultsDisplay(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        
        self.configure(
            fg_color=COLORS["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=COLORS["border"]
        )
        
        # Compact header
        header_frame = ctk.CTkFrame(self, fg_color="transparent", height=24)
        header_frame.pack(fill="x", padx=12, pady=(6, 4))
        header_frame.pack_propagate(False)
        
        ctk.CTkLabel(header_frame, text="📋", 
                    font=ctk.CTkFont(size=11),
                    text_color=COLORS["primary"]).pack(side="left", padx=(0, 6))
        
        ctk.CTkLabel(header_frame, text="RESULTS",
                    font=ctk.CTkFont(size=10, weight="bold"),
                    text_color=COLORS["text_primary"]).pack(side="left")
        
        # Compact results content
        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        
        self.result_label = ctk.CTkLabel(self.content_frame,
                                       text="No waste\nprocessed yet",
                                       font=ctk.CTkFont(size=10, weight="bold"),
                                       text_color=COLORS["primary"],
                                       wraplength=250,
                                       justify="center")
        self.result_label.pack(expand=True, fill="both")
    
    def update_result(self, text, color=None):
        self.result_label.configure(text=text, text_color=color or COLORS["primary"])

# ================================
# Video Processor Function
# ================================
def process_video(model, log_func, status_func, preview_func, sort_callback):
    global processing_active, waste_available_for_processing
    
    processing_active = True
    video_path = Path(VIDEO_FILE)
    
    if not waste_available_for_processing:
        log_func("❌ Cancelled")
        status_func("Idle")
        processing_active = False
        return

    if not video_path.exists():
        log_func("❌ No video")
        status_func("Idle")
        processing_active = False
        return

    log_func("🔄 Processing...")
    status_func("Processing")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_dir = Path("temp_frames") / ts
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        if not waste_available_for_processing:
            log_func("❌ Cancelled")
            status_func("Idle")
            processing_active = False
            return

        subprocess.run([
            "ffmpeg", "-i", VIDEO_FILE,
            "-vf", f"fps=1/{PROCESS_EVERY_N_FRAMES}",
            str(temp_dir / "frame_%04d.jpg")
        ], check=True, capture_output=True)

        frames = sorted(temp_dir.glob("frame_*.jpg"))
        total = len(frames)
        if total == 0:
            log_func("❌ No frames")
            status_func("Idle")
            processing_active = False
            return

        log_func(f"🔍 Analyzing {total} frames...")
        results = {}
        category_confidences = {}
        hazardous_waste_detected = False

        for i, fp in enumerate(frames):
            if not waste_available_for_processing:
                log_func("❌ Cancelled")
                status_func("Idle")
                processing_active = False
                break
                
            img = Image.open(fp).convert("RGB")
            res = model.predict(img, conf=0.5, verbose=False)[0]
            probs = res.probs
            class_id = probs.top1
            conf = probs.top1conf.item()
            class_name = res.names[class_id]
            
            if class_name in HAZARDOUS_CATEGORIES:
                hazardous_waste_detected = True
                log_func(f"⚠️ Hazardous: {class_name}")

            proc_img = add_overlay(img.copy(), class_name, conf)
            proc_path = Path(FRAME_DIR) / f"{ts}_frame_{i+1:03d}_proc.jpg"
            proc_img.save(proc_path)

            results[class_name] = results.get(class_name, 0) + 1
            if class_name not in category_confidences:
                category_confidences[class_name] = []
            category_confidences[class_name].append(conf)

            if i == total - 1:
                ctk_img = ctk.CTkImage(light_image=proc_img, dark_image=proc_img, size=PREVIEW_SIZE)
                preview_func(ctk_img)

        if waste_available_for_processing and results:
            dominant_category = max(results.items(), key=lambda x: x[1])[0]
            avg_confidence = sum(category_confidences[dominant_category]) / len(category_confidences[dominant_category])
            is_metal = check_metal_sensor()
            
            log_func(f"✅ {dominant_category} ({avg_confidence:.1%})")
            status_func("Complete")
            
            # Report waste processing data
            waste_data = {
                "category": dominant_category,
                "confidence": avg_confidence,
                "is_metal": is_metal,
                "is_hazardous": hazardous_waste_detected,
                "result": "sorted"
            }
            threading.Thread(target=report_all_data, args=(waste_data,), daemon=True).start()
            
            if waste_available_for_processing:
                log_func("🎯 Sorting...")
                sort_callback(is_metal, dominant_category, avg_confidence, hazardous_waste_detected)
            else:
                log_func("❌ Cancelled")
                status_func("Idle")
                
        elif not waste_available_for_processing:
            log_func("❌ Cancelled")
            status_func("Idle")
        else:
            log_func("❌ No objects")
            status_func("Idle")

    except Exception as e:
        log_func(f"❌ Error: {e}")
        status_func("Idle")
    finally:
        processing_active = False
        import shutil
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

def add_overlay(img: Image.Image, label: str, conf: float) -> Image.Image:
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT_PATH, OVERLAY_FONT_SIZE)
    except:
        font = ImageFont.load_default()
    text = f"{label} {conf:.1%}"
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = img.width - w - 10, 10
    draw.rectangle([x-5, y-5, x+w+5, y+h+5], fill=(255,255,255,180))
    draw.text((x, y), text, font=font, fill=(0,100,0))
    return img

# ================================
# MAIN APP - Light White Theme
# ================================
class OptimizedWasteSortingApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("🤖 AI Waste Sorting")
        self.geometry("800x480")
        self.resizable(False, False)
        self.configure(fg_color=COLORS["bg_light"])

        self.model = None
        self.record_proc = None
        self.ctk_frame = None
        self.process_thread = None
        self.last_waste_state = False

        self.load_model()
        self.build_gui()
        self.initialize_servos()
        
        # Start periodic data reporting
        threading.Timer(10.0, report_periodic_data).start()
        
        self.after(1000, self.monitor_sensors)

    def build_gui(self):
        # Main container with optimized padding
        main_container = ctk.CTkFrame(self, fg_color=COLORS["bg_light"])
        main_container.pack(fill="both", expand=True, padx=8, pady=8)
        
        # Header card - compact
        header_card = CompactCard(main_container, title="AI WASTE SORTING SYSTEM", icon="🤖", height=45)
        header_card.pack(fill="x", pady=(0, 8))
        
        # Header content
        header_content = ctk.CTkFrame(header_card.content_frame, fg_color="transparent")
        header_content.pack(fill="x")
        
        # Compact title and subtitle
        title_frame = ctk.CTkFrame(header_content, fg_color="transparent")
        title_frame.pack(side="left", fill="y")
        
        ctk.CTkLabel(title_frame, text="Autonomous Recycling", 
                    font=ctk.CTkFont(size=9),
                    text_color=COLORS["text_secondary"]).pack(anchor="w")
        
        # Compact system status
        self.system_status = CompactStatus(header_content, "Status:", "Ready")
        self.system_status.pack(side="right")
        
        # Main content area - optimized grid
        content_frame = ctk.CTkFrame(main_container, fg_color="transparent")
        content_frame.pack(fill="both", expand=True)
        content_frame.grid_columnconfigure(0, weight=1)
        content_frame.grid_columnconfigure(1, weight=1)
        content_frame.grid_rowconfigure(0, weight=1)

        # Left column - compact
        left_column = ctk.CTkFrame(content_frame, fg_color="transparent")
        left_column.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        
        # Sensor Status Card - compact
        sensor_card = CompactCard(left_column, title="SENSORS", icon="🔍", height=95)
        sensor_card.pack(fill="x", pady=(0, 6))
        
        self.sensor_grid = CompactSensorGrid(sensor_card.content_frame)
        self.sensor_grid.pack(fill="both", expand=True, padx=6, pady=4)
        
        # Bin Capacity Card - compact
        bin_card = CompactCard(left_column, title="BIN CAPACITY", icon="📊", height=85)
        bin_card.pack(fill="x", pady=(0, 6))
        
        self.bin_a_progress = CompactProgressBar(bin_card.content_frame, "Bin A")
        self.bin_a_progress.pack(fill="x", pady=4, padx=6)
        
        self.bin_b_progress = CompactProgressBar(bin_card.content_frame, "Bin B")
        self.bin_b_progress.pack(fill="x", pady=4, padx=6)
        
        # System Info Card - compact
        info_card = CompactCard(left_column, title="SYSTEM INFO", icon="ℹ️", height=120)
        info_card.pack(fill="x")
        
        info_text = """• Autonomous Operation
• AI Classification  
• Real-time Monitoring
• Automatic Sorting
• Capacity Management
• Safety Compliance
• Data Reporting"""
        
        info_label = ctk.CTkLabel(info_card.content_frame, text=info_text,
                                font=ctk.CTkFont(size=9),
                                text_color=COLORS["text_secondary"],
                                justify="left")
        info_label.pack(anchor="w", padx=6, pady=6)

        # Right column - compact
        right_column = ctk.CTkFrame(content_frame, fg_color="transparent")
        right_column.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right_column.grid_rowconfigure(0, weight=2)
        right_column.grid_rowconfigure(1, weight=1)

        # Live Preview - compact
        self.live_preview = CompactLivePreview(right_column)
        self.live_preview.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        
        # Results Display - compact
        self.results_display = CompactResultsDisplay(right_column)
        self.results_display.grid(row=1, column=0, sticky="nsew")
        
        # Footer with system log - compact
        footer_card = CompactCard(main_container, title="SYSTEM LOG", icon="📝", height=90)
        footer_card.pack(fill="x", pady=(6, 0))
        
        self.txt_log = ctk.CTkTextbox(footer_card.content_frame,
                                    font=ctk.CTkFont(size=8, family="Monospace"),
                                    fg_color=COLORS["bg_lighter"],
                                    text_color=COLORS["text_primary"],
                                    border_width=1,
                                    border_color=COLORS["border"],
                                    corner_radius=6,
                                    height=50)
        self.txt_log.pack(fill="both", expand=True, padx=6, pady=4)
        
        # Initial log message
        self.txt_log.insert("1.0", "🚀 System initialized\n")
        self.txt_log.insert("end", "🔍 Monitoring sensors...\n")
        self.txt_log.insert("end", "📡 Data reporting enabled\n")
        self.txt_log.configure(state="disabled")

    def initialize_servos(self):
        reset_servos()
        self.log("🔧 Servos initialized")

    def load_model(self):
        try:
            self.model = YOLO(MODEL_PATH)
            self.log("🧠 AI model loaded")
        except Exception as e:
            self.log(f"❌ Model load failed: {e}")

    def log(self, txt):
        def _():
            self.txt_log.configure(state="normal")
            ts = datetime.now().strftime("%H:%M:%S")
            self.txt_log.insert("end", f"[{ts}] {txt}\n")
            lines = self.txt_log.get("1.0", "end").split('\n')
            if len(lines) > 8:
                self.txt_log.delete("1.0", f"{len(lines)-8}.0")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        self.after(0, _)

    def update_operation_status(self, status):
        self.system_status.update_status(status)

    def show_preview(self, ctk_img):
        self.live_preview.update_preview(ctk_img)

    def update_sensor_status(self):
        waste_detected = check_ir_sensor()
        metal_detected = check_metal_sensor()
        gas_detected = check_gas_sensor()
        
        self.sensor_grid.update_sensors(waste_detected, metal_detected, gas_detected)

    def update_bin_status(self, capacity_a, capacity_b):
        self.bin_a_progress.update_progress(capacity_a)
        self.bin_b_progress.update_progress(capacity_b)

    def monitor_sensors(self):
        # Update sensor status
        self.update_sensor_status()

        # Update bin levels every 5 seconds
        if int(time.time()) % 5 == 0:
            capacity_a, capacity_b = check_bin_levels()
            if capacity_a >= 0 and capacity_b >= 0:
                self.update_bin_status(capacity_a, capacity_b)
                if capacity_a >= 95 or capacity_b >= 95:
                    check_bin_full()
                    self.log("🚨 Bin full alert")

        # Waste detection logic - IR sensor detects when LOW
        try:
            current_waste_detected = check_ir_sensor()  # Returns True when IR is LOW
            global waste_available_for_processing
            waste_available_for_processing = current_waste_detected
            
            if current_waste_detected != self.last_waste_state:
                if current_waste_detected:
                    self.log("🎯 Waste detected")  # This happens when IR goes LOW
                else:
                    self.log("✅ Waste cleared")   # This happens when IR goes HIGH
                self.last_waste_state = current_waste_detected
            
            if current_waste_detected:
                if not recording_active and not processing_active and waste_available_for_processing:
                    self.log("📹 Recording...")
                    self.start_record()
                elif recording_active or processing_active:
                    self.log("⏳ Processing...")
            else:
                if not recording_active and not processing_active:
                    self.update_operation_status("Ready")

        except Exception as e:
            self.log(f"❌ Sensor error: {e}")

        self.after(200, self.monitor_sensors)

    def start_record(self):
        global recording_active, current_record_process, waste_available_for_processing
        
        if recording_active or not waste_available_for_processing:
            return

        recording_active = True
        self.update_operation_status("Recording")
        
        self.log("🎥 Recording video...")
        current_record_process = subprocess.Popen(RECORD_CMD)
        self.after(RECORD_DURATION_MS + 1000, self.finish_record)

    def finish_record(self):
        global recording_active, processing_active, current_record_process, waste_available_for_processing
        
        if not recording_active:
            return

        if current_record_process and current_record_process.poll() is None:
            current_record_process.terminate()
            try: 
                current_record_process.wait(timeout=2)
            except: 
                current_record_process.kill()
            current_record_process = None

        recording_active = False
        
        if waste_available_for_processing:
            self.update_operation_status("Processing")
            self.log("🤖 AI analyzing...")

            self.process_thread = threading.Thread(
                target=self.process_video_wrapper,
                daemon=True
            )
            self.process_thread.start()
        else:
            self.log("❌ Cancelled")
            self.update_operation_status("Idle")

    def process_video_wrapper(self):
        process_video(self.model, self.log, self.update_operation_status, self.show_preview, self.handle_sorting)

    def handle_sorting(self, is_metal, dominant_category, confidence, is_hazardous=False):
        global waste_available_for_processing
        
        if waste_available_for_processing:
            hazard_icon = " ⚠️" if is_hazardous else ""
            result_text = f"{dominant_category}{hazard_icon}\n{'METAL' if is_metal else 'NON-METAL'}\n{confidence:.1%}"
            
            self.log(f"🎯 {dominant_category}")
            
            result_color = COLORS["danger"] if is_hazardous else COLORS["success"]
            self.results_display.update_result(result_text, result_color)
            
            self.update_operation_status("Sorting")
            sort_waste(is_metal, dominant_category)
            
            capacity_a, capacity_b = check_bin_levels()
            self.update_bin_status(capacity_a, capacity_b)
            
            if check_bin_full():
                self.log("🚨 Bin full")
            
            self.update_operation_status("Ready")
            self.log("✅ Complete")
        else:
            self.log("❌ Cancelled")
            self.update_operation_status("Idle")

# ================================
# RUN
# ================================
if __name__ == "__main__":
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except:
        print("Installing ffmpeg...")
        os.system("sudo apt update && sudo apt install ffmpeg -y")

    try:
        # Install requests if not available
        try:
            import requests
        except ImportError:
            print("Installing requests library...")
            os.system("pip3 install requests")
            import requests
            
        app = OptimizedWasteSortingApp()
        app.mainloop()
    finally:
        # Cleanup
        set_servo_angle(servo1, CENTER_ANGLE)
        stop_current_operations()
        servo1.stop()
        servo2.stop()
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        GPIO.output(LED_PIN, GPIO.LOW)
        GPIO.output(BIN_TRIGa, GPIO.LOW)
        GPIO.output(PROXIMITY_TRIGb, GPIO.LOW)
        GPIO.cleanup()