#!/usr/bin/env python3
"""
Smart Waste Management System – Production Ready
- Gray‑world color correction (fixes camera color casts)
- IR sensor configurable (active high/low)
- Metal sensor is the ONLY decider for METAL
- Plastic confidence <68% → IMYANDA
- OpenCV bounding boxes
- picamera2 (RPi) / OpenCV (USB) auto‑detection
"""

import sys
import threading
import time
import json
import requests
import logging
from collections import deque
from datetime import datetime

import cv2
import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image
import numpy as np
from ultralytics import YOLO

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# GPIO fallback
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    logger.warning("RPi.GPIO not found – simulation mode (motors/sensors disabled)")

# ========== CAMERA SELECTION ==========
USE_PICAMERA2 = False
try:
    from picamera2 import Picamera2
    import libcamera
    USE_PICAMERA2 = True
    logger.info("picamera2 available – will use Raspberry Pi camera")
except ImportError:
    logger.info("picamera2 not found – falling back to OpenCV (USB/webcam)")

# ========== COLOR CHANNEL FIX ==========
PICAMERA2_IS_RGB = True   # Set False if colors swapped

# ========== COLOR CORRECTION (ALWAYS ON) ==========
ENABLE_COLOR_CORRECTION = True
WHITE_BALANCE_STRENGTH = 1.0   # full correction
ENABLE_HISTOGRAM_STRETCH = False  # optional, usually not needed

# ========== CONFIGURATION ==========
API_BASE_URL = "https://smartbin.mgrfcompany.rw/insert_data.php"

# Motor pins
IN1, IN2, IN3, IN4 = 17, 18, 27, 22
STEPPER2_IN1, STEPPER2_IN2, STEPPER2_IN3, STEPPER2_IN4 = 5, 6, 13, 19

# Ultrasonic sensors
BIN_TRIGa, BIN_ECHOa = 20, 21
PROXIMITY_TRIGb, PROXIMITY_ECHOb = 23, 24

# Other sensors
IR_OBSTACLE_PIN = 25
IR_ACTIVE_HIGH = False        # Set to True if sensor outputs HIGH on detection, else False
BUZZER_PIN, LED_PIN = 10, 16
GAS_SENSOR_PIN, METAL_SENSOR_PIN = 26, 4

# Bin dimensions
BIN_EMPTY_HEIGHT_CM = 58.98
BIN_FULL_HEIGHT_CM = 8.0
BIN_EMPTY_HEIGHT_CMb = 38.98
BIN_FULL_HEIGHT_CMb = 8.0

MODEL_PATH = "best.pt"
NUM_CAPTURE_FRAMES = 3
CAPTURE_INTERVAL_S = 0.05

CAMERA_RESOLUTION = (640, 640)
CAMERA_FPS = 30
AUTO_WHITE_BALANCE = True   # for picamera2 / OpenCV
AUTO_EXPOSURE = True

CLASS_MAPPING = {
    "metal": "METAL", "can": "METAL", "iron": "METAL",
    "plastic": "PLASTICS", "bottle": "PLASTICS",
    "imyanda": "IMYANDA", "waste": "IMYANDA"
}
MIN_CONFIDENCE = 0.3
PLASTIC_CONFIDENCE_THRESHOLD = 0.68   # 68%

# ========== CLOUD UPLOAD ==========
def upload_data_to_cloud(payload):
    def _send():
        for attempt in range(3):
            try:
                r = requests.post(API_BASE_URL, json=payload,
                                  headers={"Content-Type": "application/json"},
                                  timeout=10)
                if r.status_code == 200:
                    logger.info("Cloud upload successful")
                    return
                else:
                    logger.warning(f"Cloud attempt {attempt+1} failed: {r.status_code}")
            except Exception as e:
                logger.error(f"Cloud error: {e}")
            time.sleep(2 ** attempt)
    threading.Thread(target=_send, daemon=True).start()

# ========== HARDWARE MANAGER ==========
class HardwareManager:
    def __init__(self):
        self.gpio_available = GPIO_AVAILABLE
        self.running = True
        self.data = {"metal": False, "gas": False, "ir": False,
                     "dist_a": 0.0, "dist_b": 0.0}

        if not self.gpio_available:
            logger.warning("Running without GPIO")
            return

        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        self.pins1 = [IN1, IN2, IN3, IN4]
        for pin in self.pins1:
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, 0)

        self.pins2 = [STEPPER2_IN1, STEPPER2_IN2, STEPPER2_IN3, STEPPER2_IN4]
        for pin in self.pins2:
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, 0)

        self.sequence = [
            [1,0,0,0], [1,1,0,0], [0,1,0,0], [0,1,1,0],
            [0,0,1,0], [0,0,1,1], [0,0,0,1], [1,0,0,1]
        ]

        self.POSITIONS1 = {"METAL_WASTE": -812, "PLASTIC": 812}
        self.POSITIONS2 = {"IMYANDA": -812, "PLASTIC": 812}

        self.current_pos1 = 0
        self.current_pos2 = 0
        self.current_step_index1 = 0
        self.current_step_index2 = 0

        GPIO.setup(IR_OBSTACLE_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        GPIO.setup(METAL_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        GPIO.setup(GAS_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        GPIO.setup(BIN_ECHOa, GPIO.IN)
        GPIO.setup(PROXIMITY_ECHOb, GPIO.IN)
        GPIO.setup(BIN_TRIGa, GPIO.OUT)
        GPIO.setup(PROXIMITY_TRIGb, GPIO.OUT)
        GPIO.setup(BUZZER_PIN, GPIO.OUT)
        GPIO.setup(LED_PIN, GPIO.OUT)

        self.sensor_thread = threading.Thread(target=self._sensor_loop, daemon=True)
        self.sensor_thread.start()
        logger.info("Hardware initialized")

    def release_motor(self, pins):
        for pin in pins:
            GPIO.output(pin, 0)

    def set_step(self, pins, step_index):
        step = self.sequence[step_index % len(self.sequence)]
        for i in range(4):
            GPIO.output(pins[i], step[i])

    def move_steps(self, pins, steps, delay=0.002):
        if pins == self.pins1:
            step_idx = self.current_step_index1
        else:
            step_idx = self.current_step_index2

        if steps == 0:
            return

        direction = 1 if steps > 0 else -1
        for _ in range(abs(steps)):
            step_idx = (step_idx + direction) % len(self.sequence)
            self.set_step(pins, step_idx)
            time.sleep(delay)

        if pins == self.pins1:
            self.current_step_index1 = step_idx
            self.current_pos1 += steps
        else:
            self.current_step_index2 = step_idx
            self.current_pos2 += steps

        self.release_motor(pins)

    def move_to(self, pins, positions_dict, target, current_pos_var):
        if target not in positions_dict:
            logger.error(f"Invalid position: {target}")
            return current_pos_var
        target_steps = positions_dict[target]
        steps_needed = target_steps - current_pos_var
        self.move_steps(pins, steps_needed)
        return target_steps

    def move_first_motor_and_return(self, target):
        new_pos = self.move_to(self.pins1, self.POSITIONS1, target, self.current_pos1)
        if new_pos is not None:
            self.current_pos1 = new_pos
            if self.current_pos1 != 0:
                self.move_steps(self.pins1, -self.current_pos1)
                self.current_pos1 = 0

    def move_second_motor_and_return(self, target):
        new_pos = self.move_to(self.pins2, self.POSITIONS2, target, self.current_pos2)
        if new_pos is not None:
            self.current_pos2 = new_pos
            if self.current_pos2 != 0:
                self.move_steps(self.pins2, -self.current_pos2)
                self.current_pos2 = 0

    def combined_sequence(self, trigger):
        self.move_first_motor_and_return("PLASTIC")
        time.sleep(1.5)
        if trigger == "PLASTIC":
            self.move_second_motor_and_return("PLASTIC")
        elif trigger == "IMYANDA":
            self.move_second_motor_and_return("IMYANDA")

    def sort_waste(self, category):
        if not self.gpio_available:
            return
        logger.info(f"SORTING: {category}")
        if category == "METAL":
            self.move_first_motor_and_return("METAL_WASTE")
        elif category == "PLASTICS":
            self.combined_sequence("PLASTIC")
        elif category == "IMYANDA":
            self.combined_sequence("IMYANDA")
        else:
            logger.error(f"Unknown category {category}")
            return
        GPIO.output(BUZZER_PIN, True)
        time.sleep(0.1)
        GPIO.output(BUZZER_PIN, False)

    def test_second_motor_directions(self):
        logger.info("TEST: +200 steps")
        self.move_steps(self.pins2, 200)
        time.sleep(1)
        logger.info("TEST: -200 steps")
        self.move_steps(self.pins2, -200)

    def _measure_distance(self, trig, echo):
        if not self.gpio_available:
            return 0.0
        GPIO.output(trig, True)
        time.sleep(0.00001)
        GPIO.output(trig, False)
        start = time.time()
        stop = start
        timeout = start + 0.05
        while GPIO.input(echo) == 0:
            start = time.time()
            if start > timeout:
                return 0.0
        while GPIO.input(echo) == 1:
            stop = time.time()
            if stop > timeout:
                return 0.0
        elapsed = stop - start
        return (elapsed * 34300) / 2

    def _sensor_loop(self):
        while self.running and self.gpio_available:
            try:
                self.data["metal"] = (GPIO.input(METAL_SENSOR_PIN) == 1)
                ir_raw = GPIO.input(IR_OBSTACLE_PIN)
                # IR active logic configurable
                self.data["ir"] = (ir_raw == 1) if IR_ACTIVE_HIGH else (ir_raw == 0)
                self.data["gas"] = (GPIO.input(GAS_SENSOR_PIN) == 0)
                self.data["dist_a"] = self._measure_distance(BIN_TRIGa, BIN_ECHOa)
                time.sleep(0.05)
                self.data["dist_b"] = self._measure_distance(PROXIMITY_TRIGb, PROXIMITY_ECHOb)
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Sensor error: {e}")

    def get_latest(self):
        return self.data

    def get_bin_percentages(self):
        d = self.data
        fill_a = 0.0
        if d['dist_a'] > 0:
            fill_a = (BIN_EMPTY_HEIGHT_CM - d['dist_a']) / (BIN_EMPTY_HEIGHT_CM - BIN_FULL_HEIGHT_CM) * 100
            fill_a = max(0.0, min(100.0, fill_a))
        fill_b = 0.0
        if d['dist_b'] > 0:
            fill_b = (BIN_EMPTY_HEIGHT_CMb - d['dist_b']) / (BIN_EMPTY_HEIGHT_CMb - BIN_FULL_HEIGHT_CMb) * 100
            fill_b = max(0.0, min(100.0, fill_b))
        return round(fill_a, 2), round(fill_b, 2)

    def cleanup(self):
        self.running = False
        if self.gpio_available:
            self.release_motor(self.pins1)
            self.release_motor(self.pins2)
            GPIO.cleanup()
            logger.info("GPIO cleaned up")

# ========== COLOR CORRECTION (GRAY WORLD) ==========
def gray_world_white_balance(img, strength=1.0):
    if strength <= 0:
        return img
    avg_b = np.mean(img[:,:,0])
    avg_g = np.mean(img[:,:,1])
    avg_r = np.mean(img[:,:,2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    if avg_b == 0: avg_b = 1
    if avg_g == 0: avg_g = 1
    if avg_r == 0: avg_r = 1
    scale_b = avg_gray / avg_b
    scale_g = avg_gray / avg_g
    scale_r = avg_gray / avg_r
    scale_b = 1.0 + (scale_b - 1.0) * strength
    scale_g = 1.0 + (scale_g - 1.0) * strength
    scale_r = 1.0 + (scale_r - 1.0) * strength
    corrected = img.astype(np.float32)
    corrected[:,:,0] = np.clip(corrected[:,:,0] * scale_b, 0, 255)
    corrected[:,:,1] = np.clip(corrected[:,:,1] * scale_g, 0, 255)
    corrected[:,:,2] = np.clip(corrected[:,:,2] * scale_r, 0, 255)
    return corrected.astype(np.uint8)

def histogram_stretch(img):
    out = np.zeros_like(img, dtype=np.uint8)
    for c in range(3):
        min_val = np.percentile(img[:,:,c], 1)
        max_val = np.percentile(img[:,:,c], 99)
        if max_val > min_val:
            out[:,:,c] = np.clip((img[:,:,c] - min_val) * 255.0 / (max_val - min_val), 0, 255).astype(np.uint8)
        else:
            out[:,:,c] = img[:,:,c]
    return out

def correct_frame_colors(frame):
    if not ENABLE_COLOR_CORRECTION:
        return frame
    frame = gray_world_white_balance(frame, WHITE_BALANCE_STRENGTH)
    if ENABLE_HISTOGRAM_STRETCH:
        frame = histogram_stretch(frame)
    return frame

# ========== CAMERA WRAPPER ==========
class RawCamera:
    def __init__(self):
        self.camera = None
        self.use_picamera2 = USE_PICAMERA2 and GPIO_AVAILABLE
        self.resolution = CAMERA_RESOLUTION
        if not self.init_camera():
            logger.error("No working camera found. Exiting.")
            sys.exit(1)

    def init_camera(self):
        if self.use_picamera2:
            try:
                self.camera = Picamera2()
                config = self.camera.create_video_configuration(
                    main={"size": self.resolution, "format": "RGB888"},
                    controls={
                        "FrameRate": CAMERA_FPS,
                        "AwbEnable": AUTO_WHITE_BALANCE,
                        "AeEnable": AUTO_EXPOSURE,
                    }
                )
                self.camera.configure(config)
                self.camera.start()
                time.sleep(2)
                logger.info(f"picamera2 started at {self.resolution}")
                return True
            except Exception as e:
                logger.error(f"picamera2 init failed: {e}")
                self.use_picamera2 = False

        logger.info("Trying OpenCV (USB/webcam)")
        try:
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                raise RuntimeError("Cannot open camera")
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            if AUTO_EXPOSURE:
                self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            if AUTO_WHITE_BALANCE:
                self.camera.set(cv2.CAP_PROP_AUTO_WB, 1)
            ret, test_frame = self.camera.read()
            if not ret or test_frame is None:
                raise RuntimeError("Camera not returning frames")
            logger.info("OpenCV camera ready")
            return True
        except Exception as e:
            logger.error(f"OpenCV camera failed: {e}")
            return False

    def read(self):
        if self.camera is None:
            return False, None
        if self.use_picamera2:
            frame = self.camera.capture_array()
            if frame is None:
                return False, None
            if PICAMERA2_IS_RGB:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            return True, frame
        else:
            ret, frame = self.camera.read()
            if not ret:
                return False, None
            return True, frame

    def release(self):
        if self.camera:
            if self.use_picamera2:
                self.camera.stop()
            else:
                self.camera.release()
            logger.info("Camera released")

# ========== DRAW BOUNDING BOXES (OPENCV) ==========
def draw_boxes_opencv(frame, boxes, class_names, confidences, final_class):
    img = frame.copy()
    for i, box in enumerate(boxes):
        if box is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        label = f"{class_names[i]} {confidences[i]:.1%}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    # Final classification at top-left
    cv2.putText(img, f"CLASS: {final_class}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return img

# ========== DETECTION PIPELINE ==========
def process_pipeline(model, camera, hw, app, update_gui_cb, update_plot_cb, done_cb=None):
    try:
        frames_rgb = []   # for YOLO (RGB)
        frames_bgr = []   # for drawing (BGR)
        for _ in range(NUM_CAPTURE_FRAMES):
            ret, frame = camera.read()
            if not ret:
                logger.warning("Failed to capture frame")
                if frames_bgr:
                    frame = frames_bgr[-1].copy()
                else:
                    logger.error("No frames captured")
                    if done_cb: app.after(0, done_cb)
                    return
            # Apply color correction
            frame = correct_frame_colors(frame)
            frames_bgr.append(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames_rgb.append(Image.fromarray(frame_rgb))
            time.sleep(CAPTURE_INTERVAL_S)
    except Exception as e:
        logger.error(f"Capture error: {e}")
        if done_cb: app.after(0, done_cb)
        return

    if not frames_rgb:
        if done_cb: app.after(0, done_cb)
        return

    best_conf, best_class, best_box = 0.0, "Unknown", None
    all_boxes, all_classes, all_confs = [], [], []

    all_results = model.predict(frames_rgb, conf=0.5, verbose=False, imgsz=640)

    for i, res in enumerate(all_results):
        c_name, c_conf, box = None, 0.0, None
        if hasattr(res, 'probs') and res.probs:
            c_name = res.names[res.probs.top1]
            c_conf = res.probs.top1conf.item()
        elif len(res.boxes) > 0:
            c_name = res.names[int(res.boxes.cls[0])]
            c_conf = res.boxes.conf[0].item()
            box = res.boxes.xyxy[0].cpu().numpy().tolist()
        if c_name and c_conf > best_conf:
            best_conf, best_class, best_box = c_conf, c_name, box
        if c_name and c_conf > 0.5:
            all_boxes.append(box)
            all_classes.append(c_name)
            all_confs.append(c_conf)

    # Use last BGR frame for drawing
    display_frame = frames_bgr[-1].copy()

    # Map YOLO class to internal category
    final_cmd = CLASS_MAPPING.get(best_class.lower(), "IMYANDA")
    display_class = final_cmd

    # Plastic confidence rule
    if final_cmd == "PLASTICS" and best_conf < PLASTIC_CONFIDENCE_THRESHOLD:
        logger.info(f"Plastic confidence {best_conf:.2%} < threshold, reclassifying to IMYANDA")
        final_cmd = "IMYANDA"
        display_class = "IMYANDA"

    # Metal sensor authority (overrides everything)
    sensor_data = hw.get_latest()
    metal_sensor = sensor_data["metal"]
    if metal_sensor:
        final_cmd = "METAL"
        display_class = "METAL"
        best_conf = 1.0
    else:
        if final_cmd == "METAL":
            final_cmd = "IMYANDA"
            display_class = "IMYANDA"
            logger.info("Metal sensor not triggered – ignoring YOLO metal detection")

    # Draw bounding boxes
    if all_boxes:
        display_frame = draw_boxes_opencv(display_frame, all_boxes, all_classes, all_confs, display_class)
    else:
        cv2.putText(display_frame, f"CLASS: {display_class}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    best_img_labeled = Image.fromarray(display_frame_rgb)

    if best_conf >= MIN_CONFIDENCE or metal_sensor:
        hw.sort_waste(final_cmd)
    else:
        logger.info(f"Detection skipped – low confidence ({best_conf:.2f})")

    app.after(0, lambda: update_gui_cb(display_class, best_conf, best_img_labeled))
    app.after(0, lambda: update_plot_cb(best_conf, display_class))

    bin_a, bin_b = hw.get_bin_percentages()
    upload_data_to_cloud({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "waste_category": final_cmd,
        "confidence": best_conf,
        "is_metal": metal_sensor,
        "is_hazardous": sensor_data["gas"],
        "bin_a_capacity": bin_a,
        "bin_b_capacity": bin_b,
        "original_classification": best_class
    })
    if done_cb: app.after(0, done_cb)

# ========== GUI DASHBOARD ==========
class SmartWasteDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Smart Waste – Color Corrected + Bounding Boxes")
        self.geometry("1400x850")
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.hw = HardwareManager()
        self.model = YOLO(MODEL_PATH)
        self.recording = False
        self.camera = RawCamera()

        self.plot_x = deque(maxlen=20)
        self.plot_y = deque(maxlen=20)
        self.plot_counter = 0
        self.last_ir = False

        self._setup_ui()
        self.update_sensors()
        self.after(100, self.check_ir)

    def _setup_ui(self):
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="#1a73e8", height=80)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="🔄 Smart Waste – Color Corrected + Bounding Boxes",
                     font=("Helvetica",24,"bold"), text_color="white").pack(anchor="w", padx=30, pady=15)

        main = ctk.CTkFrame(self, fg_color="#f0f2f5")
        main.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=12, pady=12)
        main.grid_columnconfigure(0, weight=2)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(main, fg_color="white", corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0,12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(left, text="📹 Live Feed (with bounding boxes)", font=("Helvetica",14,"bold"),
                     text_color="#1a73e8").grid(row=0, column=0, sticky="w", padx=20, pady=(15,10))
        self.lbl_camera = ctk.CTkLabel(left, text="Starting camera...", width=600, height=340,
                                       fg_color="#e8ecf0", corner_radius=8)
        self.lbl_camera.grid(row=1, column=0, sticky="nsew", padx=15, pady=(0,15))
        self.lbl_result = ctk.CTkLabel(left, text="Last Detection: None",
                                       font=("Helvetica",16,"bold"), text_color="#27ae60")
        self.lbl_result.grid(row=2, column=0, sticky="ew", padx=15, pady=(0,15))

        right = ctk.CTkFrame(main, fg_color="white", corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        ctk.CTkLabel(right, text="📊 Confidence Trend", font=("Helvetica",14,"bold"),
                     text_color="#1a73e8").pack(anchor="w", padx=20, pady=(15,10))
        self.fig, self.ax = plt.subplots(figsize=(4.5,2.8), dpi=100)
        self.fig.patch.set_facecolor('white')
        self.ax.set_facecolor('#f8f9fa')
        self.ax.tick_params(axis='x', colors='#555', labelsize=8)
        self.ax.tick_params(axis='y', colors='#555', labelsize=8)
        self.ax.spines['bottom'].set_color('#ccc')
        self.ax.spines['left'].set_color('#ccc')
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.line, = self.ax.plot([], [], 'o-', color='#1a73e8', linewidth=2.5, markersize=5)
        self.ax.set_ylim(0,1.1)
        self.ax.set_ylabel('Confidence', color='#555', fontsize=9)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=15, pady=(0,15))

        sensors = ctk.CTkFrame(self, fg_color="white", corner_radius=12)
        sensors.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=(0,12))
        sensors.grid_columnconfigure((0,1,2,3,4), weight=1)
        ctk.CTkLabel(sensors, text="📊 System Status", font=("Helvetica",12,"bold"),
                     text_color="#1a73e8").grid(row=0, column=0, columnspan=5, sticky="w", padx=15, pady=(12,8))

        self.create_sensor_card(sensors, "♻️ BIN A", "0%", "#ff9500", 0)
        self.create_sensor_card(sensors, "🗑️ BIN B", "0%", "#ff3b30", 1)
        self.create_sensor_card(sensors, "⚡ METAL", "no metal", "#34c759", 2)
        self.create_sensor_card(sensors, "☠️ GAS", "CLEAN", "#0a84ff", 3)
        self.create_sensor_card(sensors, "📡 IR", "CLEAR", "#8e8eff", 4)

        test_btn = ctk.CTkButton(sensors, text="🔧 Test Motor2 (Eject)", command=self.test_motor2,
                                 fg_color="#ff9500", width=120)
        test_btn.grid(row=2, column=2, padx=10, pady=5)
        test_dir_btn = ctk.CTkButton(sensors, text="🔄 Test Motor2 Directions", 
                                     command=self.test_motor2_directions, fg_color="#34c759", width=150)
        test_dir_btn.grid(row=2, column=3, padx=10, pady=5)

    def create_sensor_card(self, parent, title, value, color, col):
        card = ctk.CTkFrame(parent, fg_color="#f8f9fa", border_width=2,
                            border_color=color, corner_radius=8)
        card.grid(row=1, column=col, padx=8, pady=(0,12), sticky="ew")
        ctk.CTkLabel(card, text=title, font=("Helvetica",11,"bold"), text_color="gray30").pack(pady=(10,4))
        lbl = ctk.CTkLabel(card, text=value, font=("Helvetica",22,"bold"), text_color=color)
        lbl.pack(pady=(4,10))
        if "BIN A" in title: self.lbl_bin_a = lbl
        elif "BIN B" in title: self.lbl_bin_b = lbl
        elif "METAL" in title: self.lbl_metal = lbl
        elif "GAS" in title: self.lbl_gas = lbl
        elif "IR" in title: self.lbl_ir = lbl

    def test_motor2(self):
        if self.recording:
            return
        threading.Thread(target=self.hw.move_second_motor_and_return, args=("PLASTIC",), daemon=True).start()

    def test_motor2_directions(self):
        if self.recording:
            return
        threading.Thread(target=self.hw.test_second_motor_directions, daemon=True).start()

    def update_plot(self, conf, label):
        self.plot_counter += 1
        self.plot_x.append(self.plot_counter)
        self.plot_y.append(conf)
        self.line.set_data(self.plot_x, self.plot_y)
        self.ax.set_xlim(max(0, self.plot_counter-20), self.plot_counter+1)
        self.ax.set_title(f"Detection: {label}", color="#888", fontsize=10, pad=8)
        self.canvas.draw()

    def update_gui_result(self, text, conf, img):
        symbol = "✅" if conf > 0.7 else "⚠️"
        self.lbl_result.configure(text=f"{symbol} {text.upper()} ({conf:.0%})")
        if text == "METAL":
            self.lbl_result.configure(text_color="#ff3b30")
        elif conf > 0.8:
            self.lbl_result.configure(text_color="#34c759")
        else:
            self.lbl_result.configure(text_color="#ff9500")
        if img:
            if img.mode == 'RGBA':
                img = img.convert('RGBA')
            self.lbl_camera.configure(image=ctk.CTkImage(img, size=(600,340)), text="")

    def check_ir(self):
        ir = self.hw.get_latest()['ir']
        if not self.recording and ir and not self.last_ir:
            self.start_detection()
        self.last_ir = ir
        self.after(100, self.check_ir)

    def start_detection(self):
        self.recording = True
        self.lbl_result.configure(text="🔄 ANALYZING...", text_color="#ff9500")
        threading.Thread(target=process_pipeline,
                         args=(self.model, self.camera, self.hw, self,
                               self.update_gui_result, self.update_plot),
                         kwargs={"done_cb": lambda: setattr(self, "recording", False)},
                         daemon=True).start()

    def update_sensors(self):
        a, b = self.hw.get_bin_percentages()
        data = self.hw.get_latest()
        self.lbl_metal.configure(text="⚠️ DETECTED" if data['metal'] else "✅ SAFE",
                                 text_color="#ff3b30" if data['metal'] else "#34c759")
        self.lbl_gas.configure(text="⚠️ DANGER" if data['gas'] else "✅ CLEAN",
                               text_color="#ff3b30" if data['gas'] else "#0a84ff")
        self.lbl_ir.configure(text="OBJECT" if data['ir'] else "CLEAR",
                              text_color="#ff9500" if data['ir'] else "#34c759")
        self.lbl_bin_a.configure(text=f"{int(a)}%", text_color="#ff3b30" if a>80 else "#ff9500" if a>50 else "#34c759")
        self.lbl_bin_b.configure(text=f"{int(b)}%", text_color="#ff3b30" if b>80 else "#ff9500" if b>50 else "#34c759")
        self.after(500, self.update_sensors)

    def on_close(self):
        self.hw.cleanup()
        self.camera.release()
        self.destroy()

if __name__ == "__main__":
    app = SmartWasteDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()