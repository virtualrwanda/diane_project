#!/usr/bin/env python3
"""
Smart Waste Management System – FINAL
- Includes combined_sequence and second_motor_to_target_and_back
- Ensures PLASTICS and IMYANDA go to different bins
"""

import os
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
import threading
import time
import json
import requests
from collections import deque
from datetime import datetime
import atexit
import signal
import sys
import logging

from picamera2 import Picamera2
import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from ultralytics import YOLO

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("⚠️ RPi.GPIO not found – simulation mode")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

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
IR_OBSTACLE_ACTIVE_HIGH = True
BUZZER_PIN = 10
LED_PIN = 16
GAS_SENSOR_PIN = 26
METAL_SENSOR_PIN = 4

# Bin dimensions
BIN_EMPTY_HEIGHT_CM = 58.98
BIN_FULL_HEIGHT_CM = 8.0
BIN_EMPTY_HEIGHT_CMb = 38.98
BIN_FULL_HEIGHT_CMb = 8.0

MODEL_PATH = "best1.pt"
NUM_CAPTURE_FRAMES = 3
CAPTURE_INTERVAL_S = 0.05

# Fixed mapping – only allowed categories
CLASS_MAPPING = {
    "plastic": "PLASTICS",
    "bottle": "PLASTICS",
    "container": "PLASTICS",
    "trash": "IMYANDA",
    "garbage": "IMYANDA",
    "glass": "IMYANDA",
    "litter": "IMYANDA",
    "waste": "IMYANDA",
    "metal": "METAL",
}

PLASTIC_LOW_CONF_THRESHOLD = 0.3

# ========== HARDWARE MANAGER ==========
class HardwareManager:
    def __init__(self):
        self.gpio_available = GPIO_AVAILABLE
        self.running = True
        self.data_lock = threading.Lock()
        self.data = {"metal": False, "gas": False, "ir": False, "dist_a": 0.0, "dist_b": 0.0}
        self.motor_lock = threading.Lock()

        if not self.gpio_available:
            return

        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        self.pins1 = [IN1, IN2, IN3, IN4]
        self.pins2 = [STEPPER2_IN1, STEPPER2_IN2, STEPPER2_IN3, STEPPER2_IN4]
        for pin in self.pins1 + self.pins2:
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, 0)

        self.sequence = [
            [1,0,0,0], [1,1,0,0], [0,1,0,0], [0,1,1,0],
            [0,0,1,0], [0,0,1,1], [0,0,0,1], [1,0,0,1]
        ]

        self.POSITIONS1 = {"METAL_WASTE": -812, "PLASTIC": 812}
        self.POSITIONS2 = {"IMYANDA": 812, "PLASTIC": -812}
        self.load_calibration()

        self.current_pos1 = 0
        self.current_pos2 = 0
        self.current_step_index1 = 0
        self.current_step_index2 = 0

        # Sensors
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
        logger.info("Hardware ready")
        logger.info(f"Motor2: PLASTIC={self.POSITIONS2['PLASTIC']}, IMYANDA={self.POSITIONS2['IMYANDA']}")

    def load_calibration(self):
        try:
            with open("motor_calibration.txt", "r") as f:
                for line in f:
                    if line.startswith("PLASTIC="):
                        self.POSITIONS2["PLASTIC"] = int(line.split("=")[1])
                    elif line.startswith("IMYANDA="):
                        self.POSITIONS2["IMYANDA"] = int(line.split("=")[1])
        except FileNotFoundError:
            pass

    def save_calibration(self):
        with open("motor_calibration.txt", "w") as f:
            f.write(f"PLASTIC={self.POSITIONS2['PLASTIC']}\n")
            f.write(f"IMYANDA={self.POSITIONS2['IMYANDA']}\n")

    def release_motor(self, pins):
        for pin in pins:
            GPIO.output(pin, 0)

    def set_step(self, pins, step_index):
        step = self.sequence[step_index % 8]
        for i in range(4):
            GPIO.output(pins[i], step[i])

    def move_steps(self, pins, steps, delay=0.002):
        with self.motor_lock:
            if pins == self.pins1:
                step_idx = self.current_step_index1
            else:
                step_idx = self.current_step_index2
            if steps == 0:
                return
            direction = 1 if steps > 0 else -1
            for _ in range(abs(steps)):
                step_idx = (step_idx + direction) % 8
                self.set_step(pins, step_idx)
                time.sleep(delay)
            if pins == self.pins1:
                self.current_step_index1 = step_idx
                self.current_pos1 += steps
            else:
                self.current_step_index2 = step_idx
                self.current_pos2 += steps
            self.release_motor(pins)

    def move_to_absolute(self, pins, target):
        with self.motor_lock:
            curr = self.current_pos1 if pins == self.pins1 else self.current_pos2
        steps = target - curr
        if steps != 0:
            logger.info(f"  Moving from {curr} to {target} ({steps} steps)")
            self.move_steps(pins, steps)

    def move_to_home(self, pins):
        self.move_to_absolute(pins, 0)

    def first_motor_to_plastic_and_back(self):
        self.move_to_absolute(self.pins1, self.POSITIONS1["PLASTIC"])
        self.move_to_home(self.pins1)

    # ---------------- CRITICAL FIXES ----------------
    def second_motor_to_target_and_back(self, target):
        """Move from opposite extreme to target, then home - guarantees different paths"""
        opposite = self.POSITIONS2["IMYANDA"] if target == "PLASTIC" else self.POSITIONS2["PLASTIC"]
        logger.info(f"  Moving to opposite extreme: {opposite}")
        self.move_to_absolute(self.pins2, opposite)
        time.sleep(0.5)
        logger.info(f"  Moving to target: {self.POSITIONS2[target]}")
        self.move_to_absolute(self.pins2, self.POSITIONS2[target])
        time.sleep(1.5)   # allow waste to fall
        self.move_to_home(self.pins2)

    def combined_sequence(self, trigger):
        logger.info(f"===== COMBINED SEQUENCE for {trigger} =====")
        self.first_motor_to_plastic_and_back()
        time.sleep(2)          # wait for waste to reach second stage
        self.second_motor_to_target_and_back(trigger)
        logger.info(f"===== FINISHED {trigger} =====")
    # ------------------------------------------------

    def sort_waste(self, category):
        logger.info(f"Sorting command: {category}")
        if not self.gpio_available:
            return
        try:
            if category == "METAL":
                self.move_to_absolute(self.pins1, self.POSITIONS1["METAL_WASTE"])
                self.move_to_home(self.pins1)
                self.move_to_home(self.pins2)
                time.sleep(0.2)
            elif category == "PLASTICS":
                self.combined_sequence("PLASTIC")
            elif category == "IMYANDA":
                self.combined_sequence("IMYANDA")
            else:
                logger.warning(f" category IMYANDA")
                return
            GPIO.output(BUZZER_PIN, True)
            time.sleep(0.1)
            GPIO.output(BUZZER_PIN, False)
        except Exception as e:
            logger.error(f"Sorting error: {e}")

    # ---------- Sensors ----------
    def _measure_distance(self, trig, echo):
        if not self.gpio_available:
            return 0.0
        GPIO.output(trig, True)
        time.sleep(0.00001)
        GPIO.output(trig, False)
        start = time.time()
        timeout = start + 0.04
        while GPIO.input(echo) == 0 and time.time() < timeout:
            pass
        if time.time() >= timeout:
            return 0.0
        pulse_start = time.time()
        while GPIO.input(echo) == 1 and time.time() < timeout:
            pass
        if time.time() >= timeout:
            return 0.0
        pulse_end = time.time()
        return ((pulse_end - pulse_start) * 34300) / 2

    def _sensor_loop(self):
        while self.running and self.gpio_available:
            try:
                new_data = {
                    "metal": GPIO.input(METAL_SENSOR_PIN) == 1,
                    "ir": (GPIO.input(IR_OBSTACLE_PIN) == 1) if IR_OBSTACLE_ACTIVE_HIGH else (GPIO.input(IR_OBSTACLE_PIN) == 0),
                    "gas": GPIO.input(GAS_SENSOR_PIN) == 0,
                    "dist_a": self._measure_distance(BIN_TRIGa, BIN_ECHOa),
                    "dist_b": self._measure_distance(PROXIMITY_TRIGb, PROXIMITY_ECHOb)
                }
                with self.data_lock:
                    self.data.update(new_data)
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Sensor loop error: {e}")

    def get_latest(self):
        with self.data_lock:
            return self.data.copy()

    def get_bin_percentages(self):
        d = self.get_latest()
        fill_a = max(0, min(100, (BIN_EMPTY_HEIGHT_CM - d['dist_a']) / (BIN_EMPTY_HEIGHT_CM - BIN_FULL_HEIGHT_CM) * 100)) if d['dist_a'] > 0 else 0
        fill_b = max(0, min(100, (BIN_EMPTY_HEIGHT_CMb - d['dist_b']) / (BIN_EMPTY_HEIGHT_CMb - BIN_FULL_HEIGHT_CMb) * 100)) if d['dist_b'] > 0 else 0
        return round(fill_a, 2), round(fill_b, 2)

    def cleanup(self):
        self.running = False
        if self.gpio_available:
            with self.motor_lock:
                self.release_motor(self.pins1)
                self.release_motor(self.pins2)
            GPIO.cleanup()
            logger.info("GPIO cleaned up")

# ========== YOLO UTILITIES ==========
def _to_pil_mask(mask, target_size):
    if mask is None:
        return None
    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[0]
    if mask_arr.size == 0:
        return None
    mask_img = Image.fromarray((mask_arr > 0.5).astype(np.uint8) * 255, mode="L")
    if mask_img.size != target_size:
        mask_img = mask_img.resize(target_size, resample=Image.NEAREST)
    return mask_img

def _get_mask_from_result(results, target_size):
    if not hasattr(results, "masks") or results.masks is None:
        return None
    return _to_pil_mask(results.masks.data, target_size)

def draw_overlay(img, text, conf, box_xyxy=None, mask=None):
    img_copy = img.copy()
    draw = ImageDraw.Draw(img_copy)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font = ImageFont.load_default()
    label = f"{text} {conf:.1%}"
    bbox = draw.textbbox((0,0), label, font=font)
    w, h = bbox[2]-bbox[0]+20, bbox[3]-bbox[1]+20
    draw.rectangle([10,10,10+w,10+h], fill="#00ff00", outline="black", width=2)
    draw.text((20,20), label, font=font, fill="black")
    if box_xyxy:
        x1,y1,x2,y2 = [int(v) for v in box_xyxy]
        draw.rectangle([x1,y1,x2,y2], outline="red", width=3)
    return img_copy

# ========== DETECTION PIPELINE ==========
def process_pipeline(model, picam2, hw, app, update_gui_cb, update_plot_cb, done_cb=None):
    try:
        frames = []
        for _ in range(NUM_CAPTURE_FRAMES):
            frame = picam2.capture_array()   # RGB
            if frame.ndim == 2:
                frame = frame[:,:,None].repeat(3, axis=2)
            elif frame.shape[2] == 4:
                frame = frame[:,:,:3]
            frames.append(Image.fromarray(frame, mode="RGB"))
            time.sleep(CAPTURE_INTERVAL_S)
    except Exception as e:
        logger.error(f"Camera error: {e}")
        if done_cb:
            app.after(0, done_cb)
        return

    if not frames:
        if done_cb:
            app.after(0, done_cb)
        return

    best_conf, best_class, best_img = 0.0, "IMYANDA", frames[-1]
    sensor_data = hw.get_latest()
    metal_sensor = sensor_data["metal"]

    infer_frames = [img.resize((640,360), Image.BILINEAR) for img in frames]
    all_results = model.predict(infer_frames, conf=0.5, verbose=False, imgsz=640)

    for i, res in enumerate(all_results):
        c_name, c_conf, box = None, 0.0, None
        if hasattr(res, 'probs') and res.probs:
            c_name = res.names[res.probs.top1]
            c_conf = res.probs.top1conf.item()
        elif len(res.boxes) > 0:
            c_name = res.names[int(res.boxes.cls[0])]
            c_conf = res.boxes.conf[0].item()
            box = res.boxes.xyxy[0].cpu().numpy()
            orig_w, orig_h = frames[i].size
            sx, sy = orig_w / infer_frames[i].width, orig_h / infer_frames[i].height
            box = [box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy]
        if c_name and c_conf > best_conf:
            best_conf, best_class = c_conf, c_name
            mask_img = _get_mask_from_result(res, frames[i].size)
            best_img = draw_overlay(frames[i].copy(), c_name, c_conf, box_xyxy=box, mask=mask_img)

    # Decision logic
    logger.info("="*50)
    logger.info(f"Detected: {best_class} (conf={best_conf:.2f})")
    base = CLASS_MAPPING.get(best_class.lower(), "IMYANDA")
    logger.info(f"Base category from mapping: {base}")

    final_cmd = base
    if base == "PLASTICS" and best_conf < PLASTIC_LOW_CONF_THRESHOLD:
        final_cmd = "IMYANDA"
        logger.info(f"Low confidence plastic -> override to IMYANDA")
    else:
        logger.info(f"Keeping {final_cmd}")

    if metal_sensor and final_cmd != "METAL":
        final_cmd = "METAL"
        logger.info(f"Metal sensor override -> METAL")

    logger.info(f"*** FINAL COMMAND TO SORT_WASTE: {final_cmd} ***")
    logger.info("="*50)

    hw.sort_waste(final_cmd)

    display = best_class if final_cmd == base else f"{best_class} → {final_cmd}"
    app.after(0, lambda: update_gui_cb(display, best_conf, best_img))
    app.after(0, lambda: update_plot_cb(best_conf, best_class))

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
    if done_cb:
        app.after(0, done_cb)

# ========== CLOUD UPLOAD ==========
def upload_data_to_cloud(payload):
    def _send():
        for attempt in range(3):
            try:
                r = requests.post(API_BASE_URL, json=payload, timeout=10)
                if r.status_code == 200:
                    logger.info("Cloud upload successful")
                    return
            except Exception as e:
                logger.warning(f"Upload attempt {attempt+1} failed: {e}")
            time.sleep(2**attempt)
    threading.Thread(target=_send, daemon=True).start()

# ========== GUI ==========
class SmartWasteDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Smart Waste Management - Final")
        self.geometry("1400x850")
        ctk.set_appearance_mode("Light")

        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model {MODEL_PATH} not found")
            sys.exit(1)
        self.model = YOLO(MODEL_PATH)

        # Camera setup
        self.picam2 = Picamera2()
        self.picam2.configure(self.picam2.create_video_configuration(main={"size": (1280,720), "format": "RGB888"}))
        self.picam2.start()
        self.picam2.set_controls({"AwbMode": 5, "ColourGains": (1.0, 1.0)})
        time.sleep(2)

        self.hw = HardwareManager()
        self.recording = False
        self.last_detection_time = 0
        self.cooldown_ms = 5000

        self.plot_x = deque(maxlen=20)
        self.plot_y = deque(maxlen=20)
        self.plot_counter = 0
        self.last_ir = False

        self._setup_ui()
        self.update_sensors()
        self.after(100, self.check_ir)

        atexit.register(self._cleanup)
        signal.signal(signal.SIGINT, lambda s,f: self._cleanup())
        signal.signal(signal.SIGTERM, lambda s,f: self._cleanup())

    def _cleanup(self):
        self.hw.cleanup()
        try:
            self.picam2.stop()
        except:
            pass
        self.destroy()

    def _setup_ui(self):
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="#1a73e8", height=80)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="Smart Waste - Final (Corrected Mapping)", font=("Helvetica",20,"bold"), text_color="white").pack(pady=20)

        main = ctk.CTkFrame(self, fg_color="#f0f2f5")
        main.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=12, pady=12)
        main.grid_columnconfigure(0, weight=2)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        # Left: camera feed
        left = ctk.CTkFrame(main, fg_color="white", corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0,12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(left, text="📹 Detection Feed", font=("Helvetica",14,"bold")).grid(row=0, column=0, sticky="w", padx=20, pady=10)
        self.lbl_camera = ctk.CTkLabel(left, text="Waiting...", width=500, height=280, fg_color="#e8ecf0")
        self.lbl_camera.grid(row=1, column=0, sticky="nsew", padx=15, pady=10)
        self.lbl_result = ctk.CTkLabel(left, text="Last Detection: None", font=("Helvetica",16,"bold"))
        self.lbl_result.grid(row=2, column=0, pady=10)

        # Right: calibration and plot
        right = ctk.CTkFrame(main, fg_color="white", corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=0)
        right.grid_rowconfigure(1, weight=1)

        cal_frame = ctk.CTkFrame(right, fg_color="#f8f9fa")
        cal_frame.grid(row=0, column=0, sticky="ew", padx=15, pady=15)
        ctk.CTkLabel(cal_frame, text="🔧 Motor 2 Calibration", font=("Helvetica",14,"bold")).pack(pady=5)

        pf = ctk.CTkFrame(cal_frame)
        pf.pack(fill="x", pady=5)
        ctk.CTkLabel(pf, text="PLASTIC steps:").pack(side="left", padx=5)
        self.plastic_var = ctk.IntVar(value=self.hw.POSITIONS2["PLASTIC"])
        ctk.CTkEntry(pf, textvariable=self.plastic_var, width=100).pack(side="left", padx=5)
        ctk.CTkButton(pf, text="Set & Test", command=self.set_plastic_test, fg_color="#34c759").pack(side="left", padx=5)

        imf = ctk.CTkFrame(cal_frame)
        imf.pack(fill="x", pady=5)
        ctk.CTkLabel(imf, text="IMYANDA steps:").pack(side="left", padx=5)
        self.imyanda_var = ctk.IntVar(value=self.hw.POSITIONS2["IMYANDA"])
        ctk.CTkEntry(imf, textvariable=self.imyanda_var, width=100).pack(side="left", padx=5)
        ctk.CTkButton(imf, text="Set & Test", command=self.set_imyanda_test, fg_color="#ff3b30").pack(side="left", padx=5)

        ctk.CTkButton(cal_frame, text="Save Calibration", command=self.save_calib, fg_color="#0a84ff").pack(pady=10)
        self.pos_label = ctk.CTkLabel(cal_frame, text="Motor2 pos: 0")
        self.pos_label.pack()

        plot_frame = ctk.CTkFrame(right)
        plot_frame.grid(row=1, column=0, sticky="nsew", padx=15, pady=15)
        self.fig, self.ax = plt.subplots(figsize=(4,2.5))
        self.line, = self.ax.plot([], [], 'o-')
        self.ax.set_ylim(0,1.1)
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Bottom: sensors
        sensors = ctk.CTkFrame(self, fg_color="white")
        sensors.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=12)
        sensor_labels = [("♻️ BIN A", "#ff9500"), ("🗑️ BIN B", "#ff3b30"), ("⚡ METAL", "#34c759"), ("☠️ GAS", "#0a84ff"), ("📡 IR", "#8e8eff")]
        self.sensor_widgets = {}
        for i, (title, color) in enumerate(sensor_labels):
            card = ctk.CTkFrame(sensors, border_width=2, border_color=color)
            card.grid(row=1, column=i, padx=5, pady=5, sticky="ew")
            ctk.CTkLabel(card, text=title, font=("Helvetica",10,"bold")).pack(pady=(5,0))
            lbl = ctk.CTkLabel(card, text="0%", font=("Helvetica",18,"bold"), text_color=color)
            lbl.pack(pady=(0,5))
            self.sensor_widgets[title] = lbl

        # Manual test buttons
        btn_frame = ctk.CTkFrame(sensors, fg_color="transparent")
        btn_frame.grid(row=2, column=0, columnspan=5, pady=10)
        ctk.CTkButton(btn_frame, text="Manual PLASTIC", command=self.test_plastic, fg_color="#34c759").pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="Manual IMYANDA", command=self.test_imyanda, fg_color="#ff3b30").pack(side="left", padx=10)

        self.update_motor2_display()

    def update_motor2_display(self):
        self.pos_label.configure(text=f"Motor2 pos: {self.hw.current_pos2} steps")
        self.after(500, self.update_motor2_display)

    def set_plastic_test(self):
        if self.recording: return
        self.hw.POSITIONS2["PLASTIC"] = self.plastic_var.get()
        threading.Thread(target=self.hw.combined_sequence, args=("PLASTIC",), daemon=True).start()

    def set_imyanda_test(self):
        if self.recording: return
        self.hw.POSITIONS2["IMYANDA"] = self.imyanda_var.get()
        threading.Thread(target=self.hw.combined_sequence, args=("IMYANDA",), daemon=True).start()

    def save_calib(self):
        self.hw.save_calibration()
        logger.info("Calibration saved")

    def test_plastic(self):
        if self.recording: return
        threading.Thread(target=self.hw.combined_sequence, args=("PLASTIC",), daemon=True).start()

    def test_imyanda(self):
        if self.recording: return
        threading.Thread(target=self.hw.combined_sequence, args=("IMYANDA",), daemon=True).start()

    def update_plot(self, conf, label):
        self.plot_counter += 1
        self.plot_x.append(self.plot_counter)
        self.plot_y.append(conf)
        self.line.set_data(self.plot_x, self.plot_y)
        self.ax.set_xlim(max(0, self.plot_counter-20), self.plot_counter+1)
        self.canvas.draw()

    def update_gui_result(self, text, conf, img):
        self.lbl_result.configure(text=f"{text.upper()} ({conf:.0%})")
        if img:
            self.lbl_camera.configure(image=ctk.CTkImage(img, size=(500,280)), text="")

    def check_ir(self):
        ir = self.hw.get_latest()['ir']
        now = int(time.time()*1000)
        if not self.recording and ir and not self.last_ir and (now - self.last_detection_time) > self.cooldown_ms:
            self.start_detection()
            self.last_detection_time = now
        self.last_ir = ir
        self.after(100, self.check_ir)

    def start_detection(self):
        self.recording = True
        self.lbl_result.configure(text="🔄 ANALYZING...")
        threading.Thread(target=process_pipeline, args=(self.model, self.picam2, self.hw, self, self.update_gui_result, self.update_plot), kwargs={"done_cb": lambda: setattr(self, "recording", False)}, daemon=True).start()

    def update_sensors(self):
        a,b = self.hw.get_bin_percentages()
        d = self.hw.get_latest()
        self.sensor_widgets["♻️ BIN A"].configure(text=f"{int(a)}%")
        self.sensor_widgets["🗑️ BIN B"].configure(text=f"{int(b)}%")
        self.sensor_widgets["⚡ METAL"].configure(text="⚠️ METAL" if d['metal'] else "✅ SAFE", text_color="#ff3b30" if d['metal'] else "#34c759")
        self.sensor_widgets["☠️ GAS"].configure(text="⚠️ GAS" if d['gas'] else "✅ CLEAN", text_color="#ff3b30" if d['gas'] else "#0a84ff")
        self.sensor_widgets["📡 IR"].configure(text="🔴 OBJECT" if d['ir'] else "⚪ CLEAR", text_color="#ff9500" if d['ir'] else "#34c759")
        self.after(500, self.update_sensors)

if __name__ == "__main__":
    app = SmartWasteDashboard()
    app.protocol("WM_DELETE_WINDOW", app._cleanup)
    app.mainloop()