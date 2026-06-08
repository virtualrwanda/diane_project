#!/usr/bin/env python3
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import json
import shutil
import RPi.GPIO as GPIO

# ================================
# CONFIGURATION (config.json)
# ================================
CONFIG_FILE = "config.json"

DEFAULT_CONFIG = {
    "model_path": "best.pt",
    "video_file": "video.h264",
    "frame_dir": "processed_frames",
    "preview_size": [280, 210],
    "font_path": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "overlay_font_size": 36,
    "process_every_n_frames": 1,
    "record_duration_ms": 10000,
    "analyze_start_sec": 3,
    "analyze_duration_sec": 4,
    "ir_obstacle_pin": 25,
    "buzzer_pin": 16,
    "led_pin": 18,
    "gas_sensor_pin": 27,
    "servo1_pin": 12,
    "servo2_pin": 5,
    "metal_sensor_pin": 17,
    "bin_trig_a": 6,
    "bin_echo_a": 13,
    "proximity_trig_b": 23,
    "proximity_echo_b": 24,
    "bin_a": {"empty_cm": 58.98, "full_cm": 8.0},
    "bin_b": {"empty_cm": 38.98, "full_cm": 8.0},
    "servo1": {"center": 123, "min": 2, "max": 198},
    "servo2": {"center": 123, "min": 0, "max": 180},
    "metal_categories": ["metal_can", "metal_bottle", "metal_container"],
    "non_metal_categories": ["plastic", "paper", "glass"],
    "hazardous_categories": ["battery", "chemical", "medical", "hazardous"],
    "ir_debounce_ms": 500,
    "frame_retention_hours": 24
}

# Load config
if Path(CONFIG_FILE).exists():
    with open(CONFIG_FILE) as f:
        cfg = json.load(f)
else:
    cfg = DEFAULT_CONFIG
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

# Apply config
MODEL_PATH = cfg["model_path"]
VIDEO_FILE = cfg["video_file"]
FRAME_DIR = cfg["frame_dir"]
PREVIEW_SIZE = tuple(cfg["preview_size"])
FONT_PATH = cfg["font_path"]
OVERLAY_FONT_SIZE = cfg["overlay_font_size"]
PROCESS_EVERY_N_FRAMES = cfg["process_every_n_frames"]
RECORD_DURATION_MS = cfg["record_duration_ms"]
ANALYZE_START = cfg["analyze_start_sec"]
ANALYZE_DURATION = cfg["analyze_duration_sec"]

IR_OBSTACLE_PIN = cfg["ir_obstacle_pin"]
BUZZER_PIN = cfg["buzzer_pin"]
LED_PIN = cfg["led_pin"]
GAS_SENSOR_PIN = cfg["gas_sensor_pin"]
SERVO1_PIN = cfg["servo1_pin"]
SERVO2_PIN = cfg["servo2_pin"]
METAL_SENSOR_PIN = cfg["metal_sensor_pin"]
BIN_TRIGa = cfg["bin_trig_a"]
BIN_ECHOa = cfg["bin_echo_a"]
PROXIMITY_TRIGb = cfg["proximity_trig_b"]
PROXIMITY_ECHOb = cfg["proximity_echo_b"]

BIN_EMPTY_HEIGHT_CM = cfg["bin_a"]["empty_cm"]
BIN_FULL_HEIGHT_CM = cfg["bin_a"]["full_cm"]
BIN_EMPTY_HEIGHT_CMb = cfg["bin_b"]["empty_cm"]
BIN_FULL_HEIGHT_CMb = cfg["bin_b"]["full_cm"]

CENTER_ANGLE = cfg["servo1"]["center"]
SERVO1_MAX = cfg["servo1"]["max"]
SERVO1_MIN = cfg["servo1"]["min"]
SERVO2_CENTER = cfg["servo2"]["center"]
SERVO2_MAX = cfg["servo2"]["max"]
SERVO2_MIN = cfg["servo2"]["min"]

METAL_CATEGORIES = cfg["metal_categories"]
HAZARDOUS_CATEGORIES = cfg["hazardous_categories"]
IR_DEBOUNCE_MS = cfg["ir_debounce_ms"]
FRAME_RETENTION_HOURS = cfg["frame_retention_hours"]

Path(FRAME_DIR).mkdir(exist_ok=True)

RECORD_CMD = [
    "libcamera-vid", "-t", str(RECORD_DURATION_MS),
    "--nopreview", "-o", VIDEO_FILE
]

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ================================
# GPIO Setup
# ================================
GPIO.setmode(GPIO.BCM)
GPIO.setup(IR_OBSTACLE_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(METAL_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(GAS_SENSOR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.setup(LED_PIN, GPIO.OUT)
GPIO.setup(BIN_TRIGa, GPIO.OUT)
GPIO.setup(BIN_ECHOa, GPIO.IN)
GPIO.setup(PROXIMITY_TRIGb, GPIO.OUT)
GPIO.setup(PROXIMITY_ECHOb, GPIO.IN)
GPIO.setup(SERVO1_PIN, GPIO.OUT)
GPIO.setup(SERVO2_PIN, GPIO.OUT)

servo1 = GPIO.PWM(SERVO1_PIN, 50)
servo2 = GPIO.PWM(SERVO2_PIN, 50)
servo1.start(0)
servo2.start(0)

GPIO.output(BUZZER_PIN, GPIO.LOW)
GPIO.output(LED_PIN, GPIO.LOW)
GPIO.output(BIN_TRIGa, GPIO.LOW)
GPIO.output(PROXIMITY_TRIGb, GPIO.LOW)

print("GPIO initialized - IR: LOW = Clear, HIGH = Waste detected")

# ================================
# IR TEST FUNCTION (prints exactly as requested)
# ================================
def test_ir_sensor():
    """
    LOW  → Clear
    HIGH → waste detected!
    """
    if GPIO.input(IR_OBSTACLE_PIN) == 0:
        print("Clear")
    else:
        print("waste detected!")

# Run once at startup
test_ir_sensor()

# ================================
# MAIN APP CLASS
# ================================
class IRAutoRecordApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Smart Waste Sorting")
        self.geometry("800x480")
        self.minsize(800, 480)

        # State
        self.recording_active = False
        self.processing_active = False
        self.waste_available = False
        self.current_record_process = None
        self.process_thread = None
        self.last_waste_state = False
        self.last_ir_change = 0
        self.hazardous_gas_detected = False
        self.log_queue = Queue()
        self.model = None

        self.load_model()
        self.build_gui()
        self.initialize_servos()
        self.after(100, self.process_log_queue)
        self.after(1000, self.monitor_sensors)
        self.after(3600000, self.cleanup_old_frames)

    def build_gui(self):
        self.configure(fg_color="#0F0F1E")

        # Header
        header = ctk.CTkFrame(self, fg_color="#1E1E2E", height=50)
        header.pack(fill="x")
        header.pack_propagate(False)

        title = ctk.CTkLabel(header, text="Smart Waste Sorting", text_color="#00D4FF",
                            font=ctk.CTkFont(size=14, weight="bold"))
        title.pack(side="left", padx=12, pady=10)

        self.lbl_status = ctk.CTkLabel(header, text="Ready", text_color="#4CAF50",
                                      font=ctk.CTkFont(size=9, weight="bold"))
        self.lbl_status.pack(side="right", padx=12, pady=10)

        self.btn_emergency = ctk.CTkButton(header, text="STOP", fg_color="#FF0000",
                                          text_color="#FFFFFF", width=60, height=28,
                                          font=ctk.CTkFont(size=10, weight="bold"),
                                          command=self.emergency_stop)
        self.btn_emergency.pack(side="right", padx=5, pady=8)

        # Left: Preview + Controls
        left_frame = ctk.CTkFrame(self, fg_color="#0F0F1E")
        left_frame.pack(side="left", fill="both", expand=True, padx=8, pady=8)

        ctk.CTkLabel(left_frame, text="Preview", text_color="#A0A0B0",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", pady=(0, 4))

        self.lbl_video = ctk.CTkLabel(left_frame, text="Waiting...", width=PREVIEW_SIZE[0],
                                     height=PREVIEW_SIZE[1], fg_color="#1E1E2E", text_color="#606070")
        self.lbl_video.pack(pady=(0, 8))

        btn_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(0, 8))

        self.btn_record = ctk.CTkButton(btn_frame, text="Record", width=80, height=28,
                                       fg_color="#00D4FF", text_color="#000000",
                                       font=ctk.CTkFont(size=10, weight="bold"),
                                       command=self.start_record)
        self.btn_record.pack(side="left", padx=(0, 4))

        self.btn_stop = ctk.CTkButton(btn_frame, text="Stop", width=80, height=28,
                                     fg_color="#FF6B6B", text_color="#FFFFFF",
                                     font=ctk.CTkFont(size=10, weight="bold"),
                                     command=self.stop_operations, state="disabled")
        self.btn_stop.pack(side="left", padx=(0, 4))

        # IR Test Button
        ctk.CTkButton(btn_frame, text="IR Test", width=70, height=28,
                      fg_color="#606070", text_color="#FFFFFF",
                      font=ctk.CTkFont(size=9),
                      command=test_ir_sensor).pack(side="left", padx=(0, 4))

        ctk.CTkButton(btn_frame, text="Test", width=50, height=28,
                      fg_color="#404050", command=self.show_test_menu).pack(side="left")

        self.lbl_result = ctk.CTkLabel(left_frame, text="No result", text_color="#808090",
                                      font=ctk.CTkFont(size=9))
        self.lbl_result.pack(anchor="w", pady=(0, 4))

        # Right: Status
        right_frame = ctk.CTkFrame(self, fg_color="transparent")
        right_frame.pack(side="right", fill="both", padx=8, pady=8, expand=False)

        status_top = ctk.CTkFrame(right_frame, fg_color="transparent")
        status_top.pack(fill="x", pady=(0, 4))

        self.card_ir = StatusCard(status_top, "IR Beam")
        self.card_ir.pack(fill="x", pady=(0, 2))
        self.card_metal = StatusCard(status_top, "Metal")
        self.card_metal.pack(fill="x", pady=(0, 2))
        self.card_gas = StatusCard(status_top, "Gas")
        self.card_gas.pack(fill="x")

        status_mid = ctk.CTkFrame(right_frame, fg_color="transparent")
        status_mid.pack(fill="x", pady=(0, 4))
        self.card_bin_a = StatusCard(status_mid, "Bin A")
        self.card_bin_a.pack(fill="x", pady=(0, 2))
        self.card_bin_b = StatusCard(status_mid, "Bin B")
        self.card_bin_b.pack(fill="x")

        ctk.CTkLabel(right_frame, text="System Log", text_color="#A0A0B0",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", pady=(0, 4))

        self.txt_log = ctk.CTkTextbox(right_frame, height=120, font=ctk.CTkFont(size=8),
                                     fg_color="#1E1E2E", text_color="#A0A0B0")
        self.txt_log.pack(fill="both", expand=True)
        self.txt_log.insert("0.0", "System initialized\n")
        self.txt_log.configure(state="disabled")

    def log(self, txt):
        self.log_queue.put(txt)

    def process_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.txt_log.configure(state="normal")
                ts = datetime.now().strftime("%H:%M:%S")
                self.txt_log.insert("end", f"[{ts}] {msg}\n")
                self.txt_log.see("end")
                self.txt_log.configure(state="disabled")
        except Empty:
            pass
        self.after(100, self.process_log_queue)

    def set_status(self, txt, col="#FFFFFF"):
        self.after(0, lambda: self.lbl_status.configure(text=txt, text_color=col))

    def show_preview(self, ctk_img):
        self.lbl_video.configure(image=ctk_img, text="")
        self.ctk_frame = ctk_img

    def load_model(self):
        try:
            self.model = YOLO(MODEL_PATH)
            self.log("Model loaded")
        except Exception as e:
            self.log(f"Model error: {e}")

    def initialize_servos(self):
        self.set_servo_angle(servo1, CENTER_ANGLE)
        self.set_servo_angle(servo2, SERVO2_CENTER)
        self.log("Servos centered")

    def emergency_stop(self):
        self.stop_operations()
        self.initialize_servos()
        activate_buzzer(0.5)
        self.log("EMERGENCY STOP")

    def measure_distance(self, trig_pin, echo_pin):
        GPIO.output(trig_pin, GPIO.HIGH)
        time.sleep(0.00001)
        GPIO.output(trig_pin, GPIO.LOW)

        start_time = time.time()
        stop_time = time.time()

        timeout = start_time + 0.1
        while GPIO.input(echo_pin) == GPIO.LOW and time.time() < timeout:
            start_time = time.time()

        timeout = start_time + 0.1
        while GPIO.input(echo_pin) == GPIO.HIGH and time.time() < timeout:
            stop_time = time.time()

        elapsed = stop_time - start_time
        if elapsed <= 0:
            return -1
        return round((elapsed * 34300) / 2, 2)

    def calculate_bin_capacity_a(self):
        d = self.measure_distance(BIN_TRIGa, BIN_ECHOa)
        if d < 0 or d >= BIN_EMPTY_HEIGHT_CM: return 0
        if d <= BIN_FULL_HEIGHT_CM: return 100
        fill = 100 * (1 - (d - BIN_FULL_HEIGHT_CM) / (BIN_EMPTY_HEIGHT_CM - BIN_FULL_HEIGHT_CM))
        return max(0, min(100, round(fill)))

    def calculate_bin_capacity_b(self):
        d = self.measure_distance(PROXIMITY_TRIGb, PROXIMITY_ECHOb)
        if d < 0 or d >= BIN_EMPTY_HEIGHT_CMb: return 0
        if d <= BIN_FULL_HEIGHT_CMb: return 100
        fill = 100 * (1 - (d - BIN_FULL_HEIGHT_CMb) / (BIN_EMPTY_HEIGHT_CMb - BIN_FULL_HEIGHT_CMb))
        return max(0, min(100, round(fill)))

    def check_bin_levels(self):
        return self.calculate_bin_capacity_a(), self.calculate_bin_capacity_b()

    def check_ir_sensor(self):
        """
        Return True when waste BLOCKS the beam → HIGH
        LOW = Clear (unblocked)
        HIGH = Waste detected!
        """
        try:
            raw = GPIO.input(IR_OBSTACLE_PIN) == GPIO.HIGH   # HIGH = blocked
            now = time.time() * 1000
            if raw != self.waste_available:
                if now - self.last_ir_change > IR_DEBOUNCE_MS:
                    self.waste_available = raw
                    self.last_ir_change = now
            return self.waste_available
        except Exception:
            return self.waste_available

    def check_metal_sensor(self):
        try:
            return GPIO.input(METAL_SENSOR_PIN) == GPIO.LOW
        except:
            return False

    def check_gas_sensor(self):
        try:
            detected = GPIO.input(GAS_SENSOR_PIN) == GPIO.HIGH
            if detected and not self.hazardous_gas_detected:
                activate_led(True)
                self.log("HAZARDOUS GAS!")
            elif not detected and self.hazardous_gas_detected:
                activate_led(False)
            self.hazardous_gas_detected = detected
            return detected
        except:
            return self.hazardous_gas_detected

    def update_ir_status(self, blocked):
        self.card_ir.set_value("BLOCKED" if blocked else "CLEAR", "#FF6B6B" if blocked else "#4CAF50")

    def update_metal_status(self, is_metal):
        self.card_metal.set_value("METAL" if is_metal else "None", "#FF6B6B" if is_metal else "#808090")

    def update_gas_status(self, detected):
        self.card_gas.set_value("HAZARD" if detected else "Safe", "#FF6B6B" if detected else "#4CAF50")

    def update_bin_status(self, a, b):
        def color(c): return "#FF6B6B" if c >= 95 else "#FFA500" if c >= 80 else "#4CAF50"
        self.card_bin_a.set_value(f"{a}%", color(a))
        self.card_bin_b.set_value(f"{b}%", color(b))

    def angle_to_duty_cycle(self, angle):
        return 2 + (angle / 180.0) * 10

    def set_servo_angle(self, servo, angle):
        duty = self.angle_to_duty_cycle(angle)
        servo.ChangeDutyCycle(duty)
        time.sleep(0.5)
        servo.ChangeDutyCycle(0)

    def sort_waste_nonblocking(self, is_metal, category):
        def step1():
            angle = SERVO1_MAX if is_metal else SERVO1_MIN
            self.set_servo_angle(servo1, angle)
            self.after(2000, step2)
        def step2():
            self.set_servo_angle(servo2, SERVO2_MAX)
            self.after(1500, self.reset_servos)
        step1()

    def reset_servos(self):
        self.set_servo_angle(servo1, CENTER_ANGLE)
        self.set_servo_angle(servo2, SERVO2_CENTER)

    def start_record(self):
        if self.recording_active or not self.waste_available:
            return
        self.recording_active = True
        self.btn_record.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.set_status("Recording", "#FF6B6B")
        self.log("Recording 10s video...")
        self.current_record_process = subprocess.Popen(RECORD_CMD)
        self.after(RECORD_DURATION_MS + 1000, self.finish_record)

    def finish_record(self):
        if not self.recording_active:
            return
        if self.current_record_process and self.current_record_process.poll() is None:
            self.current_record_process.terminate()
            try:
                self.current_record_process.wait(timeout=2)
            except:
                self.current_record_process.kill()
        self.recording_active = False

        if self.waste_available:
            self.set_status("Processing", "#FFA500")
            self.log("Analyzing middle 4s...")
            self.process_thread = threading.Thread(
                target=self.process_video,
                args=(self.log_queue.put, self.set_status, self.show_preview),
                daemon=True
            )
            self.process_thread.start()
        else:
            self.set_status("Ready", "#4CAF50")
        self.btn_record.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def process_video(self, log_func, status_func, preview_func):
        self.processing_active = True
        video_path = Path(VIDEO_FILE)
        if not video_path.exists():
            log_func("Video not found")
            self.processing_active = False
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_dir = Path("temp_frames") / ts
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            if not self.waste_available:
                log_func("Waste removed")
                status_func("Cancelled", "#FF6B6B")
                return

            subprocess.run([
                "ffmpeg", "-i", VIDEO_FILE,
                "-ss", str(ANALYZE_START), "-t", str(ANALYZE_DURATION),
                "-vf", f"fps=1/{PROCESS_EVERY_N_FRAMES}",
                str(temp_dir / "frame_%04d.jpg")
            ], check=True, capture_output=True)

            frames = sorted(temp_dir.glob("frame_*.jpg"))
            if not frames:
                log_func("No frames")
                return

            results = {}
            cat_conf = {}
            hazardous = False

            for i, fp in enumerate(frames):
                if not self.waste_available:
                    break
                img = Image.open(fp).convert("RGB")
                res = self.model.predict(img, conf=0.5, verbose=False)[0]
                probs = res.probs
                cid = probs.top1
                conf = probs.top1conf.item()
                name = res.names[cid]

                if name in HAZARDOUS_CATEGORIES:
                    hazardous = True
                    log_func(f"HAZARD: {name}")

                proc_img = add_overlay(img.copy(), name, conf)
                proc_path = Path(FRAME_DIR) / f"{ts}_f{i+1:03d}.jpg"
                proc_img.save(proc_path)

                results[name] = results.get(name, 0) + 1
                cat_conf.setdefault(name, []).append(conf)

                if i == len(frames) - 1:
                    ctk_img = ctk.CTkImage(light_image=proc_img, dark_image=proc_img, size=PREVIEW_SIZE)
                    preview_func(ctk_img)

            if self.waste_available and results:
                dominant = max(results.items(), key=lambda x: x[1])[0]
                avg_conf = sum(cat_conf[dominant]) / len(cat_conf[dominant])
                is_metal = self.check_metal_sensor()
                metal_str = "METAL" if is_metal else "NON-METAL"
                haz_str = " [HAZ]" if hazardous else ""
                self.lbl_result.configure(text=f"{dominant} | {metal_str}{haz_str}", text_color="#FF6B6B" if hazardous else "#4CAF50")
                log_func(f"Result: {dominant} ({avg_conf:.1%}) {metal_str}{haz_str}")
                self.sort_waste_nonblocking(is_metal, dominant)
                a, b = self.check_bin_levels()
                self.update_bin_status(a, b)
                if a >= 95 or b >= 95:
                    activate_buzzer(3)
            else:
                log_func("No result")
        except Exception as e:
            log_func(f"Error: {e}")
        finally:
            self.processing_active = False
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

    def stop_operations(self):
        was_active = self.processing_active or self.recording_active
        self.processing_active = self.recording_active = False
        self.waste_available = False
        if self.current_record_process and self.current_record_process.poll() is None:
            self.current_record_process.terminate()
            try:
                self.current_record_process.wait(timeout=2)
            except:
                self.current_record_process.kill()
        if was_active:
            self.log("Stopped")
            self.set_status("Ready", "#4CAF50")
        self.btn_stop.configure(state="disabled")
        self.btn_record.configure(state="normal")
        return was_active

    def monitor_sensors(self):
        self.check_gas_sensor()
        self.update_gas_status(self.hazardous_gas_detected)
        self.update_metal_status(self.check_metal_sensor())

        if int(time.time()) % 5 == 0:
            a, b = self.check_bin_levels()
            self.update_bin_status(a, b)
            if a >= 95 or b >= 95:
                activate_buzzer(3)

        waste_now = self.check_ir_sensor()
        if waste_now != self.last_waste_state:
            self.log("Waste detected!" if waste_now else "Waste cleared")
            self.last_waste_state = waste_now
        self.update_ir_status(waste_now)

        if waste_now and not self.recording_active and not self.processing_active:
            self.start_record()

        self.after(200, self.monitor_sensors)

    def cleanup_old_frames(self):
        now = time.time()
        for f in Path(FRAME_DIR).glob("*.jpg"):
            if now - f.stat().st_mtime > FRAME_RETENTION_HOURS * 3600:
                f.unlink()
        self.after(3600000, self.cleanup_old_frames)

    def show_test_menu(self):
        win = ctk.CTkToplevel(self)
        win.title("Test")
        win.geometry("250x180")
        ctk.CTkButton(win, text="Buzzer", command=lambda: activate_buzzer(1)).pack(pady=5, fill="x", padx=10)
        ctk.CTkButton(win, text="LED On", command=lambda: activate_led(True)).pack(pady=5, fill="x", padx=10)
        ctk.CTkButton(win, text="Check Bins", command=lambda: self.manual_bin_check()).pack(pady=5, fill="x", padx=10)
        ctk.CTkButton(win, text="Center Servos", command=self.initialize_servos).pack(pady=5, fill="x", padx=10)

    def manual_bin_check(self):
        a, b = self.check_bin_levels()
        self.update_bin_status(a, b)
        self.log(f"Bins: A={a}%, B={b}%")

# ================================
# Helper Functions
# ================================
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

def add_overlay(img: Image.Image, label: str, conf: float) -> Image.Image:
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT_PATH, OVERLAY_FONT_SIZE)
    except:
        font = ImageFont.load_default()
    text = f"{label} {conf:.1%}"
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = img.width - w - 15, 15
    draw.rectangle([x-8, y-8, x+w+8, y+h+8], fill=(0,0,0,180))
    draw.text((x, y), text, font=font, fill=(0,255,0))
    return img

class StatusCard(ctk.CTkFrame):
    def __init__(self, parent, label, **kwargs):
        super().__init__(parent, fg_color="#1E1E2E", **kwargs)
        ctk.CTkLabel(self, text=label, text_color="#A0A0B0", font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=8, pady=(6, 2))
        self.value = ctk.CTkLabel(self, text="--", text_color="#FFFFFF", font=ctk.CTkFont(size=11, weight="bold"))
        self.value.pack(anchor="w", padx=8, pady=(0, 6))
    def set_value(self, text, color="#FFFFFF"):
        self.value.configure(text=text, text_color=color)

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
        app = IRAutoRecordApp()
        app.mainloop()
    finally:
        servo1.stop()
        servo2.stop()
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        GPIO.output(LED_PIN, GPIO.LOW)
        GPIO.cleanup()