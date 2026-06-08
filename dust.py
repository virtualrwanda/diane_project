#!/usr/bin/env python3
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from io import BytesIO

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ================================
# CONFIGURATION
# ================================
MODEL_PATH = "best.pt"
VIDEO_FILE = "video.h264"           # Fixed filename (overwrites)
FRAME_DIR = "processed_frames"
PREVIEW_SIZE = (500, 380)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OVERLAY_FONT_SIZE = 36
PROCESS_EVERY_N_FRAMES = 3
RECORD_DURATION_MS = 10000          # 10 seconds

# IR OBSTACLE SENSOR
IR_OBSTACLE_PIN = 25

os.makedirs(FRAME_DIR, exist_ok=True)

# RECORD COMMAND (NO PREVIEW, FIXED FILE)
RECORD_CMD = [
    "libcamera-vid",
    "-t", str(RECORD_DURATION_MS),
    "--nopreview",                  # No preview during recording
    "-o", VIDEO_FILE                # Always save as video.h264
]

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")


# ================================
# GPIO Setup
# ================================
try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(IR_OBSTACLE_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    IR_AVAILABLE = True
except Exception as e:
    print(f"GPIO not available: {e}")
    IR_AVAILABLE = False


# ================================
# Video Processor
# ================================
def process_video(model, log_func, status_func, preview_func):
    video_path = Path(VIDEO_FILE)
    if not video_path.exists():
        log_func("video.h264 not found.")
        return

    log_func("Processing video.h264...")
    status_func("Extracting frames...", "orange")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_dir = Path("temp_frames") / ts
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run([
            "ffmpeg", "-i", VIDEO_FILE,
            "-vf", f"fps=1/{PROCESS_EVERY_N_FRAMES}",
            str(temp_dir / "frame_%04d.jpg")
        ], check=True, capture_output=True)

        frames = sorted(temp_dir.glob("frame_*.jpg"))
        total = len(frames)
        if total == 0:
            log_func("No frames extracted.")
            return

        log_func(f"Analyzing {total} frames...")
        results = {}

        for i, fp in enumerate(frames):
            img = Image.open(fp).convert("RGB")
            res = model.predict(img, conf=0.5, verbose=False)[0]
            probs = res.probs
            class_id = probs.top1
            conf = probs.top1conf.item()
            class_name = res.names[class_id]

            proc_img = add_overlay(img.copy(), class_name, conf)
            proc_path = Path(FRAME_DIR) / f"{ts}_frame_{i+1:03d}_proc.jpg"
            proc_img.save(proc_path)

            results[class_name] = results.get(class_name, 0) + 1

            if i == total - 1:
                ctk_img = ctk.CTkImage(light_image=proc_img, dark_image=proc_img, size=PREVIEW_SIZE)
                preview_func(ctk_img)

        summary = "\n".join([
            f"{k}: {v}/{total} ({v/total:.1%})"
            for k, v in sorted(results.items(), key=lambda x: -x[1])
        ])
        log_func(f"DONE!\n{summary}")
        status_func("Complete", "green")

    except Exception as e:
        log_func(f"Error: {e}")
        status_func("Failed", "red")
    finally:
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
    x, y = img.width - w - 15, 15
    draw.rectangle([x-8, y-8, x+w+8, y+h+8], fill=(0,0,0,180))
    draw.text((x, y), text, font=font, fill=(0,255,0))
    return img


# ================================
# MAIN APP
# ================================
class IRAutoRecordApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("IR Auto-Record → AI Sort (video.h264)")
        self.geometry("1000x760")

        global app
        app = self

        self.model = None
        self.recording = False
        self.record_proc = None
        self.ctk_frame = None

        self.load_model()
        self.build_gui()

        if IR_AVAILABLE:
            self.after(100, self.monitor_ir_sensor)
        else:
            self.log("IR sensor not available. Use manual record.")

    # -----------------------------------------------------------------
    def build_gui(self):
        ctk.CTkLabel(self, text="Drop Waste → Auto-Record → AI Sort",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(pady=15)

        ctrl = ctk.CTkFrame(self)
        ctrl.pack(fill="x", padx=20, pady=5)

        self.btn_manual = ctk.CTkButton(ctrl, text="Manual Record", fg_color="red", width=140, command=self.start_record)
        self.btn_manual.pack(side="left", padx=5)

        self.lbl_ir = ctk.CTkLabel(ctrl, text="IR: Waiting...", text_color="gray")
        self.lbl_ir.pack(side="left", padx=20)

        self.lbl_status = ctk.CTkLabel(ctrl, text="Ready", text_color="gray")
        self.lbl_status.pack(side="right", padx=10)

        self.lbl_video = ctk.CTkLabel(self, text="No result yet", width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1])
        self.lbl_video.pack(pady=10)

        self.lbl_result = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=28, weight="bold"), text_color="lime")
        self.lbl_result.pack(pady=5)

        log_frame = ctk.CTkFrame(self)
        log_frame.pack(fill="x", padx=20, pady=8)
        self.txt_log = ctk.CTkTextbox(log_frame, height=160, font=ctk.CTkFont(size=11))
        self.txt_log.pack(fill="x", padx=10, pady=5)
        self.txt_log.insert("0.0", "Drop waste → records video.h264 → AI analyzes!\n")
        self.txt_log.configure(state="disabled")

    # -----------------------------------------------------------------
    def load_model(self):
        try:
            self.model = YOLO(MODEL_PATH)
            self.log("YOLO model loaded.")
        except Exception as e:
            self.log(f"Model load failed: {e}")

    def log(self, txt):
        def _():
            self.txt_log.configure(state="normal")
            ts = datetime.now().strftime("%H:%M:%S")
            self.txt_log.insert("end", f"[{ts}] {txt}\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        self.after(0, _)

    def set_status(self, txt, col="gray"):
        self.after(0, lambda: self.lbl_status.configure(text=txt, text_color=col))

    def show_preview(self, ctk_img):
        self.lbl_video.configure(image=ctk_img, text="")
        self.ctk_frame = ctk_img

    # -----------------------------------------------------------------
    def monitor_ir_sensor(self):
        if not IR_AVAILABLE:
            self.after(1000, self.monitor_ir_sensor)
            return

        if GPIO.input(IR_OBSTACLE_PIN) == 0 and not self.recording:
            self.lbl_ir.configure(text="IR: DETECTED!", text_color="red")
            self.log("Waste detected! Recording video.h264...")
            self.start_record()

        self.after(200, self.monitor_ir_sensor)

    # -----------------------------------------------------------------
    def start_record(self):
        if self.recording:
            return

        self.recording = True
        self.btn_manual.configure(state="disabled")
        self.set_status("Recording...", "red")
        self.log("Recording video.h264 (10s, no preview)...")

        self.record_proc = subprocess.Popen(RECORD_CMD)

        self.after(RECORD_DURATION_MS + 1000, self.finish_record)

    def finish_record(self):
        if not self.recording:
            return

        if self.record_proc:
            self.record_proc.terminate()
            try: self.record_proc.wait(timeout=2)
            except: self.record_proc.kill()

        self.recording = False
        self.btn_manual.configure(state="normal")
        self.lbl_ir.configure(text="IR: Waiting...", text_color="gray")
        self.set_status("Processing...", "blue")
        self.log("Recording done. Analyzing video.h264...")

        # Auto-process
        threading.Thread(
            target=process_video,
            args=(self.model, self.log, self.set_status, self.show_preview),
            daemon=True
        ).start()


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
        if IR_AVAILABLE:
            GPIO.cleanup()