import cv2
import easyocr
import re
import numpy as np
from picamera2 import Picamera2
from fastapi import FastAPI, Query, HTTPException, WebSocket
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
import logging
from logging.handlers import RotatingFileHandler
import asyncio
from datetime import datetime, timedelta
import sqlite3
import os
from pathlib import Path
import psutil
from threading import Lock
import subprocess
import time
import traceback
import RPi.GPIO as GPIO
from RPLCD.i2c import CharLCD
import smbus2
from ultralytics import YOLO

# --- Configuration ---
class Settings:
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    JPEG_QUALITY: int = 60
    FRAME_SKIP: int = 10  # Process every 10th frame for OCR
    PLATE_REGEX: str = r'^[A-Z]{2,3}[0-9]{2,4}[A-Z]{0,2}$|^[A-Z]{1,2}[0-9]{2,6}$'  # South African plates
    ROI_TOP: float = 0.25
    ROI_BOTTOM: float = 0.75
    ROI_LEFT: float = 0.25
    ROI_RIGHT: float = 0.75
    ALERT_LOG: str = "plate_alerts.log"
    DB_PATH: str = "plate_events.db"
    RECORDINGS_DIR: str = "plate_recordings"
    VIDEO_DURATION_SECONDS: int = 15
    VIDEO_FPS: int = 15
    COOLDOWN_SECONDS: int = 30
    MIN_DISK_SPACE_MB: int = 100
    CAMERA_RETRIES: int = 5
    CAMERA_RETRY_DELAY: float = 2.0
    CAMERA_DEVICE_NODES: list = ['/dev/video0', '/dev/video1', '/dev/media0', '/dev/media1', '/dev/media2']
    EXIT_THRESHOLD_SECONDS: int = 60
    COST_PER_MINUTE_RWF: float = 3.0
    TOTAL_PARKING_SLOTS: int = 4
    SENSOR_CHECK_INTERVAL: float = 1.0
    DISTANCE_THRESHOLD_CM: float = 5.0
    SERVO_ENTRANCE_PIN: int = 18
    SERVO_EXIT_PIN: int = 23
    SERVO_OPEN_ANGLE: int = 90
    SERVO_CLOSE_ANGLE: int = 0
    SERVO_PULSE_FREQ: float = 50
    SERVO_OPEN_DURATION: float = 3.0
    LCD_I2C_ADDRESS: int = 0x27
    LCD_I2C_BUS: int = 1
    LCD_ROWS: int = 2
    LCD_COLS: int = 16
    YOLO_CONFIDENCE_THRESHOLD: float = 0.6
    YOLO_MODEL_PATH: str = 'yolov8s.pt'
    PLATE_ASPECT_RATIO_MIN: float = 2.0
    PLATE_ASPECT_RATIO_MAX: float = 6.0
    OCR_CONFIDENCE_THRESHOLD: float = 0.6
    FRAME_AVERAGING_WINDOW: int = 3

settings = Settings()

# Define SENSOR_PINS
SENSOR_PINS = {
    "Slot 1": {"TRIG": 17, "ECHO": 27},
    "Slot 2": {"TRIG": 22, "ECHO": 23},
    "Slot 3": {"TRIG": 24, "ECHO": 25},
    "Slot 4": {"TRIG": 5, "ECHO": 6}
}

# --- Logging ---
handler = RotatingFileHandler("parking_system.log", maxBytes=5*1024*1024, backupCount=3)
logging.basicConfig(handlers=[handler], level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- FastAPI ---
app = FastAPI()

# --- Global State ---
streaming: bool = True
frame_count: int = 0
alerts: list[str] = []
last_record_time: dict[str, float] = {}
is_recording: bool = False
video_writer: cv2.VideoWriter | None = None
record_start_time: float = 0.0
picam2: Picamera2 | None = None
usb_camera: cv2.VideoCapture | None = None
camera_type: str | None = None
alerts_lock = Lock()
camera_lock = asyncio.Lock()
slot_status: dict = {slot: False for slot in SENSOR_PINS.keys()}
lcd: CharLCD | None = None
entrance_pwm = None
exit_pwm = None
yolo_model: YOLO | None = None
detection_history: list = []

# --- GPIO Setup ---
def release_gpio_resources():
    try:
        GPIO.cleanup()
        logger.info("GPIO resources cleaned up")
    except Exception as e:
        logger.error(f"Failed to clean up GPIO resources: {e}\n{traceback.format_exc()}")

def init_gpio():
    global entrance_pwm, exit_pwm
    release_gpio_resources()
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(settings.SERVO_ENTRANCE_PIN, GPIO.OUT)
        GPIO.setup(settings.SERVO_EXIT_PIN, GPIO.OUT)
        entrance_pwm = GPIO.PWM(settings.SERVO_ENTRANCE_PIN, settings.SERVO_PULSE_FREQ)
        exit_pwm = GPIO.PWM(settings.SERVO_EXIT_PIN, settings.SERVO_PULSE_FREQ)
        entrance_pwm.start(0)
        exit_pwm.start(0)
        for slot_name, pins in SENSOR_PINS.items():
            GPIO.setup(pins["TRIG"], GPIO.OUT)
            GPIO.setup(pins["ECHO"], GPIO.IN)
            GPIO.output(pins["TRIG"], False)
        time.sleep(2)
        logger.info("GPIO initialized successfully")
    except Exception as e:
        logger.error(f"GPIO initialization failed: {e}\n{traceback.format_exc()}")
        raise

# --- LCD Initialization ---
def init_lcd():
    global lcd
    try:
        address = settings.LCD_I2C_ADDRESS
        lcd = CharLCD(
            i2c_expander='PCF8574',
            address=address,
            port=settings.LCD_I2C_BUS,
            cols=settings.LCD_COLS,
            rows=settings.LCD_ROWS,
            dotsize=8,
            auto_linebreaks=True,
            backlight_enabled=True
        )
        lcd.clear()
        lcd.write_string("Initializing...")
        time.sleep(2)
        lcd.clear()
        logger.info("LCD initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize LCD: {e}\n{traceback.format_exc()}")
        lcd = None

# --- LCD Update Function ---
def update_lcd(plate_text: str | None = None, cost: float | None = None):
    if not lcd:
        return
    try:
        available_slots = sum(1 for occupied in slot_status.values() if not occupied)
        line1 = (plate_text[:8] + f" Slots: {available_slots}") if plate_text else f"No Plate Slots: {available_slots}"
        line2 = f"Pay: {cost:.2f} RWF" if cost is not None else "Welcome"
        lcd.clear()
        lcd.cursor_pos = (0, 0)
        lcd.write_string(line1.ljust(settings.LCD_COLS))
        lcd.cursor_pos = (1, 0)
        lcd.write_string(line2.ljust(settings.LCD_COLS))
        logger.info(f"LCD updated: Line1='{line1}', Line2='{line2}'")
    except Exception as e:
        logger.error(f"Failed to update LCD: {e}\n{traceback.format_exc()}")

# --- Servo Control Functions ---
def set_servo_angle(pwm, angle):
    duty_cycle = angle / 18.0 + 2
    pwm.ChangeDutyCycle(duty_cycle)
    time.sleep(0.5)
    pwm.ChangeDutyCycle(0)

def open_gate(pwm, gate_name):
    logger.info(f"Opening {gate_name} gate")
    set_servo_angle(pwm, settings.SERVO_OPEN_ANGLE)

def close_gate(pwm, gate_name):
    logger.info(f"Closing {gate_name} gate")
    set_servo_angle(pwm, settings.SERVO_CLOSE_ANGLE)

async def activate_gate(gate_type: str):
    pwm = entrance_pwm if gate_type == "entrance" else exit_pwm
    open_gate(pwm, gate_type)
    if lcd:
        lcd.clear()
        lcd.write_string(f"{gate_type.capitalize()} Gate")
        lcd.cursor_pos = (1, 0)
        lcd.write_string("Opened")
    await asyncio.sleep(settings.SERVO_OPEN_DURATION)
    close_gate(pwm, gate_type)
    with alerts_lock:
        alert_entry = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {gate_type.capitalize()} gate activated"
        alerts.append(alert_entry)
        try:
            with open(settings.ALERT_LOG, "a") as f:
                f.write(alert_entry + "\n")
        except Exception as e:
            logger.error(f"Failed to write gate activation to alert log: {e}")
    update_lcd()

# --- Ultrasonic Sensor Functions ---
def get_distance(TRIG_PIN, ECHO_PIN, samples=3):
    distances = []
    for _ in range(samples):
        try:
            GPIO.output(TRIG_PIN, True)
            time.sleep(0.00001)
            GPIO.output(TRIG_PIN, False)
            start_time = time.time()
            timeout = start_time + 0.02
            while GPIO.input(ECHO_PIN) == 0 and time.time() < timeout:
                start_time = time.time()
            while GPIO.input(ECHO_PIN) == 1 and time.time() < timeout:
                stop_time = time.time()
            time_elapsed = stop_time - start_time
            distance = (time_elapsed * 34300) / 2
            if 2 < distance < 400:
                distances.append(distance)
            time.sleep(0.05)
        except Exception as e:
            logger.error(f"Error reading sensor on TRIG {TRIG_PIN}, ECHO {ECHO_PIN}: {e}")
    return np.median(distances) if distances else None

async def monitor_sensors():
    global slot_status
    while True:
        try:
            for slot_name, pins in SENSOR_PINS.items():
                dist = get_distance(pins["TRIG"], pins["ECHO"])
                slot_status[slot_name] = dist is not None and dist < settings.DISTANCE_THRESHOLD_CM
                logger.info(f"{slot_name}: {'OCCUPIED' if slot_status[slot_name] else 'FREE'} (Distance: {dist:.2f if dist else 'N/A'} cm)")
            update_lcd()
        except Exception as e:
            logger.error(f"Error in sensor monitoring: {e}\n{traceback.format_exc()}")
        await asyncio.sleep(settings.SENSOR_CHECK_INTERVAL)

# --- Database Initialization ---
def init_db():
    try:
        with sqlite3.connect(settings.DB_PATH, timeout=5) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS plates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_text TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT,
                    duration_minutes REAL,
                    cost_rwf REAL,
                    video_path TEXT,
                    slot TEXT
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_plate_text ON plates (plate_text)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entry_time ON plates (entry_time)")
            conn.commit()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}\n{traceback.format_exc()}")
        raise

try:
    init_db()
except Exception as e:
    logger.critical(f"Database initialization failed: {e}. Exiting application.")
    exit(1)

# --- Camera Initialization ---
def is_camera_available(device):
    return os.path.exists(device) and os.access(device, os.R_OK | os.W_OK)

def release_camera_resources():
    try:
        for device in settings.CAMERA_DEVICE_NODES:
            if is_camera_available(device):
                result = subprocess.run(['lsof', '-t', device], capture_output=True, text=True)
                if result.stdout:
                    for pid in result.stdout.strip().split():
                        subprocess.run(['kill', pid])
                        logger.info(f"Terminated process {pid} using {device}")
        subprocess.run(['pkill', '-f', 'libcamera'])
        subprocess.run(['modprobe', '-r', 'v4l2loopback'])
        subprocess.run(['modprobe', 'v4l2loopback'])
        subprocess.run(['modprobe', '-r', 'imx500'])
        subprocess.run(['modprobe', 'imx500'])
        logger.info("Camera resources released")
    except Exception as e:
        logger.error(f"Failed to release camera resources: {e}\n{traceback.format_exc()}")

def init_camera():
    global picam2, usb_camera, camera_type
    release_camera_resources()
    for attempt in range(settings.CAMERA_RETRIES):
        if any(is_camera_available(device) for device in settings.CAMERA_DEVICE_NODES):
            try:
                picam2 = Picamera2()
                picam2.configure(picam2.create_preview_configuration(main={"format": "YUV420", "size": (settings.FRAME_WIDTH, settings.FRAME_HEIGHT)}))
                picam2.start()
                camera_type = "picamera2"
                logger.info("Picamera2 initialized (IMX500)")
                return
            except Exception as e:
                logger.error(f"Picamera2 initialization attempt {attempt + 1}/{settings.CAMERA_RETRIES} failed: {e}\n{traceback.format_exc()}")
                if picam2:
                    picam2.close()
                    picam2 = None
                time.sleep(settings.CAMERA_RETRY_DELAY)
    logger.warning("Picamera2 failed, attempting USB camera")
    for index in range(3):
        try:
            usb_camera = cv2.VideoCapture(index, cv2.CAP_V4L2)
            if usb_camera.isOpened():
                usb_camera.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
                usb_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)
                usb_camera.set(cv2.CAP_PROP_FPS, settings.VIDEO_FPS)
                camera_type = "usb"
                logger.info(f"USB camera initialized on /dev/video{index}")
                return
        except Exception as e:
            logger.error(f"USB camera initialization attempt {index} failed: {e}\n{traceback.format_exc()}")
    raise RuntimeError("No camera found after retries")

try:
    init_camera()
except RuntimeError as e:
    logger.critical(f"Camera initialization failed: {e}\n{traceback.format_exc()}. Exiting application.")
    exit(1)

# --- YOLO and EasyOCR Initialization ---
reader: easyocr.Reader | None = None
try:
    reader = easyocr.Reader(['en'], gpu=False)
    logger.info("EasyOCR initialized")
except Exception as e:
    logger.error(f"Failed to initialize EasyOCR: {e}\n{traceback.format_exc()}")

try:
    yolo_model = YOLO(settings.YOLO_MODEL_PATH)
    logger.info(f"YOLOv8 model loaded: {settings.YOLO_MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to initialize YOLOv8 model: {e}\n{traceback.format_exc()}")
    yolo_model = None

# --- Advanced Preprocessing ---
def preprocess_for_detection(roi):
    try:
        # Convert to grayscale if YUV420
        if len(roi.shape) == 2 or roi.shape[2] == 1:
            gray = roi
        else:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Bilateral filter
        denoised = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)
        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        # Sharpening
        sharpening_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(morph, -1, sharpening_kernel)
        # Convert back to BGR for YOLO
        enhanced_roi = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        return enhanced_roi, binary
    except Exception as e:
        logger.error(f"Preprocessing error: {e}\n{traceback.format_exc()}")
        return roi, None

def correct_perspective(roi, bbox):
    try:
        # Convert ROI to grayscale for contour detection
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return roi
        # Find largest contour within bounding box
        x_min, y_min, x_max, y_max = bbox
        valid_contours = [cnt for cnt in contours if cv2.boundingRect(cnt)[2] * cv2.boundingRect(cnt)[3] > 100]
        if not valid_contours:
            return roi
        largest_contour = max(valid_contours, key=cv2.contourArea)
        # Approximate quadrilateral
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        if len(approx) != 4:
            return roi
        # Order points: top-left, top-right, bottom-right, bottom-left
        pts = approx.reshape(4, 2).astype(np.float32)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # Top-left
        rect[2] = pts[np.argmax(s)]  # Bottom-right
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # Top-right
        rect[3] = pts[np.argmax(diff)]  # Bottom-left
        # Compute perspective transform
        width = max(int(np.linalg.norm(rect[0] - rect[1])), int(np.linalg.norm(rect[2] - rect[3])))
        height = max(int(np.linalg.norm(rect[0] - rect[3])), int(np.linalg.norm(rect[1] - rect[2])))
        dst_pts = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        M = cv2.getPerspectiveTransform(rect, dst_pts)
        corrected = cv2.warpPerspective(roi, M, (width, height), flags=cv2.INTER_LINEAR)
        return corrected
    except Exception as e:
        logger.error(f"Perspective correction error: {e}\n{traceback.format_exc()}")
        return roi

# --- Detection Averaging ---
def average_detections(history):
    if len(history) < settings.FRAME_AVERAGING_WINDOW:
        return None
    from collections import Counter
    texts = [det[0] for det in history]
    confs = [det[1] for det in history]
    most_common = Counter(texts).most_common(1)
    if most_common and most_common[0][1] >= (settings.FRAME_AVERAGING_WINDOW // 2):
        text, count = most_common[0]
        avg_conf = np.mean([conf for t, conf, _ in history if t == text])
        if avg_conf >= settings.OCR_CONFIDENCE_THRESHOLD:
            for t, conf, bbox in reversed(history):
                if t == text:
                    return text, avg_conf, bbox
    return None

# --- Alert & Recording Functions ---
def execute_with_retry(cursor, query, params, retries=3, delay=0.5):
    for attempt in range(retries):
        try:
            cursor.execute(query, params)
            return
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e) and attempt < retries - 1:
                time.sleep(delay)
            else:
                raise

def get_available_slot():
    for slot_name, occupied in slot_status.items():
        if not occupied:
            return slot_name
    return None

def log_entry_exit(plate_text: str, current_time: datetime, video_path: str | None = None):
    with alerts_lock:
        current_loop_time = asyncio.get_event_loop().time()
        timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(settings.DB_PATH, timeout=5) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, entry_time, slot FROM plates WHERE plate_text = ? AND exit_time IS NULL ORDER BY entry_time DESC LIMIT 1",
                    (plate_text,)
                )
                result = cursor.fetchone()
                if result and (current_time - datetime.fromisoformat(result[1])).total_seconds() > settings.EXIT_THRESHOLD_SECONDS:
                    duration = (current_time - datetime.fromisoformat(result[1])).total_seconds() / 60.0
                    cost = duration * settings.COST_PER_MINUTE_RWF
                    execute_with_retry(
                        cursor,
                        "UPDATE plates SET exit_time = ?, duration_minutes = ?, cost_rwf = ?, video_path = ? WHERE id = ?",
                        (timestamp_str, round(duration, 2), round(cost, 2), video_path, result[0])
                    )
                    alert_entry = f"[{timestamp_str}] Exit: {plate_text}, Duration: {round(duration, 2)} min, Cost: {round(cost, 2)} RWF"
                    update_lcd(plate_text, cost)
                    asyncio.create_task(activate_gate("exit"))
                else:
                    slot = get_available_slot()
                    execute_with_retry(
                        cursor,
                        "INSERT INTO plates (plate_text, entry_time, video_path, slot) VALUES (?, ?, ?, ?)",
                        (plate_text, timestamp_str, video_path, slot)
                    )
                    alert_entry = f"[{timestamp_str}] Entry: {plate_text}" + (f", Slot: {slot}" if slot else ", No Slot Available")
                    update_lcd(plate_text)
                    if slot:
                        asyncio.create_task(activate_gate("entrance"))
                conn.commit()
                alerts.append(alert_entry)
                try:
                    with open(settings.ALERT_LOG, "a") as f:
                        f.write(alert_entry + "\n")
                except Exception as e:
                    logger.error(f"Failed to write to alert log: {e}")
                logger.warning(alert_entry)
                last_record_time[plate_text] = current_loop_time
        except Exception as e:
            logger.error(f"Failed to log entry/exit: {e}\n{traceback.format_exc()}")

def start_recording() -> str | None:
    global video_writer, record_start_time, is_recording
    disk = psutil.disk_usage(settings.RECORDINGS_DIR)
    if disk.free / (1024 * 1024) < settings.MIN_DISK_SPACE_MB:
        logger.error("Insufficient disk space for recording")
        return None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_filename = f"plate_{timestamp}.mp4"
    video_path = os.path.join(settings.RECORDINGS_DIR, video_filename)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    try:
        video_writer = cv2.VideoWriter(video_path, fourcc, settings.VIDEO_FPS, (settings.FRAME_WIDTH, settings.FRAME_HEIGHT))
        if not video_writer.isOpened():
            raise IOError("VideoWriter could not be opened")
        record_start_time = asyncio.get_event_loop().time()
        is_recording = True
        logger.info(f"Recording started: {video_path}")
        return video_filename
    except Exception as e:
        logger.error(f"Failed to start recording: {e}\n{traceback.format_exc()}")
        is_recording = False
        if video_writer:
            video_writer.release()
            video_writer = None
        return None

def stop_recording():
    global video_writer, is_recording
    if video_writer and is_recording:
        try:
            video_writer.release()
            logger.info("Recording stopped")
        except Exception as e:
            logger.error(f"Failed to stop recording: {e}\n{traceback.format_exc()}")
        finally:
            video_writer = None
            is_recording = False
    update_lcd()

# --- Frame Processing ---
async def generate_frames():
    global frame_count, is_recording, last_record_time, video_writer, record_start_time, detection_history
    prev_frame = None
    while True:
        if not streaming:
            await asyncio.sleep(0.1)
            continue
        async with camera_lock:
            frame = None
            if camera_type == "picamera2" and picam2:
                try:
                    frame = picam2.capture_array("main")
                    frame = cv2.cvtColor(frame, cv2.COLOR_YUV420p2BGR)
                except Exception as e:
                    logger.error(f"Failed to capture frame from Picamera2: {e}\n{traceback.format_exc()}")
                    if picam2:
                        picam2.close()
                        picam2 = None
                    try:
                        init_camera()
                    except RuntimeError:
                        await asyncio.sleep(5)
                        continue
            elif camera_type == "usb" and usb_camera:
                try:
                    success, frame = usb_camera.read()
                    if not success:
                        raise RuntimeError("Failed to read frame from USB camera")
                except Exception as e:
                    logger.error(f"Failed to capture frame from USB camera: {e}\n{traceback.format_exc()}")
                    if usb_camera:
                        usb_camera.release()
                        usb_camera = None
                    try:
                        init_camera()
                    except RuntimeError:
                        await asyncio.sleep(5)
                        continue
            else:
                try:
                    init_camera()
                except RuntimeError:
                    await asyncio.sleep(5)
                    continue
        if frame is None:
            await asyncio.sleep(0.1)
            continue
        frame_count += 1
        current_loop_time = asyncio.get_event_loop().time()
        current_time = datetime.now()
        if is_recording and video_writer:
            video_writer.write(frame)
            if current_loop_time - record_start_time > settings.VIDEO_DURATION_SECONDS:
                stop_recording()
        annotated_frame = frame.copy()
        process_ocr = frame_count % settings.FRAME_SKIP == 0
        if prev_frame is not None and not process_ocr:
            if detect_motion(prev_frame, frame):
                process_ocr = True
        prev_frame = frame.copy()
        if not process_ocr:
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            await asyncio.sleep(0.01)
            continue
        h, w = frame.shape[:2]
        roi = frame[int(h * settings.ROI_TOP):int(h * settings.ROI_BOTTOM), 
                    int(w * settings.ROI_LEFT):int(w * settings.ROI_RIGHT)]
        plate_detected = False
        if yolo_model and reader:
            try:
                enhanced_roi, binary_roi = preprocess_for_detection(roi)
                results = yolo_model(enhanced_roi, conf=settings.YOLO_CONFIDENCE_THRESHOLD, device='cpu', iou=0.4)
                current_detections = []
                for result in results:
                    for box in result.boxes:
                        if int(box.cls) == 0:
                            x_min, y_min, x_max, y_max = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            aspect_ratio = (x_max - x_min) / (y_max - y_min)
                            if settings.PLATE_ASPECT_RATIO_MIN <= aspect_ratio <= settings.PLATE_ASPECT_RATIO_MAX:
                                plate_crop = roi[y_min:y_max, x_min:x_max]
                                if plate_crop.size == 0:
                                    continue
                                corrected_crop = correct_perspective(plate_crop, (x_min, y_min, x_max, y_max))
                                ocr_results = reader.readtext(corrected_crop)
                                for (_, text, ocr_prob) in ocr_results:
                                    if ocr_prob < settings.OCR_CONFIDENCE_THRESHOLD:
                                        continue
                                    cleaned_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                                    if 5 <= len(cleaned_text) <= 10 and re.match(settings.PLATE_REGEX, cleaned_text):
                                        current_detections.append((cleaned_text, ocr_prob, (x_min, y_min, x_max, y_max)))
                                        x_min_adj = x_min + int(w * settings.ROI_LEFT)
                                        y_min_adj = y_min + int(h * settings.ROI_TOP)
                                        x_max_adj = x_max + int(w * settings.ROI_LEFT)
                                        y_max_adj = y_max + int(h * settings.ROI_TOP)
                                        cv2.rectangle(annotated_frame, (x_min_adj, y_min_adj), (x_max_adj, y_max_adj), (0, 255, 0), 2)
                                        cv2.putText(annotated_frame, f"{cleaned_text} ({ocr_prob:.2f})", (x_min_adj, y_min_adj - 10),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                detection_history.extend(current_detections)
                if len(detection_history) > settings.FRAME_AVERAGING_WINDOW:
                    detection_history = detection_history[-settings.FRAME_AVERAGING_WINDOW:]
                averaged = average_detections(detection_history)
                if averaged:
                    plate_text, avg_conf, bbox = averaged
                    plate_detected = True
                    if plate_text not in last_record_time or (current_loop_time - last_record_time.get(plate_text, 0)) > settings.COOLDOWN_SECONDS:
                        video_fn = start_recording()
                        log_entry_exit(plate_text, current_time, video_fn)
                    logger.info(f"Averaged detection: {plate_text} (conf: {avg_conf:.2f})")
                    x_min, y_min, x_max, y_max = bbox
                    x_min_adj = x_min + int(w * settings.ROI_LEFT)
                    y_min_adj = y_min + int(h * settings.ROI_TOP)
                    x_max_adj = x_max + int(w * settings.ROI_LEFT)
                    y_max_adj = y_max + int(h * settings.ROI_TOP)
                    cv2.rectangle(annotated_frame, (x_min_adj, y_min_adj), (x_max_adj, y_max_adj), (0, 255, 255), 2)
                    cv2.putText(annotated_frame, f"Avg: {plate_text} ({avg_conf:.2f})", (x_min_adj, y_min_adj - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            except Exception as e:
                logger.error(f"YOLO/OCR error: {e}\n{traceback.format_exc()}")
        if not plate_detected and reader:
            try:
                enhanced_roi, binary_roi = preprocess_for_detection(roi)
                results = reader.readtext(enhanced_roi)
                for (bbox, text, prob) in results:
                    if prob < settings.OCR_CONFIDENCE_THRESHOLD:
                        continue
                    cleaned_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                    if 5 <= len(cleaned_text) <= 10 and re.match(settings.PLATE_REGEX, cleaned_text):
                        plate_detected = True
                        if cleaned_text not in last_record_time or (current_loop_time - last_record_time.get(cleaned_text, 0)) > settings.COOLDOWN_SECONDS:
                            video_fn = start_recording()
                            log_entry_exit(cleaned_text, current_time, video_fn)
                        (top_left, top_right, bottom_right, bottom_left) = bbox
                        top_left = [top_left[0] + w * settings.ROI_LEFT, top_left[1] + h * settings.ROI_TOP]
                        top_right = [top_right[0] + w * settings.ROI_LEFT, top_right[1] + h * settings.ROI_TOP]
                        bottom_right = [bottom_right[0] + w * settings.ROI_LEFT, bottom_right[1] + h * settings.ROI_TOP]
                        bottom_left = [bottom_left[0] + w * settings.ROI_LEFT, bottom_left[1] + h * settings.ROI_TOP]
                        pts = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)
                        pts = pts.reshape((-1, 1, 2))
                        cv2.polylines(annotated_frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                        cv2.putText(annotated_frame, cleaned_text, (int(top_left[0]), int(top_left[1]) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            except Exception as e:
                logger.error(f"OCR error: {e}\n{traceback.format_exc()}")
        if not plate_detected:
            detection_history = []
            update_lcd()
        with alerts_lock:
            for i, alert in enumerate(alerts[-2:]):
                cv2.putText(annotated_frame, alert, (5, 15 + i * 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
        if is_recording:
            cv2.circle(annotated_frame, (settings.FRAME_WIDTH - 20, 20), 10, (0, 0, 255), -1)
            cv2.putText(annotated_frame, "REC", (settings.FRAME_WIDTH - 45, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        await asyncio.sleep(0.01)

def detect_motion(prev_frame, curr_frame, threshold=5000):
    try:
        diff = cv2.absdiff(prev_frame, curr_frame)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        return cv2.countNonZero(thresh) > threshold
    except Exception as e:
        logger.error(f"Motion detection error: {e}\n{traceback.format_exc()}")
        return False

# --- FastAPI Endpoints ---
@app.get("/")
async def index():
    return HTMLResponse("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Parking Plate Scanner</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { background-color: #121212; font-family: monospace; color: #e0e0e0; margin: 0; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; display: grid; gap: 20px; grid-template-columns: 1fr; }
        @media (min-width: 1024px) { .container { grid-template-columns: 2fr 1fr; } }
        h1, h2 { color: #00ff00; }
        .card { background-color: #1e1e1e; border: 1px solid #333; border-radius: 8px; padding: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3); }
        .rec-indicator { position: absolute; top: 15px; right: 15px; width: 25px; height: 25px; background-color: #ff4444; border-radius: 50%; animation: rec-blink 1s infinite alternate; display: none; }
        @keyframes rec-blink { 0% { opacity: 1; } 100% { opacity: 0.4; } }
        .alert-item { padding: 8px; margin-bottom: 5px; border-radius: 4px; background-color: rgba(255, 68, 68, 0.1); border: 1px solid #ff4444; color: #ff4444; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid #333; }
        th { background-color: #2a2a2a; color: #00b7eb; }
        .btn { padding: 8px 16px; border-radius: 4px; font-weight: bold; }
        .btn-green { background-color: #15803d; color: white; }
        .btn-green:hover { background-color: #16a34a; }
        .btn-red { background-color: #b91c1c; color: white; }
        .btn-red:hover { background-color: #dc2626; }
        .btn-blue { background-color: #1e40af; color: white; }
        .btn-blue:hover { background-color: #1d4ed8; }
        #parkingChart { max-height: 200px; }
        .slot-status { margin-bottom: 8px; padding: 8px; border-radius: 4px; }
        .slot-occupied { background-color: rgba(255, 68, 68, 0.1); border: 1px solid #ff4444; color: #ff4444; }
        .slot-free { background-color: rgba(52, 211, 153, 0.1); border: 1px solid #34d399; color: #34d399; }
    </style>
</head>
<body>
    <div class="container">
        <header class="col-span-full mb-6">
            <h1 class="text-4xl font-bold text-center">Parking Plate Scanner</h1>
        </header>
        <div>
            <section class="mb-6 card">
                <h2 class="text-2xl mb-3">Live Feed</h2>
                <div class="relative rounded-lg overflow-hidden">
                    <img id="videoFeed" src="/video" class="w-full h-auto rounded-lg" alt="Live Stream">
                    <div id="recIndicator" class="rec-indicator"></div>
                </div>
                <div class="mt-4 flex space-x-4">
                    <button id="toggleStream" class="btn btn-green">Stop Stream</button>
                    <button id="clearAlerts" class="btn btn-red">Clear Alerts</button>
                </div>
            </section>
        </div>
        <div class="flex flex-col">
            <section class="mb-6 card">
                <h2 class="text-2xl mb-3">Gate Controls</h2>
                <div class="mt-4 flex space-x-4">
                    <button id="openEntrance" class="btn btn-blue">Open Entrance Gate</button>
                    <button id="openExit" class="btn btn-blue">Open Exit Gate</button>
                </div>
            </section>
            <section class="mb-6 card">
                <h2 class="text-2xl mb-3">Parking Status</h2>
                <div id="parkingStatus" class="text-lg mb-4"></div>
                <div id="slotStatus"></div>
                <canvas id="parkingChart" class="mt-4"></canvas>
            </section>
            <section class="mb-6 card flex-grow">
                <h2 class="text-2xl mb-3">Recent Events</h2>
                <div id="alerts" class="bg-black p-3 rounded-lg max-h-48 overflow-y-auto text-sm">
                    <p class="text-gray-500">No recent events.</p>
                </div>
            </section>
            <section class="card flex-grow">
                <h2 class="text-2xl mb-3">Parking Log</h2>
                <div class="mb-4">
                    <label for="timeFilter" class="text-sm text-gray-400">Filter Since:</label>
                    <input id="timeFilter" type="datetime-local" class="bg-gray-800 border border-gray-600 text-gray-100 rounded p-2">
                </div>
                <div class="overflow-x-auto rounded-lg">
                    <table>
                        <thead>
                            <tr>
                                <th>Plate</th>
                                <th>Entry Time</th>
                                <th>Exit Time</th>
                                <th>Duration (min)</th>
                                <th>Cost (RWF)</th>
                                <th>Slot</th>
                                <th>Video</th>
                            </tr>
                        </thead>
                        <tbody id="plate-table">
                            <tr><td colspan="7" class="text-center text-gray-500 p-4">Loading records...</td></tr>
                        </tbody>
                    </table>
                </div>
            </section>
        </div>
    </div>
    <script>
        let isStreaming = true;
        let parkingChart = null;
        async function fetchAlerts() {
            try {
                const response = await fetch('/alerts');
                if (!response.ok) throw new Error('Failed to fetch alerts');
                const alerts = await response.json();
                const alertsContainer = document.getElementById('alerts');
                alertsContainer.innerHTML = '';
                if (alerts.length === 0) {
                    alertsContainer.innerHTML = '<p class="text-gray-500">No recent events.</p>';
                } else {
                    alerts.forEach(alert => {
                        const alertDiv = document.createElement('div');
                        alertDiv.className = 'alert-item';
                        alertDiv.textContent = alert;
                        alertsContainer.prepend(alertDiv);
                        alertsContainer.scrollTop = 0;
                    });
                }
            } catch (error) {
                console.error('Error fetching alerts:', error);
            }
        }
        async function fetchPlates() {
            try {
                const timeFilter = document.getElementById('timeFilter').value;
                const url = `/plates?since=${encodeURIComponent(timeFilter)}`;
                const response = await fetch(url);
                if (!response.ok) throw new Error('Failed to fetch plates');
                const plates = await response.json();
                const table = document.getElementById('plate-table');
                table.innerHTML = '';
                if (plates.length === 0) {
                    table.innerHTML = '<tr><td colspan="7" class="text-center text-gray-500 p-4">No records found.</td></tr>';
                } else {
                    plates.forEach(plate => {
                        const row = document.createElement('tr');
                        const videoLink = plate.video_path ? `<a href="/video/${plate.video_path}" download class="text-blue-400 hover:underline">Download</a>` : 'N/A';
                        const duration = plate.duration_minutes ? plate.duration_minutes.toFixed(2) : 'N/A';
                        const cost = plate.cost_rwf ? plate.cost_rwf.toFixed(2) : 'N/A';
                        row.innerHTML = `
                            <td>${plate.plate_text}</td>
                            <td>${plate.entry_time}</td>
                            <td>${plate.exit_time || 'N/A'}</td>
                            <td>${duration}</td>
                            <td>${cost}</td>
                            <td>${plate.slot || 'N/A'}</td>
                            <td>${videoLink}</td>
                        `;
                        table.appendChild(row);
                    });
                }
            } catch (error) {
                console.error('Error fetching plates:', error);
            }
        }
        async function fetchStatus() {
            try {
                const response = await fetch('/status');
                if (!response.ok) throw new Error('Failed to fetch status');
                const status = await response.json();
                document.getElementById('recIndicator').style.display = status.is_recording ? 'block' : 'none';
            } catch (error) {
                console.error('Error fetching status:', error);
            }
        }
        async function fetchParkingStatus() {
            try {
                const response = await fetch('/parking_status');
                if (!response.ok) throw new Error('Failed to fetch parking status');
                const status = await response.json();
                const statusDiv = document.getElementById('parkingStatus');
                statusDiv.textContent = `Status: ${status.status} (${status.current_vehicles}/${status.total_slots} slots occupied)`;
                statusDiv.className = status.is_full ? 'text-red-400' : 'text-green-400';
                const slotStatusDiv = document.getElementById('slotStatus');
                slotStatusDiv.innerHTML = '';
                Object.entries(status.slot_status).forEach(([slot, occupied]) => {
                    const slotDiv = document.createElement('div');
                    slotDiv.className = `slot-status ${occupied ? 'slot-occupied' : 'slot-free'}`;
                    slotDiv.textContent = `${slot}: ${occupied ? 'OCCUPIED' : 'FREE'}`;
                    slotStatusDiv.appendChild(slotDiv);
                });
                updateParkingChart(status.current_vehicles, status.total_slots);
            } catch (error) {
                console.error('Error fetching parking status:', error);
            }
        }
        function updateParkingChart(occupied, total) {
            const ctx = document.getElementById('parkingChart').getContext('2d');
            if (parkingChart) {
                parkingChart.data.datasets[0].data = [occupied, total - occupied];
                parkingChart.update();
            } else {
                parkingChart = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: ['Occupied Slots', 'Available Slots'],
                        datasets: [{
                            label: 'Parking Status',
                            data: [occupied, total - occupied],
                            backgroundColor: ['#ef4444', '#34d399'],
                            borderColor: ['#b91c1c', '#15803d'],
                            borderWidth: 1
                        }]
                    },
                    options: {
                        scales: {
                            y: { beginAtZero: true, title: { display: true, text: 'Number of Slots' } }
                        },
                        plugins: { legend: { display: false } }
                    }
                });
            }
        }
        document.getElementById('toggleStream').addEventListener('click', async () => {
            isStreaming = !isStreaming;
            document.getElementById('videoFeed').src = isStreaming ? '/video' : '';
            document.getElementById('toggleStream').textContent = isStreaming ? 'Stop Stream' : 'Start Stream';
            document.getElementById('toggleStream').classList.toggle('btn-red', isStreaming);
            document.getElementById('toggleStream').classList.toggle('btn-green', !isStreaming);
            try {
                const response = await fetch('/toggle_stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ streaming: isStreaming })
                });
                if (!response.ok) throw new Error('Failed to toggle stream');
            } catch (error) {
                console.error('Error toggling stream:', error);
            }
        });
        document.getElementById('clearAlerts').addEventListener('click', async () => {
            try {
                const response = await fetch('/clear_alerts', { method: 'POST' });
                if (!response.ok) throw new Error('Failed to clear alerts');
                document.getElementById('alerts').innerHTML = '<p class="text-gray-500">No recent events.</p>';
            } catch (error) {
                console.error('Error clearing alerts:', error);
            }
        });
        document.getElementById('openEntrance').addEventListener('click', async () => {
            try {
                const response = await fetch('/open_entrance', { method: 'POST' });
                if (!response.ok) throw new Error('Failed to open entrance gate');
                alert('Entrance gate opened');
            } catch (error) {
                console.error('Error opening entrance gate:', error);
            }
        });
        document.getElementById('openExit').addEventListener('click', async () => {
            try {
                const response = await fetch('/open_exit', { method: 'POST' });
                if (!response.ok) throw new Error('Failed to open exit gate');
                alert('Exit gate opened');
            } catch (error) {
                console.error('Error opening exit gate:', error);
            }
        });
        document.getElementById('timeFilter').addEventListener('change', fetchPlates);
        fetchAlerts();
        fetchPlates();
        fetchStatus();
        fetchParkingStatus();
        setInterval(fetchAlerts, 2000);
        setInterval(fetchPlates, 5000);
        setInterval(fetchStatus, 3000);
        setInterval(fetchParkingStatus, 5000);
    </script>
</body>
</html>
    """)

@app.get("/video")
async def video_feed():
    if not streaming:
        raise HTTPException(status_code=400, detail="Video streaming is disabled")
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/alerts")
async def get_alerts():
    with alerts_lock:
        return alerts[-100:]

@app.get("/plates")
async def get_plates(since: str = Query("")):
    try:
        query = "SELECT plate_text, entry_time, exit_time, duration_minutes, cost_rwf, video_path, slot FROM plates WHERE 1=1"
        params = []
        if since:
            try:
                dt_object = datetime.fromisoformat(since)
                query += " AND entry_time >= ?"
                params.append(dt_object.strftime("%Y-%m-%d %H:%M:%S"))
            except ValueError:
                logger.warning(f"Invalid 'since' timestamp: {since}")
        query += " ORDER BY entry_time DESC LIMIT 50"
        with sqlite3.connect(settings.DB_PATH, timeout=5) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            execute_with_retry(cursor, query, params)
            plates = [
                {
                    "plate_text": row["plate_text"],
                    "entry_time": row["entry_time"],
                    "exit_time": row["exit_time"],
                    "duration_minutes": row["duration_minutes"],
                    "cost_rwf": row["cost_rwf"],
                    "video_path": row["video_path"],
                    "slot": row["slot"]
                } for row in cursor.fetchall()
            ]
        return plates
    except Exception as e:
        logger.error(f"Failed to fetch plates: {e}\n{traceback.format_exc()}")
        return []

@app.get("/video/{video_path:path}")
async def serve_video(video_path: str):
    full_path = Path(settings.RECORDINGS_DIR) / video_path
    if not full_path.exists() or not full_path.is_file() or not full_path.resolve().starts_with(Path(settings.RECORDINGS_DIR).resolve()):
        logger.warning(f"Invalid or not found video path: {full_path}")
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(full_path, media_type="video/mp4")

@app.get("/status")
async def get_status():
    try:
        disk = psutil.disk_usage(settings.RECORDINGS_DIR)
        return {
            "is_recording": is_recording,
            "storage_left": round(disk.free / (1024 * 1024), 1),
            "camera_type": camera_type
        }
    except Exception as e:
        logger.error(f"Failed to get status: {e}\n{traceback.format_exc()}")
        return {"is_recording": is_recording, "storage_left": 0, "camera_type": camera_type}

@app.get("/parking_status")
async def get_parking_status():
    try:
        with sqlite3.connect(settings.DB_PATH, timeout=5) as conn:
            cursor = conn.cursor()
            execute_with_retry(cursor, "SELECT COUNT(*) FROM plates WHERE exit_time IS NULL", ())
            current_vehicles = cursor.fetchone()[0]
            total_slots = settings.TOTAL_PARKING_SLOTS
            is_full = current_vehicles >= total_slots or all(slot_status.values())
            return {
                "current_vehicles": current_vehicles,
                "total_slots": total_slots,
                "is_full": is_full,
                "status": "Full" if is_full else "Not Full",
                "slot_status": slot_status
            }
    except Exception as e:
        logger.error(f"Failed to check parking status: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Error checking parking status")

@app.post("/open_entrance")
async def open_entrance_gate():
    try:
        await activate_gate("entrance")
        return {"status": "Entrance gate opened"}
    except Exception as e:
        logger.error(f"Failed to open entrance gate: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Failed to open entrance gate")

@app.post("/open_exit")
async def open_exit_gate():
    try:
        await activate_gate("exit")
        return {"status": "Exit gate opened"}
    except Exception as e:
        logger.error(f"Failed to open exit gate: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Failed to open exit gate")

@app.post("/toggle_stream")
async def toggle_stream_endpoint(data: dict):
    global streaming
    new_streaming_state = data.get("streaming")
    if new_streaming_state is None:
        raise HTTPException(status_code=400, detail="Missing 'streaming' boolean")
    streaming = bool(new_streaming_state)
    logger.info(f"Streaming toggled to: {streaming}")
    return {"streaming": streaming}

@app.post("/clear_alerts")
async def clear_alerts_endpoint():
    global alerts
    with alerts_lock:
        alerts = []
    logger.info("In-memory alerts cleared")
    update_lcd()
    return {"status": "Alerts cleared"}

@app.on_event("startup")
async def startup_event():
    try:
        os.makedirs(settings.RECORDINGS_DIR, exist_ok=True)
        init_gpio()
        init_lcd()
        asyncio.create_task(monitor_sensors())
        close_gate(entrance_pwm, "entrance")
        close_gate(exit_pwm, "exit")
        update_lcd()
        logger.info("Application startup complete")
    except Exception as e:
        logger.error(f"Startup error: {e}\n{traceback.format_exc()}")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Application shutting down...")
    try:
        stop_recording()
        if picam2:
            picam2.close()
        if usb_camera:
            usb_camera.release()
        if entrance_pwm:
            entrance_pwm.stop()
        if exit_pwm:
            exit_pwm.stop()
        GPIO.cleanup()
        if lcd:
            lcd.clear()
            lcd.close(clear=True)
        logger.info("Shutdown complete")
    except Exception as e:
        logger.error(f"Shutdown error: {e}\n{traceback.format_exc()}")

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Uvicorn server...")
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)