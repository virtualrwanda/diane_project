import cv2
import easyocr
import re
import numpy as np
from picamera2 import Picamera2
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
import logging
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
    COOLDOWN_SECONDS: int = 30  # Cooldown for entry/exit detection
    MIN_DISK_SPACE_MB: int = 100
    CAMERA_RETRIES: int = 5
    CAMERA_RETRY_DELAY: float = 2.0
    CAMERA_DEVICE_NODES: list = ['/dev/video0', '/dev/video1', '/dev/media0', '/dev/media1', '/dev/media2']
    EXIT_THRESHOLD_SECONDS: int = 60  # Minimum time between entry and exit
    COST_PER_MINUTE_RWF: float = 3.0  # 3 RWF per minute
    TOTAL_PARKING_SLOTS: int = 4  # Total number of parking slots
    SENSOR_CHECK_INTERVAL: float = 1.0  # Seconds between sensor checks
    DISTANCE_THRESHOLD_CM: float = 5.0  # Distance threshold for slot occupancy

settings = Settings()

# --- Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- FastAPI ---
app = FastAPI()

# --- Global State ---
streaming: bool = True
frame_count: int = 0
alerts: list[str] = []
last_record_time: dict[str, float] = {}  # Track last detection time per plate
is_recording: bool = False
video_writer: cv2.VideoWriter | None = None
record_start_time: float = 0.0
picam2: Picamera2 | None = None
usb_camera: cv2.VideoCapture | None = None
camera_type: str | None = None
alerts_lock = Lock()
camera_lock = asyncio.Lock()
slot_status: dict = {"Slot 1": False, "Slot 2": False, "Slot 3": False, "Slot 4": False}  # False = Free, True = Occupied

# --- GPIO Setup for Ultrasonic Sensors ---
GPIO.setmode(GPIO.BCM)
SENSOR_PINS = {
    "Slot 1": {"TRIG": 19, "ECHO": 26},
    "Slot 2": {"TRIG": 17, "ECHO": 27},
    "Slot 3": {"TRIG": 5, "ECHO": 22},
    "Slot 4": {"TRIG": 6, "ECHO": 13},
}

for slot in SENSOR_PINS.values():
    GPIO.setup(slot["TRIG"], GPIO.OUT)
    GPIO.setup(slot["ECHO"], GPIO.IN)
    GPIO.output(slot["TRIG"], False)

time.sleep(2)  # Allow sensors to settle

# --- Ultrasonic Sensor Functions ---
def get_distance(TRIG_PIN, ECHO_PIN, samples=3):
    """Measure distance from ultrasonic sensor with averaging and timeout."""
    distances = []
    for _ in range(samples):
        try:
            GPIO.output(TRIG_PIN, True)
            time.sleep(0.00001)  # 10 µs
            GPIO.output(TRIG_PIN, False)
            start_time = time.time()
            stop_time = time.time()
            timeout = time.time() + 0.02  # 20ms max wait
            while GPIO.input(ECHO_PIN) == 0 and time.time() < timeout:
                start_time = time.time()
            while GPIO.input(ECHO_PIN) == 1 and time.time() < timeout:
                stop_time = time.time()
            time_elapsed = stop_time - start_time
            distance = (time_elapsed * 34300) / 2  # Speed of sound = 34300 cm/s
            if 2 < distance < 400:
                distances.append(distance)
            time.sleep(0.05)
        except Exception as e:
            logger.error(f"Error reading sensor on TRIG {TRIG_PIN}, ECHO {ECHO_PIN}: {e}")
    return sum(distances) / len(distances) if distances else None

async def monitor_sensors():
    """Periodically check sensor status and update slot_status."""
    global slot_status
    while True:
        try:
            for slot_name, pins in SENSOR_PINS.items():
                dist = get_distance(pins["TRIG"], pins["ECHO"])
                if dist is None:
                    logger.warning(f"{slot_name}: No valid sensor reading")
                    slot_status[slot_name] = False
                else:
                    slot_status[slot_name] = dist < settings.DISTANCE_THRESHOLD_CM
                    logger.info(f"{slot_name}: {'OCCUPIED' if slot_status[slot_name] else 'FREE'} (Distance: {dist:.2f} cm)")
        except Exception as e:
            logger.error(f"Error in sensor monitoring: {e}\n{traceback.format_exc()}")
        await asyncio.sleep(settings.SENSOR_CHECK_INTERVAL)

# --- Database Initialization ---
def init_db():
    try:
        with sqlite3.connect(settings.DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA integrity_check")
            integrity_result = cursor.fetchone()[0]
            if integrity_result != "ok":
                logger.error(f"Database integrity check failed: {integrity_result}")
                raise sqlite3.DatabaseError("Database corrupted, please delete or repair plate_events.db")
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='plates'")
            table_exists = cursor.fetchone() is not None
            cursor.execute("PRAGMA table_info(plates)")
            columns = [col[1] for col in cursor.fetchall()]
            expected_columns = {'id', 'plate_text', 'entry_time', 'exit_time', 'duration_minutes', 'cost_rwf', 'video_path', 'slot'}
            if table_exists and not all(col in columns for col in ['entry_time', 'exit_time', 'duration_minutes', 'cost_rwf', 'slot']):
                logger.info("Migrating database schema...")
                cursor.execute("""
                    CREATE TABLE plates_new (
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
                if 'timestamp' in columns:
                    cursor.execute("""
                        INSERT INTO plates_new (id, plate_text, entry_time, exit_time, duration_minutes, video_path, slot)
                        SELECT id, plate_text, timestamp, exit_time, duration_minutes, video_path, NULL FROM plates
                    """)
                else:
                    cursor.execute("""
                        INSERT INTO plates_new (id, plate_text, entry_time, exit_time, duration_minutes, video_path, slot)
                        SELECT id, plate_text, COALESCE(entry_time, datetime('now')), exit_time, duration_minutes, video_path, NULL FROM plates
                    """)
                cursor.execute("UPDATE plates_new SET cost_rwf = duration_minutes * ? WHERE duration_minutes IS NOT NULL", (settings.COST_PER_MINUTE_RWF,))
                cursor.execute("DROP TABLE plates")
                cursor.execute("ALTER TABLE plates_new RENAME TO plates")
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

# --- Camera Conflict Resolution ---
def is_camera_available(device):
    return os.path.exists(device) and os.access(device, os.R_OK | os.W_OK)

def release_camera_resources():
    try:
        for device in settings.CAMERA_DEVICE_NODES:
            if is_camera_available(device):
                result = subprocess.run(['fuser', device], capture_output=True, text=True)
                if result.stdout:
                    pids = result.stdout.strip().split()
                    for pid in pids:
                        subprocess.run(['kill', '-9', pid])
                        logger.info(f"Terminated process {pid} using {device}")
        subprocess.run(['pkill', '-f', 'libcamera'])
        subprocess.run(['modprobe', '-r', 'v4l2loopback'])
        subprocess.run(['modprobe', 'v4l2loopback'])
        subprocess.run(['modprobe', '-r', 'imx500'])
        subprocess.run(['modprobe', 'imx500'])
        logger.info("Terminated libcamera processes and reset v4l2loopback, imx500")
    except Exception as e:
        logger.error(f"Failed to release camera resources: {e}\n{traceback.format_exc()}")

# --- EasyOCR Initialization ---
reader: easyocr.Reader | None = None
try:
    reader = easyocr.Reader(['en'], gpu=False)
    logger.info("EasyOCR initialized")
except Exception as e:
    logger.error(f"Failed to initialize EasyOCR: {e}\n{traceback.format_exc()}")

# --- Camera Initialization ---
def init_camera():
    global picam2, usb_camera, camera_type
    release_camera_resources()
    for attempt in range(settings.CAMERA_RETRIES):
        if any(is_camera_available(device) for device in settings.CAMERA_DEVICE_NODES):
            try:
                picam2 = Picamera2()
                picam2.configure(picam2.create_preview_configuration(main={"format": "XRGB8888", "size": (settings.FRAME_WIDTH, settings.FRAME_HEIGHT)}))
                picam2.start()
                logger.info("Picamera2 initialized (IMX500)")
                camera_type = "picamera2"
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
                logger.info(f"USB camera initialized on /dev/video{index}")
                camera_type = "usb"
                return
            usb_camera.release()
        except Exception as e:
            logger.error(f"USB camera initialization attempt {index} failed: {e}\n{traceback.format_exc()}")
    raise RuntimeError("No camera found after retries")

try:
    init_camera()
except RuntimeError as e:
    logger.critical(f"Camera initialization failed: {e}\n{traceback.format_exc()}. Exiting application.")
    exit(1)

# --- Alert & Recording Functions ---
def execute_with_retry(cursor, query, params, retries=3):
    for attempt in range(retries):
        try:
            cursor.execute(query, params)
            return
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e) and attempt < retries - 1:
                time.sleep(0.1)
            else:
                raise

def get_available_slot():
    """Return the first free slot based on sensor data, or None if all occupied."""
    for slot_name, occupied in slot_status.items():
        if not occupied:
            return slot_name
    return None

def log_entry_exit(plate_text: str, current_time: datetime, video_path: str | None = None):
    with alerts_lock:
        current_loop_time = asyncio.get_event_loop().time()
        timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(settings.DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, entry_time FROM plates WHERE plate_text = ? AND exit_time IS NULL ORDER BY entry_time DESC LIMIT 1",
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
                else:
                    slot = get_available_slot()
                    execute_with_retry(
                        cursor,
                        "INSERT INTO plates (plate_text, entry_time, video_path, slot) VALUES (?, ?, ?, ?)",
                        (plate_text, timestamp_str, video_path, slot)
                    )
                    alert_entry = f"[{timestamp_str}] Entry: {plate_text}" + (f", Slot: {slot}" if slot else ", No Slot Available")
                conn.commit()
                if len(alerts) >= 100:
                    alerts.pop(0)
                alerts.append(alert_entry)
                try:
                    with open(settings.ALERT_LOG, "a") as f:
                        f.write(alert_entry + "\n")
                except Exception as e:
                    logger.error(f"Failed to write to alert log: {e}\n{traceback.format_exc()}")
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

def cleanup_old_recordings():
    try:
        cutoff_time = datetime.now() - timedelta(days=7)
        for file in Path(settings.RECORDINGS_DIR).glob("*.mp4"):
            if datetime.fromtimestamp(file.stat().st_mtime) < cutoff_time:
                file.unlink()
                logger.info(f"Deleted old recording: {file}")
    except Exception as e:
        logger.error(f"Failed to clean up recordings: {e}\n{traceback.format_exc()}")

# --- Frame Processing ---
async def generate_frames():
    global frame_count, is_recording, last_record_time, video_writer, record_start_time, picam2, usb_camera, camera_type
    while True:
        if not streaming:
            await asyncio.sleep(0.1)
            continue
        async with camera_lock:
            frame = None
            if camera_type == "picamera2" and picam2:
                try:
                    frame = picam2.capture_array()
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                except Exception as e:
                    logger.error(f"Failed to capture frame from Picamera2: {e}\n{traceback.format_exc()}")
                    if picam2:
                        picam2.close()
                        picam2 = None
                    try:
                        init_camera()
                    except RuntimeError:
                        logger.error("Failed to re-initialize camera. Retrying in 5 seconds...")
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
                        logger.error("Failed to re-initialize camera. Retrying in 5 seconds...")
                        await asyncio.sleep(5)
                        continue
            else:
                logger.error("No valid camera available. Retrying initialization...")
                try:
                    init_camera()
                except RuntimeError:
                    logger.error("Camera initialization failed. Retrying in 5 seconds...")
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
        if frame_count % settings.FRAME_SKIP != 0:
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            await asyncio.sleep(0.01)
            continue
        frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=50)
        h, w = frame.shape[:2]
        roi = frame[int(h * settings.ROI_TOP):int(h * settings.ROI_BOTTOM), 
                    int(w * settings.ROI_LEFT):int(w * settings.ROI_RIGHT)]
        if reader:
            try:
                results = reader.readtext(roi)
                for (bbox, text, prob) in results:
                    cleaned_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                    if 5 <= len(cleaned_text) <= 10 and re.match(settings.PLATE_REGEX, cleaned_text):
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
        .card:hover { transform: translateY(-3px); }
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
        with sqlite3.connect(settings.DB_PATH) as conn:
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
    if not os.path.basename(video_path) == video_path or ".." in video_path:
        logger.warning(f"Invalid video path: {video_path}")
        raise HTTPException(status_code=400, detail="Invalid video path")
    full_path = os.path.join(settings.RECORDINGS_DIR, video_path)
    if not os.path.exists(full_path) or not os.path.normpath(full_path).startswith(os.path.normpath(settings.RECORDINGS_DIR)):
        logger.warning(f"Video not found: {full_path}")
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
        with sqlite3.connect(settings.DB_PATH) as conn:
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
    return {"status": "Alerts cleared"}

@app.on_event("startup")
async def startup_event():
    try:
        os.makedirs(settings.RECORDINGS_DIR, exist_ok=True)
        cleanup_old_recordings()
        asyncio.create_task(monitor_sensors())  # Start sensor monitoring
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
            logger.info("Picamera2 stopped")
        if usb_camera:
            usb_camera.release()
            logger.info("USB camera released")
        GPIO.cleanup()
        logger.info("GPIO cleaned up")
    except Exception as e:
        logger.error(f"Shutdown error: {e}\n{traceback.format_exc()}")

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Uvicorn server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)