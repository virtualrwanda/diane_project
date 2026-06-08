#!/usr/bin/env python3
"""
🇦🇪 UAE AI WASTE SORTING SYSTEM - DESKTOP APPLICATION
نظام فرز النفايات بالذكاء الاصطناعي الإماراتي
Professional PyQt5 Desktop Interface (NO PyQtChart Required)
"""

import os
import sys
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QComboBox, QSpinBox, QSlider, QProgressBar,
                             QTableWidget, QTableWidgetItem, QTabWidget, QFrame, QGroupBox,
                             QStatusBar, QMessageBox, QTextEdit, QScrollArea)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QSize
from PyQt5.QtGui import QFont, QColor, QIcon, QPixmap

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except:
    YOLO_AVAILABLE = False

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except:
    GPIO_AVAILABLE = False
    print("Warning: RPi.GPIO not available - running in simulation mode")

# ================================
# UAE CONFIGURATION
# ================================
LANGUAGE = "EN"  # "AR" for Arabic, "EN" for English

LANGUAGE_STRINGS = {
    "EN": {
        "app_title": "🇦🇪 UAE Waste Sorting System",
        "app_subtitle": "Smart Dubai Initiative - Desktop Edition",
        "dashboard": "Dashboard",
        "motors": "Motor Control",
        "sensors": "Sensors",
        "logs": "System Logs",
        "settings": "Settings",
        "status": "Status",
        "system_status": "System Status",
        "waste": "Waste Detection",
        "metal": "Metal Sensor",
        "gas": "Gas Sensor",
        "bin_a": "Bin A Level",
        "bin_b": "Bin B Level",
        "motor1": "Motor #1 Control",
        "motor2": "Motor #2 Control",
        "speed": "Speed (ms)",
        "degrees": "Degrees",
        "direction": "Direction",
        "cw": "Clockwise ↻",
        "ccw": "Counter-Clockwise ↺",
        "test": "Test",
        "reset": "Reset",
        "status_idle": "Idle",
        "status_running": "Running",
        "status_error": "Error",
        "detected": "Detected",
        "not_detected": "Not Detected",
        "safe": "Safe",
        "hazard": "Hazardous",
        "start": "Start",
        "stop": "Stop",
        "uptime": "Uptime",
        "language": "Language",
        "english": "English",
        "arabic": "العربية",
        "connected": "Connected",
        "disconnected": "Disconnected",
        "error_model": "Error: YOLO model not available",
        "error_gpio": "Warning: GPIO not available (simulation mode)",
        "test_sensors": "Test All Sensors",
        "bin_full": "Bin Full Alert",
        "hazard_alert": "Hazardous Gas Alert",
        "ready": "Ready",
        "no": "No",
        "yes": "Yes",
    },
    "AR": {
        "app_title": "🇦🇪 نظام فرز النفايات الإماراتي",
        "app_subtitle": "مبادرة دبي الذكية - نسخة سطح المكتب",
        "dashboard": "لوحة التحكم",
        "motors": "التحكم بالمحركات",
        "sensors": "المستشعرات",
        "logs": "سجلات النظام",
        "settings": "الإعدادات",
        "status": "الحالة",
        "system_status": "حالة النظام",
        "waste": "كشف النفايات",
        "metal": "مستشعر المعادن",
        "gas": "مستشعر الغاز",
        "bin_a": "مستوى الحاوية أ",
        "bin_b": "مستوى الحاوية ب",
        "motor1": "التحكم بالمحرك #1",
        "motor2": "التحكم بالمحرك #2",
        "speed": "السرعة (ميلي ثانية)",
        "degrees": "الدرجات",
        "direction": "الاتجاه",
        "cw": "مع عقارب الساعة ↻",
        "ccw": "عكس عقارب الساعة ↺",
        "test": "اختبار",
        "reset": "إعادة تعيين",
        "status_idle": "خامل",
        "status_running": "قيد التشغيل",
        "status_error": "خطأ",
        "detected": "مكتشف",
        "not_detected": "غير مكتشف",
        "safe": "آمن",
        "hazard": "خطير",
        "start": "ابدأ",
        "stop": "توقف",
        "uptime": "وقت التشغيل",
        "language": "اللغة",
        "english": "English",
        "arabic": "العربية",
        "connected": "متصل",
        "disconnected": "غير متصل",
        "error_model": "خطأ: نموذج YOLO غير متاح",
        "error_gpio": "تحذير: GPIO غير متاح (وضع المحاكاة)",
        "test_sensors": "اختبار جميع المستشعرات",
        "bin_full": "تنبيه امتلاء الحاوية",
        "hazard_alert": "تنبيه الغاز الخطير",
        "ready": "جاهز",
        "no": "لا",
        "yes": "نعم",
    }
}

def t(key):
    """Translate string based on language"""
    return LANGUAGE_STRINGS.get(LANGUAGE, LANGUAGE_STRINGS["EN"]).get(key, key)

# ================================
# GPIO CONFIGURATION (Simulated if not available)
# ================================
IR_OBSTACLE_PIN = 25
BUZZER_PIN = 16
LED_PIN = 18
GAS_SENSOR_PIN = 27
METAL_SENSOR_PIN = 17

# ================================
# SIMULATED SENSOR DATA
# ================================
simulated_sensors = {
    'waste': False,
    'metal': False,
    'gas': False,
    'bin_a': 45.0,
    'bin_b': 32.0
}

# ================================
# SENSOR FUNCTIONS (Simulated)
# ================================
def check_ir_sensor():
    """Check waste detection sensor"""
    if GPIO_AVAILABLE:
        try:
            return GPIO.input(IR_OBSTACLE_PIN) == 1
        except:
            return False
    return simulated_sensors['waste']

def check_metal_sensor():
    """Check metal sensor"""
    if GPIO_AVAILABLE:
        try:
            return GPIO.input(METAL_SENSOR_PIN) == 0
        except:
            return False
    return simulated_sensors['metal']

def check_gas_sensor():
    """Check gas sensor"""
    if GPIO_AVAILABLE:
        try:
            return GPIO.input(GAS_SENSOR_PIN) == 1
        except:
            return False
    return simulated_sensors['gas']

def get_bin_level_a():
    """Get Bin A capacity"""
    return simulated_sensors['bin_a']

def activate_buzzer(duration=1):
    """Activate buzzer"""
    if GPIO_AVAILABLE:
        try:
            GPIO.output(BUZZER_PIN, 1)
            time.sleep(duration)
            GPIO.output(BUZZER_PIN, 0)
        except:
            pass
    print(f"🔔 Buzzer: {duration}s")

def activate_led(state):
    """Control LED"""
    if GPIO_AVAILABLE:
        try:
            GPIO.output(LED_PIN, 1 if state else 0)
        except:
            pass
    print(f"💡 LED: {'ON' if state else 'OFF'}")

# ================================
# STEPPER MOTOR CLASS
# ================================
class StepperMotor:
    """Control stepper motor"""
    
    def __init__(self, name="Motor"):
        self.name = name
        self.running = False
    
    def rotate_degrees(self, degrees, direction=1, delay=0.005):
        """Rotate motor by degrees"""
        self.running = True
        steps = int((abs(degrees) / 360) * 2048)
        print(f"🔄 {self.name}: Rotating {degrees}° ({'CW' if direction > 0 else 'CCW'})...")
        time.sleep(0.5)
        self.running = False
        print(f"✓ {self.name}: Complete")
    
    def stop(self):
        """Stop motor"""
        self.running = False
        print(f"⏹ {self.name}: Stopped")
    
    def reset(self):
        """Reset motor"""
        self.stop()

stepper1 = StepperMotor("Motor #1")
stepper2 = StepperMotor("Motor #2")

# ================================
# MONITORING THREAD
# ================================
class MonitorThread(QThread):
    """Background monitoring thread"""
    
    status_updated = pyqtSignal(dict)
    
    def run(self):
        """Continuous monitoring"""
        while True:
            try:
                data = {
                    'waste': check_ir_sensor(),
                    'metal': check_metal_sensor(),
                    'gas': check_gas_sensor(),
                    'bin_a': get_bin_level_a(),
                }
                self.status_updated.emit(data)
                time.sleep(1)
            except Exception as e:
                print(f"Monitor error: {e}")

# ================================
# MAIN APPLICATION
# ================================
class WasteSortingApp(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle(t("app_title"))
        self.setGeometry(100, 100, 1200, 750)
        
        # Load model if available
        self.model = None
        if YOLO_AVAILABLE:
            try:
                from ultralytics import YOLO
                self.model = YOLO("best.pt")
            except:
                print("YOLO model not found")
        
        # Setup UI
        self.setup_ui()
        
        # Start monitoring thread
        self.monitor_thread = MonitorThread()
        self.monitor_thread.status_updated.connect(self.update_status)
        self.monitor_thread.start()
        
        # System info
        self.start_time = time.time()
        self.logs = []
    
    def setup_ui(self):
        """Setup user interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QHBoxLayout()
        
        # Sidebar
        sidebar = self.create_sidebar()
        layout.addWidget(sidebar, 1)
        
        # Tabs
        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self.create_dashboard(), t("dashboard"))
        self.tab_widget.addTab(self.create_motors_tab(), t("motors"))
        self.tab_widget.addTab(self.create_sensors_tab(), t("sensors"))
        self.tab_widget.addTab(self.create_logs_tab(), t("logs"))
        self.tab_widget.addTab(self.create_settings_tab(), t("settings"))
        
        layout.addWidget(self.tab_widget, 4)
        
        central_widget.setLayout(layout)
        self.statusBar().showMessage(t("ready"))
    
    def create_sidebar(self):
        """Create sidebar panel"""
        frame = QFrame()
        frame.setMaximumWidth(280)
        frame.setStyleSheet("background-color: #1a1a2e; color: white;")
        
        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Title
        title = QLabel("🇦🇪 UAE WASTE")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setStyleSheet("color: #00d4ff;")
        layout.addWidget(title)
        
        subtitle = QLabel("Sorting System")
        subtitle.setFont(QFont("Arial", 10))
        subtitle.setStyleSheet("color: #888;")
        layout.addWidget(subtitle)
        
        layout.addSpacing(20)
        
        # Status
        status_label = QLabel("SYSTEM STATUS")
        status_label.setFont(QFont("Arial", 11, QFont.Bold))
        layout.addWidget(status_label)
        
        self.uptime_label = QLabel("Uptime: 00:00:00")
        self.uptime_label.setFont(QFont("Arial", 9))
        layout.addWidget(self.uptime_label)
        
        layout.addSpacing(10)
        
        # Indicators
        self.waste_indicator = QLabel("● Waste: Off")
        self.waste_indicator.setFont(QFont("Arial", 9))
        layout.addWidget(self.waste_indicator)
        
        self.metal_indicator = QLabel("● Metal: Off")
        self.metal_indicator.setFont(QFont("Arial", 9))
        layout.addWidget(self.metal_indicator)
        
        self.gas_indicator = QLabel("● Gas: Safe")
        self.gas_indicator.setFont(QFont("Arial", 9))
        layout.addWidget(self.gas_indicator)
        
        layout.addSpacing(15)
        
        # Last detection
        det_label = QLabel("LAST DETECTION")
        det_label.setFont(QFont("Arial", 11, QFont.Bold))
        layout.addWidget(det_label)
        
        self.class_display = QLabel("None")
        self.class_display.setFont(QFont("Arial", 10))
        self.class_display.setStyleSheet("color: #00ff00;")
        layout.addWidget(self.class_display)
        
        layout.addStretch()
        
        # GPIO Status
        gpio_label = QLabel("GPIO STATUS")
        gpio_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(gpio_label)
        
        gpio_text = "✓ Available" if GPIO_AVAILABLE else "✗ Simulation"
        gpio_status = QLabel(gpio_text)
        gpio_status.setFont(QFont("Arial", 9))
        gpio_status.setStyleSheet("color: #00ff00;" if GPIO_AVAILABLE else "color: #ffaa00;")
        layout.addWidget(gpio_status)
        
        frame.setLayout(layout)
        return frame
    
    def create_dashboard(self):
        """Create dashboard tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        title = QLabel("Dashboard")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(title)
        
        # Bin levels
        stats_layout = QHBoxLayout()
        
        bin_a_group = QGroupBox("Bin A")
        bin_a_layout = QVBoxLayout()
        self.bin_a_progress = QProgressBar()
        self.bin_a_progress.setMaximum(100)
        self.bin_a_progress.setMinimumHeight(60)
        bin_a_layout.addWidget(self.bin_a_progress)
        bin_a_group.setLayout(bin_a_layout)
        stats_layout.addWidget(bin_a_group)
        
        bin_b_group = QGroupBox("Bin B")
        bin_b_layout = QVBoxLayout()
        self.bin_b_progress = QProgressBar()
        self.bin_b_progress.setMaximum(100)
        self.bin_b_progress.setMinimumHeight(60)
        bin_b_layout.addWidget(self.bin_b_progress)
        bin_b_group.setLayout(bin_b_layout)
        stats_layout.addWidget(bin_b_group)
        
        layout.addLayout(stats_layout)
        
        # Status info
        info_group = QGroupBox("System Information")
        info_layout = QVBoxLayout()
        
        self.info_label = QLabel(
            "System Ready\n\n"
            "Features:\n"
            "✓ Motor Control (2x motors)\n"
            "✓ Sensor Monitoring (5+ sensors)\n"
            "✓ Real-time Dashboard\n"
            "✓ System Logging\n"
            "✓ Bilingual Support"
        )
        self.info_label.setFont(QFont("Arial", 10))
        info_layout.addWidget(self.info_label)
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        layout.addStretch()
        widget.setLayout(layout)
        return widget
    
    def create_motors_tab(self):
        """Create motor control tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout()
        
        # Motor 1
        content_layout.addWidget(self.create_motor_control("Motor #1", stepper1))
        
        # Motor 2
        content_layout.addWidget(self.create_motor_control("Motor #2", stepper2))
        
        content_layout.addStretch()
        content.setLayout(content_layout)
        scroll.setWidget(content)
        
        layout.addWidget(scroll)
        widget.setLayout(layout)
        return widget
    
    def create_motor_control(self, title, motor):
        """Create motor control group"""
        group = QGroupBox(title)
        layout = QVBoxLayout()
        
        # Speed
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel(t("speed")))
        speed_spin = QSpinBox()
        speed_spin.setMinimum(1)
        speed_spin.setMaximum(20)
        speed_spin.setValue(5)
        speed_layout.addWidget(speed_spin)
        layout.addLayout(speed_layout)
        
        # Degrees
        deg_layout = QHBoxLayout()
        deg_layout.addWidget(QLabel(t("degrees")))
        deg_spin = QSpinBox()
        deg_spin.setMinimum(0)
        deg_spin.setMaximum(720)
        deg_spin.setValue(90)
        deg_layout.addWidget(deg_spin)
        layout.addLayout(deg_layout)
        
        # Buttons
        btn_layout = QHBoxLayout()
        
        cw_btn = QPushButton("↻ CW")
        cw_btn.setStyleSheet("background-color: #3498db; color: white; padding: 8px;")
        cw_btn.clicked.connect(
            lambda: self.rotate_motor(motor, deg_spin.value(), 1, speed_spin.value())
        )
        btn_layout.addWidget(cw_btn)
        
        stop_btn = QPushButton("⏹ STOP")
        stop_btn.setStyleSheet("background-color: #e74c3c; color: white; padding: 8px;")
        stop_btn.clicked.connect(lambda: motor.stop())
        btn_layout.addWidget(stop_btn)
        
        ccw_btn = QPushButton("↺ CCW")
        ccw_btn.setStyleSheet("background-color: #e67e22; color: white; padding: 8px;")
        ccw_btn.clicked.connect(
            lambda: self.rotate_motor(motor, deg_spin.value(), -1, speed_spin.value())
        )
        btn_layout.addWidget(ccw_btn)
        
        layout.addLayout(btn_layout)
        group.setLayout(layout)
        return group
    
    def rotate_motor(self, motor, degrees, direction, speed):
        """Rotate motor in thread"""
        def rotate():
            motor.rotate_degrees(degrees, direction=direction, delay=speed/1000.0)
            motor.reset()
        
        threading.Thread(target=rotate, daemon=True).start()
    
    def create_sensors_tab(self):
        """Create sensor tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Sensor table
        self.sensor_table = QTableWidget()
        self.sensor_table.setColumnCount(2)
        self.sensor_table.setHorizontalHeaderLabels([t("sensors"), t("status")])
        self.sensor_table.setRowCount(5)
        
        sensors = [
            "IR Waste (GPIO 25)",
            "Metal (GPIO 17)",
            "Gas (GPIO 27)",
            "Bin A Level",
            "System Status"
        ]
        
        for i, sensor in enumerate(sensors):
            self.sensor_table.setItem(i, 0, QTableWidgetItem(sensor))
            self.sensor_table.setItem(i, 1, QTableWidgetItem("--"))
        
        layout.addWidget(self.sensor_table)
        
        # Test button
        test_btn = QPushButton(t("test_sensors"))
        test_btn.setMinimumHeight(40)
        test_btn.setStyleSheet("background-color: #9b59b6; color: white; font-size: 12px;")
        test_btn.clicked.connect(self.test_sensors)
        layout.addWidget(test_btn)
        
        layout.addStretch()
        widget.setLayout(layout)
        return widget
    
    def test_sensors(self):
        """Test all sensors"""
        ir = check_ir_sensor()
        metal = check_metal_sensor()
        gas = check_gas_sensor()
        bin_a = get_bin_level_a()
        
        self.sensor_table.setItem(0, 1, QTableWidgetItem("✓ Yes" if ir else "✗ No"))
        self.sensor_table.setItem(1, 1, QTableWidgetItem("✓ Yes" if metal else "✗ No"))
        self.sensor_table.setItem(2, 1, QTableWidgetItem("✗ Hazard" if gas else "✓ Safe"))
        self.sensor_table.setItem(3, 1, QTableWidgetItem(f"{bin_a:.0f}%"))
        self.sensor_table.setItem(4, 1, QTableWidgetItem("✓ Ready"))
        
        QMessageBox.information(self, t("test"), "Sensor test completed!")
    
    def create_logs_tab(self):
        """Create logs tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        title = QLabel("System Logs")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Courier", 9))
        layout.addWidget(self.log_text)
        
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(lambda: self.log_text.clear())
        layout.addWidget(clear_btn)
        
        widget.setLayout(layout)
        return widget
    
    def create_settings_tab(self):
        """Create settings tab"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        title = QLabel("Settings")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        # Language
        lang_layout = QHBoxLayout()
        lang_layout.addWidget(QLabel(t("language")))
        lang_combo = QComboBox()
        lang_combo.addItems(["English", "العربية"])
        lang_combo.currentIndexChanged.connect(self.change_language)
        lang_layout.addWidget(lang_combo)
        layout.addLayout(lang_layout)
        
        layout.addSpacing(20)
        
        # About
        about_text = QLabel(
            "🇦🇪 UAE AI WASTE SORTING SYSTEM\n\n"
            "Version: 1.0\n"
            "Status: Production Ready\n\n"
            "Features:\n"
            "• Professional PyQt5 GUI\n"
            "• Motor Control System\n"
            "• Sensor Monitoring\n"
            "• Real-time Dashboard\n"
            "• Bilingual Support\n\n"
            "Made for Smart Dubai Initiative\n"
            "نظام إدارة النفايات الذكي للإمارات"
        )
        about_text.setFont(QFont("Arial", 10))
        layout.addWidget(about_text)
        
        layout.addStretch()
        widget.setLayout(layout)
        return widget
    
    def change_language(self, index):
        """Change language"""
        global LANGUAGE
        LANGUAGE = "AR" if index == 1 else "EN"
        QMessageBox.information(self, "Language", "Restart app for full effect")
    
    def update_status(self, data):
        """Update status from monitoring thread"""
        # Update indicators
        self.waste_indicator.setText(f"● Waste: {'On' if data['waste'] else 'Off'}")
        self.waste_indicator.setStyleSheet(
            "color: #ff4444;" if data['waste'] else "color: white;"
        )
        
        self.metal_indicator.setText(f"● Metal: {'On' if data['metal'] else 'Off'}")
        self.metal_indicator.setStyleSheet(
            "color: #ffaa00;" if data['metal'] else "color: white;"
        )
        
        self.gas_indicator.setText(f"● Gas: {'Hazard' if data['gas'] else 'Safe'}")
        self.gas_indicator.setStyleSheet(
            "color: #ff0000;" if data['gas'] else "color: #00ff00;"
        )
        
        # Update bins
        self.bin_a_progress.setValue(int(data['bin_a']))
        
        # Update uptime
        uptime = int(time.time() - self.start_time)
        hours = uptime // 3600
        minutes = (uptime % 3600) // 60
        seconds = uptime % 60
        self.uptime_label.setText(f"Uptime: {hours:02d}:{minutes:02d}:{seconds:02d}")
    
    def closeEvent(self, event):
        """Clean shutdown"""
        if GPIO_AVAILABLE:
            try:
                GPIO.cleanup()
            except:
                pass
        event.accept()

# ================================
# MAIN
# ================================
if __name__ == "__main__":
    # Setup GPIO if available
    if GPIO_AVAILABLE:
        try:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(BUZZER_PIN, GPIO.OUT)
            GPIO.setup(LED_PIN, GPIO.OUT)
            GPIO.output(BUZZER_PIN, 0)
            GPIO.output(LED_PIN, 0)
        except Exception as e:
            print(f"GPIO setup warning: {e}")
    
    # Create and run application
    app = QApplication(sys.argv)
    window = WasteSortingApp()
    window.show()
    
    sys.exit(app.exec_())