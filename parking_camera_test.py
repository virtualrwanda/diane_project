from picamera2 import Picamera2
import cv2
import time

print("Starting parking camera test...")

# Initialize camera
picam2 = Picamera2()

# Configure for parking monitoring
config = picam2.create_video_configuration(
    main={"size": (1280, 720)},
    controls={"FrameRate": 30}
)
picam2.configure(config)

# Start camera
picam2.start()
print("Camera started successfully!")

# Warm-up time
time.sleep(2)

# Capture a test frame for parking analysis
frame = picam2.capture_array()
print(f"Captured frame shape: {frame.shape}")

# Convert for OpenCV (RGB to BGR)
frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

# Save test image
cv2.imwrite("parking_test_image.jpg", frame_bgr)
print("Test image saved as 'parking_test_image.jpg'")

# You can now use this frame for parking space detection
# Add your parking analysis code here...

print("Camera test completed!")
picam2.stop()
