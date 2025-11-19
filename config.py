"""
Configuration constants for TouchLess.

All tunable parameters are centralized here for easy adjustment.
Modify these values to customize gesture sensitivity, ML behavior, and system performance.
"""

# --- Hand Landmark IDs ---
INDEX_FINGER_TIP_ID = 8
THUMB_TIP_ID = 4
MIDDLE_FINGER_TIP_ID = 12
WRIST_ID = 0

# --- Gesture Detection ---
PINCH_THRESHOLD = 0.22  # Slightly increased for more reliable detection
LONG_PINCH_DURATION = 0.7  # Slightly longer to prevent accidental toggles
CLICK_COOLDOWN = 0.15  # Reduced for more responsive clicking
MODE_TOGGLE_COOLDOWN = 1.5  # Increased to prevent accidental toggles

# --- Scroll Settings ---
SCROLL_THRESHOLD = 0.001  # Lowered for more responsive scrolling
SCROLL_SENSITIVITY = 0.25  # Increased for more noticeable scrolling

# --- Work Area ---
# These values are from calibration. If you need to reach screen edges better,
# run calibration.py again and stretch to your maximum reach.
# Or set to 0.0 and 1.0 to use full camera frame (may be less comfortable)
WORK_AREA_LEFT = 0.0  # Left boundary (0.0 = use full camera frame for better edge reach)
WORK_AREA_RIGHT = 1.0  # Right boundary (1.0 = use full camera frame)
WORK_AREA_TOP = 0.0  # Top boundary (0.0 = use full camera frame)
WORK_AREA_BOTTOM = 1.0  # Bottom boundary (1.0 = use full camera frame)

# --- Jitter Filtering ---
JITTER_THRESHOLD = 0.002  # Lowered for more responsive movement
MOVEMENT_STEP_DIVISOR = 6  # Reduced for more direct, responsive movement (was 12)

# --- Mouse Movement Enhancement ---
EDGE_AMPLIFICATION = 2.5  # Amplification factor for edge movement (allows reaching edges with less hand movement)
# Higher values = easier to reach screen edges, but may feel less precise in center
# Recommended range: 1.5 - 3.0

# --- Camera Settings ---
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# --- MediaPipe Settings ---
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.6  # Lowered slightly for better performance while maintaining accuracy
MIN_TRACKING_CONFIDENCE = 0.6  # Lowered slightly for better performance while maintaining accuracy
MODEL_COMPLEXITY = 0  # 0=faster/less accurate, 1=balanced, 2=slower/more accurate (set to 0 for better performance)

# --- Intent Engine Settings ---
INTENT_ATTRACTION_STRENGTH = 0.3  # ENABLED - helps guide cursor to clickable targets (0.0 to 1.0)
INTENT_MIN_CONFIDENCE = 0.2  # Lower threshold for easier target detection
INTENT_MAX_DISTANCE = 300.0  # Increased range for better assistance
INTENT_UPDATE_INTERVAL = 0.3  # Update more frequently for better responsiveness

# --- Screen Detection Settings ---
SCREEN_DETECTION_ENABLED = False  # DISABLED - too slow, causes lag (can enable for testing)
SCREEN_ANALYSIS_INTERVAL = 2.0  # How often to analyze screen (seconds) - only if enabled
SCREEN_DETECTION_CONFIDENCE_THRESHOLD = 0.4  # Minimum confidence for detected objects

# --- ML Predictor Settings ---
ML_PREDICTION_HORIZON = 0.05  # Predict 50ms ahead for smoothness
ML_SMOOTHING_FACTOR = 0.2  # ENABLED - subtle smoothing (20% prediction, 80% direct) for fluid movement
ML_VELOCITY_SMOOTHING = 0.7
ML_ENABLED = True  # ENABLED - lightweight ML for smoothness

# --- Advanced ML Settings ---
ML_ADAPTIVE_ENABLED = False  # DISABLED
ML_FAST_SPEED_THRESHOLD = 300.0  # Pixels per second - above this = fast movement
ML_SLOW_SPEED_THRESHOLD = 50.0  # Pixels per second - below this = slow movement
ML_ERROR_THRESHOLD_HIGH = 20.0  # High prediction error (pixels) - triggers adaptation
ML_ERROR_THRESHOLD_LOW = 5.0  # Low prediction error (pixels) - allows more smoothing
ML_GESTURE_LEARNING = False  # Learn gesture patterns from user
ML_DECELERATION_THRESHOLD = 50.0  # Speed change threshold for click prediction
ML_CLICK_SPEED_THRESHOLD = 100.0  # Speed threshold for click intent
ML_SCROLL_VARIANCE_THRESHOLD = 1000.0  # Speed variance threshold for scroll intent

# --- Performance Settings ---
FRAME_SKIP = 0  # Skip every N frames for processing (0 = process all frames, 1 = skip every other)
ENABLE_INTENT_CACHE = True  # Cache intent engine calculations for performance

