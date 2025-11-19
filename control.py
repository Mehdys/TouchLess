"""
Mouse control and system actions.
Handles smooth mouse movement, clicking, and scrolling.
Includes multithreaded cursor movement for smoother, non-blocking control.
"""

import pyautogui
import math
import threading
import time
from typing import Optional

import config
from intent_engine import IntentEngine
from ml_predictor import CursorPredictor, VelocityEstimator


class CursorMovementThread(threading.Thread):
    """
    Multithreaded cursor movement controller (inspired by handTrack).
    Provides smooth, jitter-free cursor movement in a separate thread.
    """
    
    def __init__(self, screen_width: int, screen_height: int):
        """
        Initialize the cursor movement thread.
        
        Args:
            screen_width: Screen width in pixels
            screen_height: Screen height in pixels
        """
        super().__init__(daemon=True)  # Daemon thread terminates when main exits
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.screen_diagonal = math.hypot(screen_width, screen_height)
        
        # Thread-safe state
        self._lock = threading.Lock()
        self._target_x: Optional[float] = None
        self._target_y: Optional[float] = None
        self._current_x: Optional[int] = None
        self._current_y: Optional[int] = None
        self._active = False
        self._running = True
        
        # Get initial cursor position
        try:
            self._current_x, self._current_y = pyautogui.position()
        except Exception:
            self._current_x, self._current_y = screen_width // 2, screen_height // 2
        
        # Initialize intent engine for smart cursor attraction
        self.intent_engine = IntentEngine(screen_width, screen_height)
        self._last_target_update = 0.0
        
        # Initialize ML predictors for smooth movement
        if config.ML_ENABLED:
            self.cursor_predictor = CursorPredictor()
            self.velocity_estimator = VelocityEstimator()
        else:
            self.cursor_predictor = None
            self.velocity_estimator = None
    
    def _apply_edge_amplification(self, normalized: float) -> float:
        """
        Apply non-linear mapping to amplify movement near edges.
        This allows reaching screen edges with less hand movement.
        
        Args:
            normalized: Normalized coordinate [0, 1]
            
        Returns:
            Amplified normalized coordinate [0, 1]
        """
        # Clamp to [0, 1]
        normalized = max(0.0, min(1.0, normalized))
        
        # Calculate distance from center (0.5)
        distance_from_center = abs(normalized - 0.5) * 2.0  # [0, 1]
        
        # Apply power curve: more amplification near edges
        # Using a power function that increases amplification as we move away from center
        amplification = 1.0 + (distance_from_center ** 1.5) * (config.EDGE_AMPLIFICATION - 1.0)
        
        # Apply amplification
        if normalized < 0.5:
            # Left/bottom half: move toward 0
            amplified = 0.5 - (0.5 - normalized) * amplification
        else:
            # Right/top half: move toward 1
            amplified = 0.5 + (normalized - 0.5) * amplification
        
        # Clamp result to [0, 1]
        return max(0.0, min(1.0, amplified))
    
    def update_target(self, x_norm: float, y_norm: float):
        """
        Update target position from normalized coordinates.
        Applies work area mapping (from calibration) if configured.
        
        Args:
            x_norm: Normalized x coordinate [0, 1] (from camera)
            y_norm: Normalized y coordinate [0, 1] (from camera)
        """
        # Apply work area mapping (from calibration) - maps your comfortable zone to full screen
        if hasattr(config, 'WORK_AREA_LEFT'):
            work_width = config.WORK_AREA_RIGHT - config.WORK_AREA_LEFT
            work_height = config.WORK_AREA_BOTTOM - config.WORK_AREA_TOP
            
            if work_width > 0 and work_height > 0:
                # Clamp to work area bounds
                x_norm = max(config.WORK_AREA_LEFT, min(config.WORK_AREA_RIGHT, x_norm))
                y_norm = max(config.WORK_AREA_TOP, min(config.WORK_AREA_BOTTOM, y_norm))
                
                # Map from work area to full screen [0, 1]
                x_norm = (x_norm - config.WORK_AREA_LEFT) / work_width
                y_norm = (y_norm - config.WORK_AREA_TOP) / work_height
                x_norm = max(0.0, min(1.0, x_norm))
                y_norm = max(0.0, min(1.0, y_norm))
        
        # Apply non-linear edge amplification for better edge reach
        # This allows reaching screen edges without moving hand to camera limits
        x_norm = self._apply_edge_amplification(x_norm)
        y_norm = self._apply_edge_amplification(y_norm)
        
        # Convert to screen pixels
        target_x = x_norm * self.screen_width
        target_y = y_norm * self.screen_height
        
        # Apply ML-based smoothing for fluidity (if enabled)
        if self.cursor_predictor and config.ML_ENABLED:
            now = time.time()
            # Add position for prediction
            self.cursor_predictor.add_position(target_x, target_y, now)
            # Apply smoothing (blends prediction with current position)
            if config.ML_SMOOTHING_FACTOR > 0:
                target_x, target_y = self.cursor_predictor.smooth_position(target_x, target_y, None, None)
        
        # Apply intent engine assistance (helps guide cursor to clickable targets)
        if config.INTENT_ATTRACTION_STRENGTH > 0:
            now = time.time()
            # Update targets periodically
            if now - self._last_target_update >= config.INTENT_UPDATE_INTERVAL:
                self.intent_engine.update_targets()
                self._last_target_update = now
            # Adjust cursor position with magnetic attraction to targets
            target_x, target_y = self.intent_engine.adjust_cursor_position(target_x, target_y)
        
        with self._lock:
            self._target_x = target_x
            self._target_y = target_y
    
    def set_active(self, active: bool):
        """Set whether the movement thread should be active."""
        with self._lock:
            self._active = active
            if not active:
                # Reset target when deactivated
                self._target_x = None
                self._target_y = None
                # Clear intent engine history when deactivated
                self.intent_engine.clear_history()
                # Clear ML predictor history
                if self.cursor_predictor:
                    self.cursor_predictor.clear_history()
                if self.velocity_estimator:
                    self.velocity_estimator.reset()
    
    def stop(self):
        """Stop the movement thread."""
        self._running = False
    
    def run(self):
        """Main thread loop for smooth cursor movement."""
        while self._running:
            with self._lock:
                active = self._active
                target_x = self._target_x
                target_y = self._target_y
                current_x = self._current_x
                current_y = self._current_y
            
            if active and target_x is not None and target_y is not None and current_x is not None and current_y is not None:
                # Calculate distance to target
                distance = math.hypot(target_x - current_x, target_y - current_y)
                
                # Jitter filtering: ignore tiny movements
                if distance / self.screen_diagonal > config.JITTER_THRESHOLD:
                    # More direct movement - less smoothing for better responsiveness
                    step = max(2.0, distance / config.MOVEMENT_STEP_DIVISOR)  # Minimum step of 2px
                    dx = target_x - current_x
                    dy = target_y - current_y
                    move_distance = min(step, distance)
                    
                    if distance > 0:
                        move_x = current_x + (dx / distance) * move_distance
                        move_y = current_y + (dy / distance) * move_distance
                        
                        try:
                            pyautogui.moveTo(int(move_x), int(move_y))
                            with self._lock:
                                self._current_x = int(move_x)
                                self._current_y = int(move_y)
                        except Exception:
                            pass
                
                time.sleep(0.0)  # Maximum responsiveness
            else:
                # Sleep when inactive
                time.sleep(0.01)


def perform_click(now: float, last_click_time: float, intent_engine: Optional[IntentEngine] = None) -> float:
    """
    Perform a left mouse click with assistance - snaps to nearby targets if available.
    
    Args:
        now: Current timestamp
        last_click_time: Timestamp of last click
        intent_engine: Optional intent engine for click assistance
        
    Returns:
        Updated last_click_time (now if click was performed, unchanged otherwise)
    """
    if (now - last_click_time) >= config.CLICK_COOLDOWN:
        # Click assistance: snap to nearest target if close enough
        if intent_engine and config.INTENT_ATTRACTION_STRENGTH > 0:
            try:
                current_x, current_y = pyautogui.position()
                # Find nearest target
                best_target = None
                min_distance = config.INTENT_MAX_DISTANCE
                
                for target in intent_engine.targets:
                    distance = target.distance_to(current_x, current_y)
                    if distance < min_distance and distance <= target.radius * 1.5:
                        min_distance = distance
                        best_target = target
                
                # Snap to target if found
                if best_target:
                    pyautogui.moveTo(int(best_target.x), int(best_target.y), duration=0.1)
                    time.sleep(0.05)  # Small delay for smooth snap
            except Exception:
                pass  # If assistance fails, just click normally
        
        pyautogui.click()
        return now
    return last_click_time


def perform_scroll(amount: float, screen_height: int):
    """
    Perform vertical scrolling.
    
    Args:
        amount: Scroll amount (positive = down, negative = up) in normalized coordinates
        screen_height: Screen height in pixels
    """
    # Calculate scroll pixels with improved sensitivity
    scroll_pixels = int(amount * screen_height * config.SCROLL_SENSITIVITY)
    
    # Ensure minimum scroll amount for better responsiveness
    if abs(scroll_pixels) < 1:
        scroll_pixels = 1 if scroll_pixels > 0 else -1
    
    if scroll_pixels != 0:
        try:
            pyautogui.scroll(scroll_pixels)
        except Exception:
            pass
