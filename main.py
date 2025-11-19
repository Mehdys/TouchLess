"""
Main application loop for TouchLess.
Simple, clean mouse control with gestures.
"""

import cv2
import time
import pyautogui

import config
from hand_tracking import HandTracker
from gestures import GestureState, ControlMode, process_gestures
from control import CursorMovementThread, perform_click, perform_scroll


def main():
    """Main application entry point."""
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    tracker = None
    movement_thread = None
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    
    # Configure PyAutoGUI
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0
    
    try:
        # Initialize components
        tracker = HandTracker()
        screen_w, screen_h = pyautogui.size()
        gesture_state = GestureState()
        
        # Initialize cursor movement thread
        movement_thread = CursorMovementThread(screen_w, screen_h)
        movement_thread.start()
        
        print("🖐 TouchLess - Direct Mouse Control")
        print("=" * 50)
        print("GESTURES:")
        print("  1. ACTIVATE: Long pinch (thumb+index held ~0.7s)")
        print("  2. MOVE: Point your INDEX FINGER - cursor follows directly")
        print("  3. CLICK: Quick pinch (thumb+index touch briefly)")
        print("  4. SCROLL: Ring finger + thumb, move up/down")
        print()
        print("IMPROVEMENTS (inspired by handTrack):")
        print("  ✓ Absolute hand tracking with camera-to-screen mapping")
        print("  ✓ Dynamic mouse steps for low FPS compensation")
        print("  ✓ Advanced click detection with hand size monitoring")
        print("  ✓ Smart hand presence detection (single hand only)")
        print()
        print("Press 'q' to quit")
        print("=" * 50)
        
        frame_count = 0
        fps_display_time = time.time()
        fps_counter = 0
        displayed_fps = 30.0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Failed to read frame from camera")
                break
            
            # Frame skipping for performance (if enabled)
            frame_count += 1
            if config.FRAME_SKIP > 0 and frame_count % (config.FRAME_SKIP + 1) != 0:
                # Skip this frame for processing but still show it
                cv2.imshow("TouchLess", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Mirror frame
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Process frame
            landmarks, annotated_frame = tracker.process_frame(frame)
            now = time.time()
            
            # Process gestures
            gesture_state, actions = process_gestures(gesture_state, landmarks, now)
            
            # Handle mode toggle
            if actions['events']['toggle_mode']:
                mode_str = "ACTIVE" if gesture_state.mode == ControlMode.ACTIVE else "IDLE"
                print(f"🔁 Mode: {mode_str}")
                movement_thread.set_active(gesture_state.mode == ControlMode.ACTIVE)
            
            # Handle click
            if actions['events']['short_pinch'] and gesture_state.mode == ControlMode.ACTIVE:
                gesture_state.last_click_time = perform_click(now, gesture_state.last_click_time, movement_thread.intent_engine)
                if gesture_state.last_click_time == now:
                    print("🖱️ Click")
            
            # Handle scroll (perform continuously while scroll gesture is active)
            if gesture_state.mode == ControlMode.ACTIVE and gesture_state.scroll_active:
                scroll_amount = actions['scroll_amount']
                if abs(scroll_amount) > 0.0:
                    perform_scroll(scroll_amount, screen_h)
            
            # Control mouse movement with smart hand presence detection (inspired by handTrack)
            if gesture_state.mode == ControlMode.ACTIVE and actions['index_pos'] is not None:
                index_x, index_y = actions['index_pos']
                movement_thread.update_target(index_x, index_y)
                movement_thread.set_active(True)  # Ensure thread is active when hand is detected
            elif landmarks is None:
                # Smart hand presence detection: auto-disable when no hand detected
                # (inspired by handTrack - prevents accidental control)
                movement_thread.set_active(False)
                # Optionally: could auto-switch to IDLE mode after timeout, but keeping current behavior
            
            # Draw HUD
            display_frame = annotated_frame.copy()
            
            if landmarks:
                # Draw index finger
                index_pos = landmarks[config.INDEX_FINGER_TIP_ID]
                x_px = int(index_pos[0] * w)
                y_px = int(index_pos[1] * h)
                cv2.circle(display_frame, (x_px, y_px), 8, (0, 0, 255), -1)
                
                # Draw scroll indicator
                if gesture_state.scroll_active:
                    cv2.putText(display_frame, "SCROLL", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Draw mode
            mode_text = "ACTIVE" if gesture_state.mode == ControlMode.ACTIVE else "IDLE"
            mode_color = (0, 255, 0) if gesture_state.mode == ControlMode.ACTIVE else (0, 0, 255)
            cv2.putText(display_frame, f"Mode: {mode_text}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)
            
            # Display FPS (inspired by handTrack - shows performance)
            fps_counter += 1
            if time.time() - fps_display_time >= 1.0:
                displayed_fps = fps_counter
                fps_counter = 0
                fps_display_time = time.time()
            
            # Get FPS from movement thread if available
            if hasattr(movement_thread, 'current_fps'):
                displayed_fps = movement_thread.current_fps
            
            fps_text = f"FPS: {int(displayed_fps)}"
            fps_color = (0, 255, 255) if displayed_fps >= config.LOW_FPS_THRESHOLD else (0, 165, 255)  # Yellow if good, orange if low
            cv2.putText(display_frame, fps_text, (10, display_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
            
            # Show frame
            cv2.imshow("TouchLess", display_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 Shutting down")
                break
    
    except KeyboardInterrupt:
        print("\n👋 Shutting down...")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Cleanup
        if movement_thread:
            movement_thread.stop()
            movement_thread.join(timeout=1.0)
        if tracker:
            tracker.close()
        if cap:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
