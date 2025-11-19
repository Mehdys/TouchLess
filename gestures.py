"""
Gesture detection and state management.
Simple, clean gesture recognition: activate, click, scroll.
"""

import time
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, Tuple

import config


class ControlMode(Enum):
    """Application control mode."""
    IDLE = "IDLE"  # Mouse control disabled
    ACTIVE = "ACTIVE"  # Mouse control enabled


@dataclass
class GestureState:
    """Tracks the current state of gesture detection."""
    mode: ControlMode = ControlMode.IDLE
    pinch_active: bool = False
    pinch_start_time: Optional[float] = None
    last_click_time: float = 0.0
    last_mode_toggle_time: float = 0.0  # Track last mode toggle to prevent accidental toggles
    scroll_active: bool = False
    scroll_amount: float = 0.0
    previous_middle_y: Optional[float] = None


def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two 2D points."""
    dx = point1[0] - point2[0]
    dy = point1[1] - point2[1]
    return math.sqrt(dx * dx + dy * dy)


def calculate_hand_size(landmarks: list[Tuple[float, float]]) -> float:
    """Calculate hand size as distance from wrist to middle finger tip."""
    if not landmarks or len(landmarks) <= config.MIDDLE_FINGER_TIP_ID:
        return 0.1
    
    wrist = landmarks[config.WRIST_ID]
    middle_tip = landmarks[config.MIDDLE_FINGER_TIP_ID]
    return calculate_distance(wrist, middle_tip)


def process_gestures(
    state: GestureState,
    landmarks: list[Tuple[float, float]],
    now: float
) -> Tuple[GestureState, Dict[str, Any]]:
    """
    Process hand landmarks and update gesture state.
    Returns: (updated_state, actions_dict)
    """
    # Create new state
    new_state = GestureState(
        mode=state.mode,
        pinch_active=state.pinch_active,
        pinch_start_time=state.pinch_start_time,
        last_click_time=state.last_click_time,
        last_mode_toggle_time=state.last_mode_toggle_time,
        scroll_active=state.scroll_active,
        scroll_amount=0.0,
        previous_middle_y=state.previous_middle_y,
    )
    
    events = {
        'toggle_mode': False,
        'short_pinch': False,
    }
    
    index_pos = None
    
    if not landmarks:
        # No hand detected, reset states
        new_state.pinch_active = False
        new_state.pinch_start_time = None
        new_state.scroll_active = False
        new_state.previous_middle_y = None
    else:
        # Get finger positions
        thumb_pos = landmarks[config.THUMB_TIP_ID]
        index_pos = landmarks[config.INDEX_FINGER_TIP_ID]
        middle_pos = landmarks[config.MIDDLE_FINGER_TIP_ID]
        
        # Calculate adaptive threshold based on hand size
        hand_size = calculate_hand_size(landmarks)
        adaptive_threshold = config.PINCH_THRESHOLD * hand_size
        
        # Check gestures
        index_thumb_distance = calculate_distance(thumb_pos, index_pos)
        middle_thumb_distance = calculate_distance(thumb_pos, middle_pos)
        
        is_index_pinch = index_thumb_distance < adaptive_threshold
        is_middle_pinch = middle_thumb_distance < adaptive_threshold
        
        # Handle scroll (middle finger + thumb)
        if is_middle_pinch and new_state.mode == ControlMode.ACTIVE:
            if not new_state.scroll_active:
                new_state.scroll_active = True
                new_state.previous_middle_y = middle_pos[1]
                new_state.scroll_amount = 0.0
            else:
                if new_state.previous_middle_y is not None:
                    delta_y = middle_pos[1] - new_state.previous_middle_y
                    # More responsive scrolling - accumulate all movement
                    if abs(delta_y) > config.SCROLL_THRESHOLD:
                        new_state.scroll_amount = delta_y * 1.5  # Amplify for better responsiveness
                    else:
                        # Small movements also contribute
                        new_state.scroll_amount = delta_y * 1.0
                new_state.previous_middle_y = middle_pos[1]
        else:
            new_state.scroll_active = False
            new_state.previous_middle_y = None
            new_state.scroll_amount = 0.0
        
        # Handle index+thumb pinch (click, toggle mode)
        if is_index_pinch and not new_state.pinch_active:
            # Pinch just started
            new_state.pinch_active = True
            new_state.pinch_start_time = now
            
        elif not is_index_pinch and new_state.pinch_active:
            # Pinch just ended
            if new_state.pinch_start_time is not None:
                duration = now - new_state.pinch_start_time
                
                if duration >= config.LONG_PINCH_DURATION:
                    # Long pinch: toggle mode (with cooldown to prevent accidental toggles)
                    time_since_last_toggle = now - new_state.last_mode_toggle_time
                    if time_since_last_toggle >= config.MODE_TOGGLE_COOLDOWN:
                        new_state.mode = ControlMode.ACTIVE if new_state.mode == ControlMode.IDLE else ControlMode.IDLE
                        new_state.last_mode_toggle_time = now
                        events['toggle_mode'] = True
                else:
                    # Short pinch: click (only in ACTIVE mode)
                    if new_state.mode == ControlMode.ACTIVE:
                        events['short_pinch'] = True
            
            # Reset pinch state
            new_state.pinch_active = False
            new_state.pinch_start_time = None
    
    # Build actions dictionary
    actions = {
        'mode': new_state.mode,
        'index_pos': index_pos,
        'scroll_amount': new_state.scroll_amount if new_state.scroll_active else 0.0,
        'events': events,
    }
    
    return new_state, actions
