"""
Context-aware intent engine for smart cursor control.
Detects UI targets and applies magnetic attraction to help cursor land on useful elements.
"""

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
from collections import deque

import pyautogui
import config

# Screen analyzer removed - not used
SCREEN_ANALYZER_AVAILABLE = False


@dataclass
class UITarget:
    """
    Represents a potential click target on screen.
    
    Attributes:
        x: Center X coordinate in screen pixels
        y: Center Y coordinate in screen pixels
        radius: Attraction radius in pixels
        priority: Base priority score (0.0 to 1.0)
        target_type: Type of target (e.g., 'button', 'icon', 'zone')
        confidence: Detection confidence (0.0 to 1.0)
    """
    x: float
    y: float
    radius: float
    priority: float = 1.0
    target_type: str = "unknown"
    confidence: float = 1.0
    
    def distance_to(self, x: float, y: float) -> float:
        """Calculate Euclidean distance from point to target center."""
        dx = self.x - x
        dy = self.y - y
        return math.sqrt(dx * dx + dy * dy)
    
    def is_within_radius(self, x: float, y: float) -> bool:
        """Check if point is within attraction radius."""
        return self.distance_to(x, y) <= self.radius


class IntentEngine:
    """
    Context-aware intent engine that detects UI targets and applies magnetic attraction.
    
    Tracks cursor movement patterns and intelligently guides the cursor toward
    likely targets (buttons, icons, clickable zones) when confidence is high.
    """
    
    def __init__(self, screen_width: int, screen_height: int):
        """
        Initialize the intent engine.
        
        Args:
            screen_width: Screen width in pixels
            screen_height: Screen height in pixels
        """
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.screen_diagonal = math.hypot(screen_width, screen_height)
        
        # Current targets
        self.targets: List[UITarget] = []
        
        # Cursor movement history for velocity calculation
        self.cursor_history: deque = deque(maxlen=10)  # Last 10 positions with timestamps
        self.last_update_time: float = 0.0
        
        # Performance optimization: cache calculations
        self._cached_velocity: Optional[Tuple[float, float]] = None
        self._cached_direction: Optional[Tuple[float, float]] = None
        self._cache_timestamp: float = 0.0
        self._cache_valid_duration: float = 0.016  # ~1 frame at 60fps
        
        # Configuration
        self.attraction_strength: float = config.INTENT_ATTRACTION_STRENGTH
        self.min_confidence: float = config.INTENT_MIN_CONFIDENCE
        self.max_attraction_distance: float = config.INTENT_MAX_DISTANCE
        
        # State
        self.enabled: bool = True
    
    def update_targets(self):
        """
        Update the list of UI targets.
        This method should be called periodically to refresh target detection.
        
        Uses screen analyzer for real object detection if available,
        otherwise falls back to heuristic detection.
        """
        # Use heuristic detection only (screen analyzer removed)
        self.targets = self._detect_targets_heuristic()
    
    def _detect_targets_heuristic(self) -> List[UITarget]:
        """
        Heuristic-based target detection.
        
        Detects potential clickable targets using simple heuristics:
        - Screen corners (common UI placement)
        - Screen edges (toolbars, menus)
        - Center regions (common button placement)
        
        Returns:
            List of detected UITarget objects
        """
        targets = []
        
        # Detect screen corners (common for close buttons, menus)
        corner_radius = min(self.screen_width, self.screen_height) * 0.05
        corners = [
            (corner_radius, corner_radius),  # Top-left
            (self.screen_width - corner_radius, corner_radius),  # Top-right
            (corner_radius, self.screen_height - corner_radius),  # Bottom-left
            (self.screen_width - corner_radius, self.screen_height - corner_radius),  # Bottom-right
        ]
        
        for x, y in corners:
            targets.append(UITarget(
                x=x,
                y=y,
                radius=corner_radius * 1.5,
                priority=0.6,
                target_type="corner",
                confidence=0.5
            ))
        
        # Detect screen edges (toolbars, taskbars)
        edge_margin = min(self.screen_width, self.screen_height) * 0.02
        edge_targets = [
            # Top edge
            (self.screen_width / 2, edge_margin),
            # Bottom edge
            (self.screen_width / 2, self.screen_height - edge_margin),
            # Left edge
            (edge_margin, self.screen_height / 2),
            # Right edge
            (self.screen_width - edge_margin, self.screen_height / 2),
        ]
        
        for x, y in edge_targets:
            targets.append(UITarget(
                x=x,
                y=y,
                radius=corner_radius,
                priority=0.4,
                target_type="edge",
                confidence=0.3
            ))
        
        # Detect center region (common for dialog buttons, main actions)
        center_radius = min(self.screen_width, self.screen_height) * 0.1
        targets.append(UITarget(
            x=self.screen_width / 2,
            y=self.screen_height / 2,
            radius=center_radius,
            priority=0.5,
            target_type="center",
            confidence=0.4
        ))
        
        return targets
    
    def _calculate_velocity(self) -> Tuple[float, float]:
        """
        Calculate current cursor velocity from movement history.
        
        Returns:
            Tuple of (velocity_x, velocity_y) in pixels per second
        """
        if len(self.cursor_history) < 2:
            return (0.0, 0.0)
        
        # Get most recent positions
        recent = list(self.cursor_history)[-5:]  # Use last 5 positions
        if len(recent) < 2:
            return (0.0, 0.0)
        
        # Calculate velocity from first to last
        first_pos, first_time = recent[0]
        last_pos, last_time = recent[-1]
        
        dt = last_time - first_time
        if dt <= 0:
            return (0.0, 0.0)
        
        dx = last_pos[0] - first_pos[0]
        dy = last_pos[1] - first_pos[1]
        
        velocity_x = dx / dt
        velocity_y = dy / dt
        
        return (velocity_x, velocity_y)
    
    def _calculate_movement_direction(self, x: float, y: float) -> Tuple[float, float]:
        """
        Calculate normalized movement direction vector.
        
        Args:
            x: Current X position
            y: Current Y position
            
        Returns:
            Normalized direction vector (dx, dy)
        """
        if len(self.cursor_history) < 2:
            return (0.0, 0.0)
        
        prev_pos, _ = self.cursor_history[-2]
        dx = x - prev_pos[0]
        dy = y - prev_pos[1]
        
        distance = math.sqrt(dx * dx + dy * dy)
        if distance == 0:
            return (0.0, 0.0)
        
        return (dx / distance, dy / distance)
    
    def _score_target(
        self,
        target: UITarget,
        cursor_x: float,
        cursor_y: float,
        velocity_x: float,
        velocity_y: float,
        direction_x: float,
        direction_y: float
    ) -> float:
        """
        Calculate intent score for a target.
        
        Higher score = more likely the user intends to click this target.
        
        Scoring factors:
        1. Distance (closer = higher score)
        2. Movement direction (moving toward = higher score)
        3. Velocity (moving fast toward = higher score)
        4. Base priority
        5. Detection confidence
        
        Args:
            target: UITarget to score
            cursor_x: Current cursor X position
            cursor_y: Current cursor Y position
            velocity_x: Current velocity X component
            velocity_y: Current velocity Y component
            direction_x: Movement direction X component
            direction_y: Movement direction Y component
            
        Returns:
            Score from 0.0 to 1.0+
        """
        # Distance factor (exponential decay)
        distance = target.distance_to(cursor_x, cursor_y)
        if distance > self.max_attraction_distance:
            return 0.0
        
        # Normalize distance to [0, 1] within max_attraction_distance
        normalized_distance = min(1.0, distance / self.max_attraction_distance)
        distance_score = math.exp(-normalized_distance * 3.0)  # Exponential decay
        
        # Direction factor (dot product of movement direction and target direction)
        if distance > 0:
            target_dx = (target.x - cursor_x) / distance
            target_dy = (target.y - cursor_y) / distance
            
            # Dot product: 1.0 = moving directly toward, -1.0 = moving away
            direction_dot = direction_x * target_dx + direction_y * target_dy
            direction_score = max(0.0, direction_dot)  # Only positive (moving toward)
        else:
            direction_score = 1.0  # Already at target
        
        # Velocity factor (faster movement = more intentional)
        speed = math.sqrt(velocity_x * velocity_x + velocity_y * velocity_y)
        max_speed = self.screen_diagonal * 2.0  # Reasonable max speed (2x diagonal per second)
        normalized_speed = min(1.0, speed / max_speed)
        velocity_score = normalized_speed * 0.3 + 0.7  # Boost for movement, but not required
        
        # Combined score
        score = (
            distance_score * 0.4 +           # Distance is most important
            direction_score * 0.3 +         # Direction matters
            velocity_score * 0.1 +           # Velocity is a bonus
            target.priority * 0.1 +         # Base priority
            target.confidence * 0.1         # Detection confidence
        )
        
        return score
    
    def adjust_cursor_position(
        self,
        target_x: float,
        target_y: float
    ) -> Tuple[float, float]:
        """
        Adjust cursor position based on detected UI targets and intent.
        
        If a target has high enough score, apply magnetic attraction toward it.
        
        Args:
            target_x: Desired cursor X position (from gesture tracking)
            target_y: Desired cursor Y position (from gesture tracking)
            
        Returns:
            Adjusted (x, y) position with attraction applied
        """
        if not self.enabled or not self.targets:
            return (target_x, target_y)
        
        # Update cursor history
        now = time.time()
        self.cursor_history.append(((target_x, target_y), now))
        self.last_update_time = now
        
        # Calculate movement metrics (with caching for performance)
        if config.ENABLE_INTENT_CACHE and (now - self._cache_timestamp) < self._cache_valid_duration:
            # Use cached values
            velocity_x, velocity_y = self._cached_velocity or (0.0, 0.0)
            direction_x, direction_y = self._cached_direction or (0.0, 0.0)
        else:
            # Calculate fresh values
            velocity_x, velocity_y = self._calculate_velocity()
            direction_x, direction_y = self._calculate_movement_direction(target_x, target_y)
            # Cache for next frame
            self._cached_velocity = (velocity_x, velocity_y)
            self._cached_direction = (direction_x, direction_y)
            self._cache_timestamp = now
        
        # Score all targets (early exit optimization)
        scored_targets = []
        best_score_so_far = 0.0
        for target in self.targets:
            # Quick distance check first (cheaper than full scoring)
            distance = target.distance_to(target_x, target_y)
            if distance > self.max_attraction_distance:
                continue
            
            score = self._score_target(
                target, target_x, target_y,
                velocity_x, velocity_y,
                direction_x, direction_y
            )
            if score >= self.min_confidence:
                scored_targets.append((target, score))
                best_score_so_far = max(best_score_so_far, score)
        
        if not scored_targets:
            return (target_x, target_y)
        
        # Find best target (highest score)
        best_target, best_score = max(scored_targets, key=lambda x: x[1])
        
        # Calculate attraction
        distance = best_target.distance_to(target_x, target_y)
        if distance > best_target.radius:
            # Too far, no attraction
            return (target_x, target_y)
        
        # Calculate attraction strength based on score and distance
        # Higher score = stronger attraction
        # Closer to target = stronger attraction
        normalized_distance = distance / best_target.radius
        # Use stronger attraction curve for more noticeable effect
        distance_factor = 1.0 - (normalized_distance * 0.7)  # More aggressive distance falloff
        attraction_factor = best_score * self.attraction_strength * distance_factor
        
        # Apply attraction (interpolate toward target)
        adjusted_x = target_x + (best_target.x - target_x) * attraction_factor
        adjusted_y = target_y + (best_target.y - target_y) * attraction_factor
        
        return (adjusted_x, adjusted_y)
    
    def set_enabled(self, enabled: bool):
        """Enable or disable the intent engine."""
        self.enabled = enabled
    
    def clear_history(self):
        """Clear cursor movement history."""
        self.cursor_history.clear()

