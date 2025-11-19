# 🖐 TouchLess - Gesture-Based Mouse Control

<div align="center">

**Control your computer mouse with hand gestures through your webcam**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-orange.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-red.svg)](https://mediapipe.dev/)

</div>

---

## ✨ Features

- 🎯 **Intuitive Gesture Control** - Point your finger to move the cursor
- 🖱️ **Easy Clicking** - Quick pinch gesture with click assistance
- 📜 **Natural Scrolling** - Scroll with middle finger movement
- 🧠 **Smart Assistance** - ML-powered smooth movement and target attraction
- ⚡ **Real-time Performance** - Smooth, responsive control with minimal lag
- 🎨 **Edge Amplification** - Reach screen edges without moving your hand to camera limits

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Webcam
- macOS, Linux, or Windows

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/TouchLess.git
   cd TouchLess
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Run

```bash
python main.py
```

Press `q` to quit.

---

## 🎮 Gestures

| Gesture | Action | Description |
|---------|--------|-------------|
| **Long Pinch** (0.7s) | Toggle Mode | Hold thumb and index finger together for 0.7 seconds to toggle between ACTIVE/IDLE mode |
| **Point Index Finger** | Move Cursor | Point your index finger - cursor follows your finger movement |
| **Quick Pinch** | Click | Briefly touch thumb and index finger to perform a left click |
| **Middle Finger + Thumb** | Scroll | Hold middle finger and thumb, move up/down to scroll |

### Visual Guide

```
ACTIVE Mode (Green):  Mouse control enabled
IDLE Mode (Red):      Mouse control disabled

Long Pinch → Toggle between modes
Quick Pinch → Click (only in ACTIVE mode)
```

---

## 🧠 Smart Features

### Machine Learning Smoothing
- **Predictive Movement**: Anticipates your motion for smoother cursor movement
- **Jitter Reduction**: Filters out unwanted micro-movements
- **Adaptive Smoothing**: Adjusts based on movement speed

### Click Assistance
- **Target Attraction**: Cursor is gently attracted to clickable targets (corners, edges, buttons)
- **Auto-Snap**: When clicking, cursor automatically snaps to nearest target if close
- **Easy Clicking**: No need for pixel-perfect precision

### Edge Amplification
- **Smart Mapping**: Non-linear mapping allows reaching screen edges with less hand movement
- **Comfortable Range**: Use your natural hand movement range without stretching

---

## ⚙️ Configuration

All settings are in `config.py`. Key parameters:

```python
# ML Smoothing (for fluid movement)
ML_ENABLED = True
ML_SMOOTHING_FACTOR = 0.2  # 20% prediction, 80% direct

# Click Assistance
INTENT_ATTRACTION_STRENGTH = 0.3  # 0.0 = off, 1.0 = strong
INTENT_MAX_DISTANCE = 300.0  # pixels

# Edge Amplification
EDGE_AMPLIFICATION = 2.5  # Higher = easier to reach edges

# Gesture Sensitivity
PINCH_THRESHOLD = 0.22
LONG_PINCH_DURATION = 0.7  # seconds
```

---

## 📁 Project Structure

```
TouchLess/
├── main.py              # Main application entry point
├── config.py            # Configuration settings
├── hand_tracking.py     # MediaPipe hand tracking
├── gestures.py          # Gesture detection and recognition
├── control.py           # Mouse control and cursor movement
├── intent_engine.py     # Smart target detection and attraction
├── ml_predictor.py      # ML-based cursor prediction
├── ml_advanced.py       # Advanced ML features (for future)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## 🔧 Troubleshooting

### Camera not detected
- Make sure your webcam is connected and not being used by another application
- Check camera permissions in system settings

### Hand not detected
- Ensure good lighting
- Keep your hand fully visible in the camera frame
- Try moving closer to the camera

### Cursor not moving smoothly
- Adjust `ML_SMOOTHING_FACTOR` in `config.py` (higher = smoother)
- Check that `ML_ENABLED = True`

### Clicking not working
- Make sure you're in ACTIVE mode (green indicator)
- Try a more deliberate pinch gesture
- Check `INTENT_ATTRACTION_STRENGTH` is > 0 for click assistance

---

## 🎯 Use Cases

- **Presentations**: Control your computer from a distance
- **Accessibility**: Alternative input method for users with mobility challenges
- **Gaming**: Unique input method for games
- **Productivity**: Hands-free mouse control while working
- **Demos**: Impressive gesture-based interface demonstrations

---

## 🛠️ Technology Stack

- **MediaPipe**: Hand landmark detection
- **OpenCV**: Camera capture and image processing
- **PyAutoGUI**: Mouse and keyboard control
- **NumPy**: Numerical computations
- **Machine Learning**: Linear regression for predictive movement

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub.

---

## 🙏 Acknowledgments

- [MediaPipe](https://mediapipe.dev/) for hand tracking
- [OpenCV](https://opencv.org/) for computer vision
- Inspired by handTrack and similar gesture control projects

---

<div align="center">

**Made with ❤️ for gesture-based computing**

⭐ Star this repo if you find it useful!

</div>
