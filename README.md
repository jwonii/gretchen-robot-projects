# Gretchen Robot Projects

Computer-vision projects for **Gretchen**, a small open-source humanoid robot head with a USB camera and two Dynamixel servos (pan and tilt). They were built in February 2026 for the course *First Steps in Programming a Humanoid AI Robot* (I.BA_RSEC).

| Project | What it does | Main techniques |
|---|---|---|
| [`head_pose_teleop/`](head_pose_teleop/) | Steers Gretchen's head with **your own head**: a laptop webcam tracks your face, and Gretchen looks where you look. | MediaPipe FaceMesh, solvePnP, Euler angles, EMA smoothing, rate-limited motor control |
| [`object_detection/`](object_detection/) | Live **YOLOv3** object detection on Gretchen's camera stream or a still image. | OpenCV DNN, non-maximum suppression, configurable thresholds and model files |
| [`face_tracking/`](face_tracking/) | Detects faces, estimates 3D **head pose**, and draws a landmark wireframe. | dlib 68-point landmarks, solvePnP, weighted history filter |
| [`ball_tracking/`](ball_tracking/) | Click a ball to pick its color; Gretchen's head then **follows the ball**. | HSV color thresholding, contour detection, 2D-to-3D projection, forward kinematics |

## How Gretchen looks at a point

All projects that move the head share the same pipeline:

1. Pick a target pixel `(u, v)` in Gretchen's 640×480 camera image.
2. `robot.convert2d_3d(u, v)` projects the pixel into a 3D point in the **camera frame**.
3. `robot.forwardKinematics(...)` builds the transform from the current servo angles, and `robot.convert3d_3d(...)` moves the point into the **robot frame**.
4. `robot.lookatpoint(x, y, z)` solves for pan and tilt angles and drives the servos.

## Requirements

- Python **3.10** (other 3.x versions may work, but the projects were tested on 3.10)
- A Gretchen robot connected over USB (camera and motor serial adapter)
- The `gretchen` driver library from the course (Apache-2.0). It depends on the ROBOTIS [DynamixelSDK](https://github.com/ROBOTIS-GIT/DynamixelSDK).

## Setup

```bash
python3.10 -m venv venv310
source venv310/bin/activate
pip install -r requirements.txt
```

Then install the `gretchen` driver library from the course materials:

```bash
pip install -e /path/to/gretchen/course_material/lib
```

### Model files (not stored in this repo)

They are too large for GitHub, so download them into the folders shown:

| File | Folder | Source |
|---|---|---|
| `yolov3.weights` (237 MB) | `object_detection/` | https://pjreddie.com/media/files/yolov3.weights |
| `shape_predictor_68_face_landmarks.dat` (95 MB) | `face_tracking/` | http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 (unzip with `bunzip2`) |

## Finding the device names

Every script that talks to the robot takes `--motor` and `--camera` options:

| OS | `--motor` | `--camera` |
|---|---|---|
| Linux (with the udev rule below) | `/dev/grt_motor` (default) | `/dev/grt_cam` |
| macOS | `/dev/tty.usbserial-XXXXXXXX` (run `ls /dev/tty.usbserial-*`) | `0` (default) |
| Windows | `COM4` (check Device Manager) | `0` |

On Linux, the udev rule in [`udev/55-cam-motor.rules`](udev/55-cam-motor.rules) creates the stable `/dev/grt_motor` and `/dev/grt_cam` names:

```bash
sudo cp udev/55-cam-motor.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

## Running

Press any key with an OpenCV window focused to quit.

```bash
# Head-pose teleoperation (laptop webcam index 1 watches you)
python head_pose_teleop/head_pose_teleop.py --motor /dev/tty.usbserial-XXXXXXXX --controller-cam 1

# YOLOv3 on a still image, then on Gretchen's live camera
python object_detection/live_detector.py -i path/to/image.jpg
python object_detection/live_detector.py --cam --motor /dev/tty.usbserial-XXXXXXXX --confidence 0.5

# Face pose estimation
cd face_tracking && python face_pose_tracking.py --motor /dev/tty.usbserial-XXXXXXXX

# Ball tracking: click the ball in the "Frame" window to choose its color
cd ball_tracking && python track_ball.py --motor /dev/tty.usbserial-XXXXXXXX
```

## Head-pose teleoperation in detail

`head_pose_teleop.py` is the main independent project:

- MediaPipe FaceMesh finds 6 landmarks (nose tip, chin, outer eye corners, mouth corners) in the laptop webcam image.
- `cv2.solvePnP` fits them to a generic 3D face model, and the rotation vector is converted to pitch, yaw and roll.
- Yaw and pitch are mapped to a target pixel in Gretchen's image (`PIX_PER_RAD_YAW`, `PIX_PER_RAD_PITCH`), clamped to the frame, and smoothed with an exponential moving average (`ALPHA`).
- Commands go to the motors at most `SEND_HZ` times per second so the serial bus isn't flooded.
- Two windows show the operator's view with yaw and pitch readouts and Gretchen's view with the current target.

Tuning constants are at the top of `main()`. If the head moves the wrong way, flip the sign of the yaw or pitch term.

## Credits

- The `face_tracking`, `ball_tracking` and `object_detection` scripts started as exercise templates from the course (Computer Systems and Platforms Laboratory, Seoul National University) and were completed and extended by me. `face_tracking/history.py` is the unmodified course helper.
- `yolov3.cfg`, `yolov3-tiny.cfg` and `yolov3.txt` (COCO class names) come from [Darknet](https://pjreddie.com/darknet/yolo/).
- The dlib 68-point landmark model is trained on the iBUG 300-W dataset, which is licensed for **non-commercial use only**.
