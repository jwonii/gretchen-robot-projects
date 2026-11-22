#!/usr/bin/env python3
#
# Head-pose teleoperation for the Gretchen robot
#
# A laptop webcam tracks the operator's face with MediaPipe FaceMesh,
# estimates head yaw/pitch with solvePnP, and steers Gretchen's head
# so that it looks where the operator is looking.
# Press any key (with an OpenCV window focused) to exit.
#
import argparse
import cv2
import numpy as np
import time
import math
import mediapipe as mp

from gretchen.robot import Robot

# ---------- helpers ----------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def ema(prev, new, alpha):
    return alpha * new + (1 - alpha) * prev

def rvec_to_euler(rvec):
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0,0]*R[0,0] + R[1,0]*R[1,0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(R[2,1], R[2,2])
        yaw   = math.atan2(-R[2,0], sy)
        roll  = math.atan2(R[1,0], R[0,0])
    else:
        pitch = math.atan2(-R[1,2], R[1,1])
        yaw   = math.atan2(-R[2,0], sy)
        roll  = 0.0
    return pitch, yaw, roll

def gretchen_look_at_pixel(robot, u, v):
    x, y, z = robot.convert2d_3d(u, v)

    c_theta0, c_theta1 = robot.getPosition()
    H0, H1, H2 = robot.forwardKinematics(c_theta0, c_theta1, delta0=0.15, delta1=0, delta2=0.5)
    robot_H = H0 @ H1 @ H2

    x, y, z = robot.convert3d_3d(x, y, z, robot_H)
    robot.lookatpoint(x, y, z)

def parse_args():
    parser = argparse.ArgumentParser(description="Steer Gretchen's head with your own head pose")
    parser.add_argument("--motor", default="/dev/grt_motor",
                        help="Gretchen motor device (e.g. /dev/grt_motor, /dev/tty.usbserial-XXXX, COM4)")
    parser.add_argument("--camera", default="0",
                        help="Gretchen camera device (e.g. /dev/grt_cam or an index such as 0)")
    parser.add_argument("--controller-cam", type=int, default=1,
                        help="OpenCV index of the laptop webcam that watches the operator")
    return parser.parse_args()


def device_arg(value):
    """Return an int for numeric camera indices, otherwise the device path."""
    return int(value) if value.isdigit() else value


# ---------- main ----------
def main():
    args = parse_args()

    # Gretchen
    robot = Robot(args.motor, device_arg(args.camera))
    gcam = robot.camera
    robot.start()

    # Laptop camera (controller)
    cap = cv2.VideoCapture(args.controller_cam)
    if not cap.isOpened():
        raise RuntimeError("Cannot open laptop camera. Try a different --controller-cam index (0/1).")

    # Gretchen frame size (assume 640x480 as in your click example)
    GRETCHEN_W, GRETCHEN_H = 640, 480
    CENTER_U, CENTER_V = GRETCHEN_W // 2, GRETCHEN_H // 2

    # For solvePnP (pose estimation)
    ret, lframe = cap.read()
    if not ret:
        raise RuntimeError("Cannot read from laptop camera.")
    lh, lw = lframe.shape[:2]
    f = 0.85 * lw
    cx, cy = lw / 2, lh / 2
    camera_matrix = np.array([[f, 0, cx],
                              [0, f, cy],
                              [0, 0, 1]], dtype=np.double)
    dist_coeffs = np.zeros((4, 1))

    model_points = np.array([
        (   0.0,    0.0,    0.0),   # nose tip
        (   0.0, -330.0,  -65.0),   # chin
        (-225.0,  170.0, -135.0),   # left eye outer corner
        ( 225.0,  170.0, -135.0),   # right eye outer corner
        (-150.0, -150.0, -125.0),   # left mouth corner
        ( 150.0, -150.0, -125.0),   # right mouth corner
    ], dtype=np.double)

    NOSE = 1
    CHIN = 152
    LEYE = 33
    REYE = 263
    LMOU = 61
    RMOU = 291

    # Control tuning
    # yaw/pitch (radians) -> pixel offset
    PIX_PER_RAD_YAW = 240     # tuning knob: larger = more sensitive
    PIX_PER_RAD_PITCH = 200

    ALPHA = 0.25              # smoothing
    filtered_u = float(CENTER_U)
    filtered_v = float(CENTER_V)

    last_send = 0.0
    SEND_HZ = 15  # throttle: do not flood the robot with commands

    mp_face = mp.solutions.face_mesh

    cv2.namedWindow("Controller (Laptop)")
    cv2.namedWindow("Gretchen View")

    with mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            # 1) Laptop controller frame
            ret, lframe = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(lframe, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            target_u, target_v = CENTER_U, CENTER_V

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark

                def to_xy(idx):
                    return (lm[idx].x * lw, lm[idx].y * lh)

                image_points = np.array([
                    to_xy(NOSE),
                    to_xy(CHIN),
                    to_xy(LEYE),
                    to_xy(REYE),
                    to_xy(LMOU),
                    to_xy(RMOU),
                ], dtype=np.double)

                ok, rvec, tvec = cv2.solvePnP(
                    model_points, image_points, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )

                if ok:
                    pitch, yaw, roll = rvec_to_euler(rvec)

                    # Head pose -> gretchen target pixel
                    # (signs may need flipping depending on conventions)
                    target_u = int(CENTER_U + yaw * PIX_PER_RAD_YAW)
                    target_v = int(CENTER_V + pitch * PIX_PER_RAD_PITCH)

                    # clamp into image
                    target_u = clamp(target_u, 0, GRETCHEN_W - 1)
                    target_v = clamp(target_v, 0, GRETCHEN_H - 1)

                    # debug text
                    yd, pd = np.degrees([yaw, pitch])
                    cv2.putText(lframe, f"yaw:{yd:+.1f} pitch:{pd:+.1f}",
                                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            # smoothing u,v
            filtered_u = ema(filtered_u, target_u, ALPHA)
            filtered_v = ema(filtered_v, target_v, ALPHA)

            # 2) Send command to Gretchen (throttle)
            now = time.time()
            if now - last_send > (1.0 / SEND_HZ):
                gretchen_look_at_pixel(robot, int(filtered_u), int(filtered_v))
                last_send = now

            # 3) Gretchen view
            retg, gimg, ts = gcam.getImage()
            if retg and gimg is not None:
                # gimg is likely RGB; convert for display
                gview = cv2.cvtColor(gimg, cv2.COLOR_RGB2BGR)
                cv2.circle(gview, (int(filtered_u), int(filtered_v)), 10, (0,0,255), 2)
                cv2.imshow("Gretchen View", gview)

            cv2.imshow("Controller (Laptop)", lframe)

            key = cv2.waitKey(1)
            if key > 0:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
