#!/usr/bin/env python3
#
# First Steps in Programming a Humanoid AI Robot
#
# Detect and track a ball
# Press a key to exit program (with camera window focused)
#
# Click on the ball in the camera window to pick its color; Gretchen's head
# then follows the largest detected circle of that color.
#

# Import required modules
import argparse
import cv2
from ball_detector import BallDetector
from gretchen.robot import Robot

def parse_args():
    parser = argparse.ArgumentParser(description="Track a colored ball with Gretchen's head")
    parser.add_argument("--motor", default="/dev/grt_motor",
                        help="Gretchen motor device (e.g. /dev/grt_motor, /dev/tty.usbserial-XXXX, COM4)")
    parser.add_argument("--camera", default="0",
                        help="Gretchen camera device (e.g. /dev/grt_cam or an index such as 0)")
    return parser.parse_args()


def main():
    args = parse_args()
    camera_arg = int(args.camera) if args.camera.isdigit() else args.camera
    robot = Robot(args.motor, camera_arg)
    camera = robot.camera
    robot.start()

    # Initalize ball detector
    ball_detector = BallDetector()

    cv2.namedWindow("Frame")
    cv2.setMouseCallback("Frame", ball_detector.onMouse)

    # Loop
    while True:
        # Get image from camera
        ret, img, timestamp = camera.getImage()

        # Run ball detector on image
        (img, center) = ball_detector.detect(img)



        
        # Print 2d coordinates of clicked pixel (y/x on image)
        if center is not None:
            (u,v) = center
            print("Image:         ({}, {})".format(u,v))

            # Convert the 2d coordinates to 3d coordinates in camera frame
            # and print the result
            (x,y,z) = robot.convert2d_3d(u,v)
            print("Camera frame: ({}, {}, {})".format(x,y,z))

            # The robot homography is need for convert3d_3d.
            # We use the current robot position to compute the robot homography
            c_theta0, c_theta1 = robot.getPosition()
            H0, H1, H2 = robot.forwardKinematics(c_theta0, c_theta1, delta0 = 0.15, delta1 = 0, delta2 = 0.5)
            robot_H = H0 @ H1 @ H2


            # Convert the 3d coordinates from the camera frame into
            # Gretchen's frame using a transformatio matrix, then
            # print the result and have Gretchen look at that point
            (x,y,z) = robot.convert3d_3d(x,y,z, robot_H)
            print ("Robot frame:  ({}, {}, {})".format(x,y,z))
            robot.lookatpoint(x,y,z)




        # print(center)

        # Display image
        cv2.imshow("Frame", img)

        # Exit loop if key was pressed
        key = cv2.waitKey(1)
        if key > 0:
            break


#
# Program entry point when started directly
#
if __name__ == '__main__':
    main()
