#!/usr/bin/env python3
#
# First Steps in Programming a Humanoid AI Robot
#
# Object detection with YOLOv3
# In this exercise, you learn how to perform object detection
# with YOLOv3 on Gretchen's video stream
#

# Import required modules
import cv2
import argparse
import numpy as np
import hashlib
import os

from gretchen.robot import Robot

#
# Default parameters for network
# (YOLOv3)
#
_HERE = os.path.dirname(os.path.abspath(__file__))
cfg_path = os.path.join(_HERE, "yolov3.cfg")
weight_path = os.path.join(_HERE, "yolov3.weights")
class_name_path = os.path.join(_HERE, "yolov3.txt")

classes = None
COLORS = None


def loadClasses(filename):
    """Load classes into 'classes' list and assign a random but stable color to each class."""
    global classes, COLORS

    # Load classes into an array
    try:
        with open(filename, "r") as file:
            classes = [line.strip() for line in file.readlines()]
    except EnvironmentError:
        print("Error: cannot load classes from '{}'.".format(filename))
        quit()

    # Assign a random (but constant) color to each class
    # Method: convert first 6 hex characters of md5 hash into RGB color values
    COLORS = []
    for c in classes:
        cstr = hashlib.md5(c.encode()).hexdigest()[0:6]
        rgb = tuple(int(cstr[i:i + 2], 16) for i in (0, 2, 4))
        COLORS.append(rgb)


def drawAnchorbox(frame, class_id, confidence, box):
    """
    Draw an anchorbox identified by `box' onto frame and label it with the class name and confidence.
    `box` is expected in (x1, y1, x2, y2) format.
    """
    global classes, COLORS

    conf_str = "{:.2f}".format(confidence).lstrip("0")
    label = "{:s} ({:s})".format(classes[class_id], conf_str)
    color = COLORS[class_id]

    # Make sure we do not print outside the top/left corner of the window
    lx = max(box[0] + 5, 0)
    ly = max(box[1] + 15, 0)

    # 3D "shadow" effect
    cv2.rectangle(frame, box, color, 2)
    cv2.putText(frame, label, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def _resolve_output_layers(net):
    """Handle OpenCV version differences for getUnconnectedOutLayers()."""
    layer_names = net.getLayerNames()
    unconnected = net.getUnconnectedOutLayers()

    # OpenCV can return shape (N,1) or (N,)
    try:
        # If it's like [[200],[267],[400]]
        output_layers = [layer_names[i[0] - 1] for i in unconnected]
    except Exception:
        # If it's like [200, 267, 400]
        output_layers = [layer_names[i - 1] for i in unconnected]
    return layer_names, output_layers


def main():
    global cfg_path, weight_path, class_name_path, classes, COLORS

    #
    # Default parameters
    #
    scale = 1.0 / 255       # normalize pixel value to 0...1
    meansub = (0, 0, 0)     # no mean subtraction
    outsize = (416, 416)    # YOLOv3 expected input size
    conf_threshold = 0.50   # confidence threshold
    nms_threshold = 0.4     # NMS threshold

    #
    # Parse command line arguments
    #
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=False, help="path to input image (used when --cam is not set)")
    ap.add_argument("-c", "--confidence", required=False, help="confidence threshold", type=float)
    ap.add_argument("-m", "--nms", required=False, help="NMS threshold", type=float)

    # network / weights / labels
    ap.add_argument("--cfg", required=False, default=cfg_path, help="path to YOLO config file (.cfg)")
    ap.add_argument("--weights", required=False, default=weight_path, help="path to YOLO weights file (.weights)")
    ap.add_argument("--labels", required=False, default=class_name_path, help="path to class names (.txt)")

    # preview window
    ap.add_argument("--preview", action="store_true", help="enable preview window (pre-NMS boxes)")

    # camera feed
    ap.add_argument("--cam", action="store_true", help="use Gretchen camera stream instead of image file")
    ap.add_argument("--motor", default="/dev/grt_motor", help="Gretchen motor device (e.g. /dev/grt_motor, COM4)")
    ap.add_argument("--camera", default="0", help="Gretchen camera device (e.g. /dev/grt_cam or an index such as 0)")

    args = ap.parse_args()

    if args.confidence is not None:
        conf_threshold = args.confidence
    if args.nms is not None:
        nms_threshold = args.nms

    cfg_path = args.cfg
    weight_path = args.weights
    class_name_path = args.labels

    isCam = args.cam
    hasPreview = args.preview

    if (not isCam) and (not args.image):
        print("Error: please provide an image with -i/--image OR use --cam for camera stream.")
        quit()

    #
    # Print configuration
    #
    print(
        "Configuration:\n"
        "  Network:\n"
        "    config:      {}\n"
        "    weights:     {}\n"
        "    classes:     {}\n"
        "  Preprocessing:\n"
        "    scale        {:.3f}\n"
        "    mean subtr.  {}\n"
        "    output size  {}\n"
        "  Detection:\n"
        "    conf. thld   {:.3f}\n"
        "    nms. thld    {:.3f}\n"
        "  Mode:\n"
        "    camera       {}\n"
        "    preview      {}\n"
        .format(
            cfg_path,
            weight_path,
            class_name_path,
            scale,
            meansub,
            outsize,
            conf_threshold,
            nms_threshold,
            isCam,
            hasPreview,
        )
    )

    #
    # Initialize network
    #
    net = cv2.dnn.readNet(weight_path, cfg_path)
    loadClasses(class_name_path)

    layer_names, output_layers = _resolve_output_layers(net)

    print(
        "Network information:\n"
        "  layer names:\n    {}\n"
        "  output layers:\n    {}\n"
        .format(layer_names, output_layers)
    )

    #
    # Setup windows
    #
    cv2.namedWindow("ObjectDetection")
    if hasPreview:
        cv2.namedWindow("Preview")

    #
    # Setup input source
    #
    robot = None
    camera = None
    static_image = None

    if isCam:
        # Device path to motor, camera
        #   Ubuntu/Linux  - motor: '/dev/grt_motor', camera: '/dev/grt_cam'
        #   Mac - motor: '/dev/tty.usbserial-FT5WJ4JS', camera: '/dev/cu.usbserial-FT5WJ4JS' or 0
        #   Windows - motor: 'COM4', camera: 0
        robot = Robot(args.motor, int(args.camera) if args.camera.isdigit() else args.camera)
        camera = robot.camera
        robot.start_camera()
    else:
        static_image = cv2.imread(args.image)
        if static_image is None:
            print("Error: cannot load image '{}'.".format(args.image))
            quit()
        static_image = cv2.cvtColor(static_image, cv2.COLOR_BGR2RGB)

    #
    # Main loop
    #
    while True:
        # ---- acquire frame ----
        if isCam:
            ret, input_image, timestamp = camera.getImage()
            if (not ret) or (input_image is None):
                continue

            # Many cameras deliver BGR; if your Gretchen camera already gives RGB, remove this line.
            input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        else:
            input_image = static_image.copy()

        height, width = input_image.shape[0], input_image.shape[1]

        # ---- preprocess ----
        blob = cv2.dnn.blobFromImage(
            input_image,
            scale,
            outsize,
            meansub,
            swapRB=False,
            crop=False,
        )

        # ---- inference ----
        net.setInput(blob)
        preds = net.forward(output_layers)

        # ---- extract detections (pre-NMS) ----
        class_ids = []
        confidence_values = []
        bounding_boxes = []  # [x, y, w, h] for NMSBoxes

        for pred in preds:
            for anchorbox in pred:
                class_id = int(np.argmax(anchorbox[5:]))
                confidence = float(anchorbox[4] * anchorbox[class_id + 5])

                if confidence < conf_threshold:
                    continue

                cx = int(anchorbox[0] * width)
                cy = int(anchorbox[1] * height)
                dx = int(anchorbox[2] * width)
                dy = int(anchorbox[3] * height)

                x = int(cx - dx / 2)
                y = int(cy - dy / 2)

                # clamp
                x = max(0, x)
                y = max(0, y)
                dx = min(dx, width - x)
                dy = min(dy, height - y)

                class_ids.append(class_id)
                confidence_values.append(confidence)
                bounding_boxes.append([x, y, dx, dy])

        # ---- preview (pre-NMS) ----
        if hasPreview:
            preview = input_image.copy()
            for idx, classid in enumerate(class_ids):
                x, y, dx, dy = bounding_boxes[idx]
                drawAnchorbox(preview, classid, confidence_values[idx], (x, y, x + dx, y + dy))
            cv2.imshow("Preview", preview[..., ::-1])  # RGB->BGR

        # ---- NMS ----
        if len(bounding_boxes) > 0:
            if nms_threshold >= 0:
                indices = cv2.dnn.NMSBoxes(bounding_boxes, confidence_values, conf_threshold, nms_threshold)
                indices = np.reshape(indices, -1) if len(indices) > 0 else []
            else:
                indices = range(0, len(bounding_boxes))
        else:
            indices = []

        # ---- draw final results ----
        output = input_image.copy()
        for idx in indices:
            x, y, dx, dy = bounding_boxes[idx]
            drawAnchorbox(output, class_ids[idx], confidence_values[idx], (x, y, x + dx, y + dy))

        cv2.imshow("ObjectDetection", output[..., ::-1])  # RGB->BGR

        # ---- key handling ----
        if isCam:
            key = cv2.waitKey(10)
        else:
            key = cv2.waitKey()  # wait forever for single image
        if key > 0:
            break

        # In image mode, we typically show one frame and then wait.
        # The waitKey() above already blocks forever, so we won't get here unless a key was pressed.
        # After key press we break anyway.

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
