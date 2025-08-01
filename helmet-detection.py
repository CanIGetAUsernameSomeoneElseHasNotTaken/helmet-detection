# Import necessary libraries
import jetson_inference
import jetson_utils
import argparse
import sys

# Create an ArgumentParser object to handle command-line arguments
parser = argparse.ArgumentParser(description="Using a pre-trained model to locate objects in an image")

# Add arguments for input and output filenames
parser.add_argument("input_filename", type=str, help="path to input image")
parser.add_argument("output_filename", type=str, help="path to detected output image")

# Add arguments for the pre-trained model and its labels
parser.add_argument("--models", type=str, default="/home/rotundo78/jetson-inference/python/training/detection/ssd/models/helmet-detection-model/ssd-mobilenet.onnx",help="Pre-trained model")
parser.add_argument("--labels", type=str, default="/home/rotundo78/jetson-inference/python/training/detection/ssd/models/helmet-detection-model/labels.txt",help="labels")

# Add arguments for specifying the input/output blobs of the neural network
parser.add_argument("--input_blob", type=str, default="input_0",help="input blob")
parser.add_argument("--output_cvg", type=str, default="scores",help="output cvg")
parser.add_argument("--output_bbox", type=str, default="boxes",help="output bbox")

# Add arguments for inference parameters
parser.add_argument("--threshold", type=float, default=0.5, help="threshold for the minimum confidence")
parser.add_argument("--overlay", type=str, default="box,labels,conf", help="the overlay box")

# Parse the command-line arguments
opt = parser.parse_args()

# Load the input image using jetson_utils
img = jetson_utils.loadImage(opt.input_filename)

# Initialize the detectNet object with the specified model and parameters
net = jetson_inference.detectNet(model=opt.models,labels=opt.labels,input_blob=opt.input_blob,output_cvg=opt.output_cvg,output_bbox=opt.output_bbox,threshold=opt.threshold)

# Perform object detection on the loaded image
detections = net.Detect(img,overlay=opt.overlay)

# Print the number of objects detected
print(f"Detected {len(detections)} objects in '{opt.input_filename}'")

# Loop through each detected object and print its label and confidence (corrected print format)
for detection in detections:
    label = net.GetClassDesc(detection.ClassID)
    print(f"Found a '{label}' Confidence: {detection.Confidence:.2f}") # Corrected f-string usage

# Save the output image with detections overlayed
jetson_utils.saveImage(opt.output_filename, img)

# Print confirmation that the image has been saved
print(f"Saved image to: {opt.output_filename}")