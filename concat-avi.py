import cv2
import numpy as np
import glob
import os
import tifffile as tiff

# source venv/bin/activate
# run with: python3 concat-avi.py

# get all AVI files (sorted = correct Z order)
files = sorted(glob.glob("*.avi"))
# Alternative:
# files = [
#     "123_well01_zid01_case study 1 .avi",
#     "123_well01_zid02_case study 1 .avi"
#     "123_well01_zid03_case study 1 .avi",
#     "123_well01_zid05_case study 1 .avi",
# ]

all_z = []

for f in files:
    print("Reading:", f)

    cap = cv2.VideoCapture(f)

    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        frames.append(gray)

    cap.release()

    frames = np.array(frames)
    print("  shape:", frames.shape)

    all_z.append(frames)

# stack into Z dimension
data = np.stack(all_z, axis=0)

print("\nFINAL SHAPE (Z, T, Y, X):", data.shape)

# save
tiff.imwrite(
    "output_4d.tif",
    data,
    bigtiff=True
)
