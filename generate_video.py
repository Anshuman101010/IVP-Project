import cv2
import numpy as np
import os
import random

# --- Configuration ---
VIDEO_NAME = 'test_video.mp4'
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_DURATION_SECONDS = 20
VIDEO_FPS = 30

# List of sample license plates to display in the video
SAMPLE_PLATES = [
    "MH20 EE 5555",
    "DL 8C AB 1234",
    "KA 05 N 9876",
    "TS 09 FG 6789",
    "AP 39 G 2345",
    "TN 10 AX 7777"
]

def generate_test_video():
    """
    Generates a more realistic video file with moving text simulating vehicle license plates.
    Adds subtle rotation, jiggle, and blur to improve OCR detection.
    """
    # Check if the video file already exists
    if os.path.exists(VIDEO_NAME):
        print(f"'{VIDEO_NAME}' already exists. Deleting it to regenerate.")
        os.remove(VIDEO_NAME)

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(VIDEO_NAME, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))

    if not out.isOpened():
        print("Error: Could not open video writer.")
        return

    total_frames = VIDEO_DURATION_SECONDS * VIDEO_FPS
    frames_per_plate = total_frames // len(SAMPLE_PLATES)

    print(f"Generating '{VIDEO_NAME}'... This may take a moment.")

    for i, plate_text in enumerate(SAMPLE_PLATES):
        for frame_num in range(frames_per_plate):
            # Create a dark grey background (like a road)
            frame = np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), (80, 80, 80), dtype=np.uint8)

            # --- Animate the plate moving across the screen ---
            start_x = -400 
            end_x = VIDEO_WIDTH + 100
            current_x = int(start_x + (end_x - start_x) * (frame_num / frames_per_plate))
            
            # --- NEW: Add vertical jiggle to simulate road movement ---
            y_pos = (VIDEO_HEIGHT // 2) + random.randint(-2, 2)

            # --- Draw the license plate ---
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.8
            font_thickness = 4
            text_size, _ = cv2.getTextSize(plate_text, font, font_scale, font_thickness)

            # Create a separate image for the plate itself to allow for rotation
            plate_w, plate_h = text_size[0] + 40, text_size[1] + 40
            plate_img = np.full((plate_h, plate_w, 3), (255, 255, 255), dtype=np.uint8)

            # Draw the plate text on the separate image
            text_x = 20
            text_y = (plate_h + text_size[1]) // 2
            cv2.putText(plate_img, plate_text, (text_x, text_y), font, font_scale, (0, 0, 0), font_thickness)
            
            # --- NEW: Add a slight random rotation to the plate ---
            angle = random.uniform(-1.5, 1.5)
            center = (plate_w / 2, plate_h / 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # Get the size of the rotated image
            cos = np.abs(rot_mat[0, 0])
            sin = np.abs(rot_mat[0, 1])
            new_w = int((plate_h * sin) + (plate_w * cos))
            new_h = int((plate_h * cos) + (plate_w * sin))
            
            # Adjust the rotation matrix to account for translation
            rot_mat[0, 2] += (new_w / 2) - center[0]
            rot_mat[1, 2] += (new_h / 2) - center[1]

            rotated_plate = cv2.warpAffine(plate_img, rot_mat, (new_w, new_h), borderValue=(80,80,80))

            # --- Paste the rotated plate onto the main frame ---
            y1 = y_pos - new_h // 2
            y2 = y1 + new_h
            x1 = current_x - new_w // 2
            x2 = x1 + new_w
            
            if y1 >= 0 and y2 < VIDEO_HEIGHT and x1 >= 0 and x2 < VIDEO_WIDTH:
                # Create a mask to handle the non-rectangular shape of the rotated image
                mask = np.all(rotated_plate != [80, 80, 80], axis=-1)
                frame[y1:y2, x1:x2][mask] = rotated_plate[mask]

            # --- NEW: Add a slight blur to the whole frame to make it more realistic ---
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
            
            # Write the frame to the video file
            out.write(frame)

    # Release everything when the job is done
    out.release()
    print(f"Successfully created '{VIDEO_NAME}'.")

if __name__ == '__main__':
    generate_test_video()

