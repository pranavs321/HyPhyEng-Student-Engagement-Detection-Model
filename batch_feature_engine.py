"""
batch_feature_engine.py — Legacy EAR extractor (original script).
NOTE: Superseded by the six-layer pipeline in src/.
      Use src/run_pipeline.py for the full system.
      This file is kept for backward compatibility.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

try:
    import config
    DAISEE_TRAIN_FOLDER = config.DAISEE_TRAIN
except Exception:
    # Fallback if config not yet set up
    DAISEE_TRAIN_FOLDER = os.path.expanduser("~/Desktop/DAiSEE/DAiSEE/DataSet/Train")

import cv2
import mediapipe as mp
import pandas as pd
import math

# 1. Setup the Batch Pipeline
# POINT THIS TO YOUR DAISEE TRAIN FOLDER
daisee_train_folder = r"C:\Users\TEMP\Downloads\DAiSEE\DAiSEE\DataSet\Train" 
batch_limit = 5 # We will only process 5 videos for this test run!

print("Initializing Layer 3: Batch Feature Engineering...")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5)

# EAR Math Function
def calculate_distance(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

all_videos_data = []
videos_processed = 0

# 2. The Batch Loop (Finds videos automatically)
for root, dirs, files in os.walk(daisee_train_folder):
    for file in files:
        if file.endswith(".avi") or file.endswith(".mp4"):
            if videos_processed >= batch_limit:
                break
                
            video_path = os.path.join(root, file)
            video_id = file.split('.')[0]
            print(f"Processing Video {videos_processed + 1}/{batch_limit}: {video_id}")
            
            cap = cv2.VideoCapture(video_path)
            frame_number = 0
            
            # 3. Process each frame
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    break 

                frame_number += 1
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(image_rgb)

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Grab eye landmarks
                        top_lid = face_landmarks.landmark[159]
                        bottom_lid = face_landmarks.landmark[145]
                        left_corner = face_landmarks.landmark[33]
                        right_corner = face_landmarks.landmark[133]
                        
                        # Calculate EAR feature
                        vertical_dist = calculate_distance(top_lid, bottom_lid)
                        horizontal_dist = calculate_distance(left_corner, right_corner)
                        ear_score = vertical_dist / horizontal_dist
                        
                        all_videos_data.append({
                            "Video_ID": video_id,
                            "Frame": frame_number,
                            "EAR_Score": ear_score,
                            "Face_Detected": True
                        })
                else:
                    all_videos_data.append({
                        "Video_ID": video_id,
                        "Frame": frame_number,
                        "EAR_Score": 0,
                        "Face_Detected": False
                    })
            cap.release()
            videos_processed += 1
            
    if videos_processed >= batch_limit:
        break

# 4. Save the Batch
df = pd.DataFrame(all_videos_data)
df.to_csv("daisee_batch_features.csv", index=False)
print("\nBatch Complete! Data saved to 'daisee_batch_features.csv'")
print(df.head())