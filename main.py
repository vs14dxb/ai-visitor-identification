from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from typing import List
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import os

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

app = FastAPI()

model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

class TrackResult(BaseModel):
    id: int
    bbox: List[int]

class ProcessResponse(BaseModel):
    tracks: List[TrackResult]

@app.post("/process-video", response_model=ProcessResponse)
def process_video(file: UploadFile = File(...)):
    contents = file.file.read()
    filename = f"temp_{file.filename}"
    with open(filename, "wb") as f:
        f.write(contents)

    cap = cv2.VideoCapture(filename)
    results_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0])
        detections = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()

        detections_for_sort = [
            (box.tolist(), conf, 'person')
            for box, conf in zip(detections, confidences)
        ]

        tracks = tracker.update_tracks(detections_for_sort, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            results_list.append(TrackResult(id=track_id, bbox=[x1, y1, x2, y2]))

    cap.release()
    os.remove(filename)

    return ProcessResponse(tracks=results_list)

@app.get("/")
def root():
    return {"message": "Visitor Tracker API Running..."}