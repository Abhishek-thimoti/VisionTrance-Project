import io
import os
import math
import urllib.parse
from pathlib import Path
import asyncio
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorClient
import cv2
import imageio
from ultralytics import YOLO

app = FastAPI(title="VisionTrace: Automated Traffic Analytics Core")

# Enable Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. MongoDB Database Connection Setup
MONGO_DETAILS = "mongodb://localhost:27017"
client = AsyncIOMotorClient(MONGO_DETAILS)
db = client.visiontrace_db

# 2. Project Directory Root Path Resolution
PROJECT_ROOT = Path(__file__).parent.resolve()

# 3. Global Memory Buffers for Live Metrics
live_telemetry = {
    "active_count": 0,
    "pipeline_status": "OFFLINE",
    "current_video": "None"
}

print("--> INITIALIZING HIGH-ACCURACY VEHICLE DETECTION WEIGHTS...")
model = YOLO("yolov8n.pt")

@app.get("/telemetry")
async def get_telemetry():
    # Pull the 5 most recent critical alerts from MongoDB
    cursor = db.traffic_alerts.find().sort("timestamp", -1).limit(5)
    warnings = []
    async for doc in cursor:
        warnings.append({
            "timestamp": doc["timestamp"],
            "type": doc["anomaly_type"],
            "vector": doc["spatial_vector"]
        })
    return {"metrics": live_telemetry, "warnings": warnings}

@app.post("/start-pipeline/{video_name}")
async def start_pipeline(video_name: str):
    clean_filename = urllib.parse.unquote(video_name)
    video_path = str(PROJECT_ROOT / "videos" / clean_filename)
    
    if not os.path.exists(video_path):
        live_telemetry["pipeline_status"] = "ERROR: FILE NOT FOUND"
        raise HTTPException(status_code=404, detail="Target video asset missing.")
        
    live_telemetry["pipeline_status"] = "PROCESSING"
    live_telemetry["current_video"] = clean_filename
    return {"status": "Pipeline open", "target": clean_filename}

@app.post("/stop-pipeline")
async def stop_pipeline():
    live_telemetry["pipeline_status"] = "OFFLINE"
    live_telemetry["active_count"] = 0
    return {"status": "Pipeline manually disconnected"}

@app.post("/clear-alerts")
async def clear_alerts():
    try:
        # Wipe all documents from the collection
        await db.traffic_alerts.delete_many({})
        return {"status": "Database log cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/video-feed")
async def video_feed():
    if live_telemetry["current_video"] == "None" or live_telemetry["pipeline_status"] != "PROCESSING":
        # Create a blank image matrix if the tracking pipeline is idle
        blank_frame = bytes(640 * 480)
        return StreamingResponse(io.BytesIO(blank_frame), media_type="image/jpeg")

    video_path = str(PROJECT_ROOT / "videos" / live_telemetry["current_video"])
    
    async def frame_stream_generator():
        global live_telemetry
        vehicle_tracks = {}
        next_object_id = 0
        
        try:
            # Use imageio to stream frames smoothly bypassing system video codecs
            reader = imageio.get_reader(video_path, 'ffmpeg')
            
            for frame_rgb in reader:
                if live_telemetry["pipeline_status"] != "PROCESSING":
                    break
                    
                frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                h, w, _ = frame.shape
                
                # --- REGION OF INTEREST (ROI) FILTER BOUNDARY ---
                # Ignores the far-left 18% of the width where the loudspeaker pole stands
                roi_start_x = int(w * 0.18) 
                
                results = model(frame, verbose=False)[0]
                current_centroids = []
                
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                        xyxy = box.xyxy[0].tolist()
                        cx = int((xyxy[0] + xyxy[2]) / 2)
                        cy = int((xyxy[1] + xyxy[3]) / 2)
                        
                        # Strip out detections appearing within the speaker unit zone
                        if cx > roi_start_x:
                            current_centroids.append((cx, cy, xyxy))
                
                updated_tracks = {}
                for cx, cy, box_coords in current_centroids:
                    matched_id = None
                    min_distance = 50.0
                    
                    for obj_id, track_data in vehicle_tracks.items():
                        prev_cx, prev_cy = track_data["centroid"]
                        dist = math.hypot(cx - prev_cx, cy - prev_cy)
                        if dist < min_distance:
                            min_distance = dist
                            matched_id = obj_id
                            
                    if matched_id is not None:
                        prev_data = vehicle_tracks[matched_id]
                        is_stationary = min_distance < 1.5
                        stationary_count = prev_data["frames_stationary"] + 1 if is_stationary else 0
                        
                        updated_tracks[matched_id] = {
                            "centroid": (cx, cy),
                            "frames_stationary": stationary_count,
                            "box": box_coords
                        }
                        
                        # Trigger alert if tracking midpoint freezes for 25 frames
                        if stationary_count == 25:
                            await db.traffic_alerts.insert_one({
                                "timestamp": datetime.utcnow().isoformat(),
                                "anomaly_type": "Vehicle Obstruction Detected",
                                "spatial_vector": f"X: {cx}, Y: {cy}",
                                "video_source": live_telemetry["current_video"]
                            })
                    else:
                        updated_tracks[next_object_id] = {
                            "centroid": (cx, cy),
                            "frames_stationary": 0,
                            "box": box_coords
                        }
                        next_object_id += 1
                
                # Annotate traffic object trackers
                for obj_id, data in updated_tracks.items():
                    b = data["box"]
                    is_stalled = data["frames_stationary"] >= 25
                    color = (0, 0, 255) if is_stalled else (0, 255, 0)
                    cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 2)
                    cv2.putText(frame, f"ID {obj_id}", (int(b[0]), int(b[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Draw visual bounding lane indicator splitting the masked zone
                cv2.line(frame, (roi_start_x, 0), (roi_start_x, h), (255, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, "ACTIVE SURVEILLANCE ZONE", (roi_start_x + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

                vehicle_tracks = updated_tracks
                live_telemetry["active_count"] = len(vehicle_tracks)
                
                # Encode and stream continuous frame chunks
                _, jpeg = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
                
                await asyncio.sleep(0.01)
                
            reader.close()
        except Exception as e:
            print(f"--> PIPELINE STREAM EXCEPTION: {e}")
            
        live_telemetry["pipeline_status"] = "COMPLETED"
        live_telemetry["active_count"] = 0

    return StreamingResponse(frame_stream_generator(), media_type="multipart/x-mixed-replace; boundary=frame")