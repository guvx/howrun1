from flask import Flask, Response, render_template, jsonify
import time
import os
import json

app = Flask(__name__)

# Configuration - Set via environment variables
USE_CLOUD_STORAGE = os.environ.get("USE_CLOUD_STORAGE", "false").lower() == "true"
CLOUD_PROVIDER = os.environ.get("CLOUD_PROVIDER", "s3")

# Cloud storage credentials
AWS_BUCKET_NAME = os.environ.get("AWS_BUCKET_NAME", "your-bucket-name")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Local paths
FRAME_PATH = "static/latest_frame.jpg"
METRICS_PATH = "static/metrics.json"

# Initialize cloud client if needed
cloud_client = None
gcs_bucket = None

if USE_CLOUD_STORAGE:
    try:
        if CLOUD_PROVIDER == "s3":
            import boto3
            cloud_client = boto3.client('s3', region_name=AWS_REGION)
            print(f"[INFO] Initialized AWS S3 client for bucket: {AWS_BUCKET_NAME}")
        elif CLOUD_PROVIDER == "gcs":
            from google.cloud import storage
            cloud_client = storage.Client()
            gcs_bucket = cloud_client.bucket(AWS_BUCKET_NAME)
            print(f"[INFO] Initialized Google Cloud Storage client")
    except Exception as e:
        print(f"[ERROR] Failed to initialize cloud storage: {e}")
        print("[INFO] Falling back to local storage")
        USE_CLOUD_STORAGE = False

@app.route("/")
def index():
    return render_template("index.html")

def create_placeholder_frame():
    """Create a placeholder frame when no training data is available"""
    import numpy as np
    
    # Create a purple placeholder frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (139, 95, 191)  # Purple color (RGB)
    
    # Add text overlay
    try:
        import cv2
        text = "WAITING FOR TRAINING..."
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = (frame.shape[0] + text_size[1]) // 2
        cv2.putText(frame, text, (text_x, text_y), font, 1, (255, 255, 255), 2)
    except:
        pass
    
    return frame

def read_frame_from_cloud():
    """Read frame from cloud storage"""
    import imageio
    import io
    
    try:
        if CLOUD_PROVIDER == "s3":
            # Download from S3
            buffer = io.BytesIO()
            cloud_client.download_fileobj(AWS_BUCKET_NAME, 'latest_frame.jpg', buffer)
            buffer.seek(0)
            frame = imageio.imread(buffer)
            return frame
        
        elif CLOUD_PROVIDER == "gcs":
            # Download from Google Cloud Storage
            blob = gcs_bucket.blob('latest_frame.jpg')
            buffer = io.BytesIO()
            blob.download_to_file(buffer)
            buffer.seek(0)
            frame = imageio.imread(buffer)
            return frame
    except Exception as e:
        print(f"[WARNING] Cloud frame read error: {e}")
        return None
    
    return None

def generate_frames():
    import imageio
    import numpy as np
    
    while True:
        frame = None
        
        try:
            if USE_CLOUD_STORAGE:
                # Read from cloud storage
                frame = read_frame_from_cloud()
            else:
                # Read from local storage
                if os.path.exists(FRAME_PATH):
                    frame = imageio.imread(FRAME_PATH)
        except Exception as e:
            print(f"[WARNING] Frame read error: {e}")
        
        # If no frame available, create a placeholder
        if frame is None:
            frame = create_placeholder_frame()
        
        # Encode frame as JPEG
        try:
            import cv2
            _, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            frame_bytes = jpeg.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"[WARNING] Frame encoding error: {e}")
        
        time.sleep(0.03)  # ~30 FPS

@app.route("/stream")
def stream():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

def read_metrics_from_cloud():
    """Read metrics from cloud storage"""
    import io
    
    try:
        if CLOUD_PROVIDER == "s3":
            # Download from S3
            buffer = io.BytesIO()
            cloud_client.download_fileobj(AWS_BUCKET_NAME, 'metrics.json', buffer)
            buffer.seek(0)
            data = json.loads(buffer.read().decode('utf-8'))
            return data
        
        elif CLOUD_PROVIDER == "gcs":
            # Download from Google Cloud Storage
            blob = gcs_bucket.blob('metrics.json')
            data = json.loads(blob.download_as_text())
            return data
    except Exception as e:
        print(f"[WARNING] Cloud metrics read error: {e}")
        return None
    
    return None

def get_default_metrics():
    """Return default metrics when no data is available"""
    return {
        "timestep": 0,
        "episodes": 0,
        "mean_reward": 0.0,
        "best_reward": 0.0,
        "recent_reward": 0.0,
        "mean_length": 0.0,
        "training_time": 0,
        "fps": 0.0
    }

@app.route("/metrics")
def metrics():
    """API endpoint to get current training metrics"""
    try:
        data = None
        
        if USE_CLOUD_STORAGE:
            # Read metrics from cloud storage
            data = read_metrics_from_cloud()
        else:
            # Read metrics from local storage
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, 'r') as f:
                    data = json.load(f)
        
        # If no data found, return defaults
        if data is None:
            data = get_default_metrics()
        
        return jsonify(data)
    
    except Exception as e:
        print(f"[ERROR] Metrics error: {e}")
        return jsonify(get_default_metrics()), 500

@app.route("/health")
def health():
    """Health check endpoint for Railway/cloud platforms"""
    return jsonify({
        "status": "ok",
        "cloud_storage": USE_CLOUD_STORAGE,
        "provider": CLOUD_PROVIDER if USE_CLOUD_STORAGE else "local"
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[INFO] Starting MJPEG Flask server on port {port}...")
    print(f"[INFO] Cloud storage: {'ENABLED' if USE_CLOUD_STORAGE else 'DISABLED'}")
    if USE_CLOUD_STORAGE:
        print(f"[INFO] Cloud provider: {CLOUD_PROVIDER}")
        print(f"[INFO] Bucket: {AWS_BUCKET_NAME}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)