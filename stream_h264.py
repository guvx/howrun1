# stream_h264_live.py
from flask import Flask, Response, render_template
import cv2
import subprocess
import threading
import time
import os

app = Flask(__name__, template_folder=".")

# -----------------------------
# Shared frame buffer
# -----------------------------
latest_frame = None
frame_lock = threading.Lock()

# -----------------------------
# Dummy frame generator (replace with your environment)
# -----------------------------
def generate_frames():
    global latest_frame
    cap = cv2.VideoCapture(0)  # use webcam for demo; replace with your env frame
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        # Resize to 1024x576
        frame = cv2.resize(frame, (1024, 576))
        with frame_lock:
            latest_frame = frame
        time.sleep(1 / 30)  # 30 FPS

# Start frame generator thread
threading.Thread(target=generate_frames, daemon=True).start()

# -----------------------------
# Flask HTML page
# -----------------------------
@app.route("/")
def index():
    return render_template("index_h264.html")

# -----------------------------
# Real-time H.264 streaming
# -----------------------------
@app.route("/stream_h264")
def stream_h264():
    def generate():
        global latest_frame

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", "1024x576",
            "-r", "30",
            "-i", "pipe:0",
            "-f", "mp4",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-movflags", "frag_keyframe+empty_moov+faststart",
            "-r", "30",
            "pipe:1"
        ]

        # Launch FFmpeg subprocess
        process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=10**8)

        try:
            while True:
                with frame_lock:
                    if latest_frame is None:
                        continue
                    frame = latest_frame.copy()

                # Write raw frame to FFmpeg stdin
                process.stdin.write(frame.tobytes())

                # Read some output from FFmpeg to keep it flowing
                data = process.stdout.read(1024)
                if data:
                    yield data
        except GeneratorExit:
            process.stdin.close()
            process.terminate()
            process.wait()

    return Response(generate(), mimetype="video/mp4")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[INFO] Starting real-time H.264 Flask server on port {port}...")
    app.run(host="0.0.0.0", port=port, threaded=True)
