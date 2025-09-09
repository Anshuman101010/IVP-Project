from flask import Flask, render_template, jsonify, Response
import sqlite3
import cv2
import easyocr
from datetime import datetime, timedelta
import numpy as np

# --- Flask App Initialization ---
app = Flask(__name__)

# --- Configuration ---
VIDEO_SOURCE = 'test_video.mp4'  # Or 0 for webcam
CONFIDENCE_THRESHOLD = 0.5
DB_FILE = 'plates.db'
RE_LOG_DELAY = timedelta(seconds=30)
FRAME_SKIP = 10

# --- OCR Initialization ---
print("Loading EasyOCR model into memory...")
reader = easyocr.Reader(['en'], gpu=False)
print("EasyOCR model loaded.")

# --- In-memory store for tracking logs ---
logged_plates = {}

def merge_ocr_results(results):
    """Merges fragmented OCR results into a single license plate."""
    if not results:
        return []
    sorted_results = sorted(results, key=lambda r: r[0][0][0])
    merged_results = []
    current_plate_text = ""
    current_boxes = []
    for (bbox, text, prob) in sorted_results:
        if not current_plate_text:
            current_plate_text = text
            current_boxes.append(bbox)
        else:
            last_box = current_boxes[-1]
            last_box_right_x = last_box[1][0]
            new_box_left_x = bbox[0][0]
            last_box_center_y = (last_box[0][1] + last_box[2][1]) / 2
            new_box_center_y = (bbox[0][1] + bbox[2][1]) / 2
            if (new_box_left_x - last_box_right_x) < 50 and abs(last_box_center_y - new_box_center_y) < 20:
                current_plate_text += " " + text
                current_boxes.append(bbox)
            else:
                all_points = np.concatenate(current_boxes, axis=0)
                top_left = np.min(all_points, axis=0)
                bottom_right = np.max(all_points, axis=0)
                merged_bbox = [top_left, [bottom_right[0], top_left[1]], bottom_right, [top_left[0], bottom_right[1]]]
                merged_results.append((merged_bbox, current_plate_text, prob))
                current_plate_text = text
                current_boxes = [bbox]
    if current_plate_text:
        all_points = np.concatenate(current_boxes, axis=0)
        top_left = np.min(all_points, axis=0)
        bottom_right = np.max(all_points, axis=0)
        merged_bbox = [top_left, [bottom_right[0], top_left[1]], bottom_right, [top_left[0], bottom_right[1]]]
        merged_results.append((merged_bbox, current_plate_text, prob))
    return merged_results

def log_plate_to_db(plate_number):
    """Logs the plate number and returns the entry type."""
    entry_type = "Entry"
    try:
        # --- FIX: Added timeout to prevent crashes when DB is locked ---
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute("SELECT timestamp, entry_type FROM logs WHERE plate_number = ? ORDER BY timestamp DESC LIMIT 1", (plate_number,))
        last_log = cursor.fetchone()
        if last_log:
            last_time = datetime.strptime(last_log[0], '%Y-%m-%d %H:%M:%S')
            last_type = last_log[1]
            if last_type == "Entry" and (datetime.now() - last_time > RE_LOG_DELAY):
                entry_type = "Exit"
            elif last_type == "Exit":
                entry_type = "Entry"
            else:
                conn.close()
                return None
        cursor.execute("INSERT INTO logs (timestamp, plate_number, entry_type) VALUES (?, ?, ?)", (timestamp, plate_number, entry_type))
        conn.commit()
        print(f"LOGGED: Timestamp: {timestamp}, Plate: {plate_number}, Type: {entry_type}")
        return entry_type
    except sqlite3.Error as e:
        print(f"Database error during logging: {e}")
        return None
    finally:
        if conn:
            conn.close()

def generate_frames():
    """Generates video frames with number plate detection."""
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    frame_counter = 0
    last_detections = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        try:
            # --- FIX: Entire detection/logging block is now in a try-except block ---
            # This ensures that even if logging fails, the video stream will not crash.
            frame_counter += 1
            if frame_counter % FRAME_SKIP == 0:
                last_detections = []
                results = reader.readtext(frame)
                merged_results = merge_ocr_results(results)
                for (bbox, text, prob) in merged_results:
                    if prob >= CONFIDENCE_THRESHOLD:
                        plate_text = ''.join(char for char in text if char.isalnum()).upper()
                        if plate_text: # Ensure plate text is not empty
                            logged_entry_type = log_plate_to_db(plate_text)
                            (top_left, _, bottom_right, _) = bbox
                            top_left = tuple(map(int, top_left))
                            bottom_right = tuple(map(int, bottom_right))
                            last_detections.append((plate_text, top_left, bottom_right))
            
            for (plate_text, top_left, bottom_right) in last_detections:
                cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (top_left[0], top_left[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        except Exception as e:
            print(f"Error in frame generation loop: {e}")
            # This pass is crucial. It allows the loop to continue and serve the next frame.
            pass

        (flag, encodedImage) = cv2.imencode(".jpg", frame)
        if not flag:
            continue
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
              bytearray(encodedImage) + b'\r\n')
    cap.release()

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_logs')
def get_logs():
    """API endpoint to get logs from the database."""
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT timestamp, plate_number, entry_type FROM logs ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        return jsonify([dict(ix) for ix in rows])
    except sqlite3.Error as e:
        return jsonify({"error": str(e)})
    finally:
        if conn:
            conn.close()

@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    """API endpoint to clear all logs from the database."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM logs")
        conn.commit()
        print("LOGS CLEARED.")
        return jsonify({"status": "success"})
    except sqlite3.Error as e:
        return jsonify({"status": "error", "message": str(e)})
    finally:
        if conn:
            conn.close()

if __name__ == '__main__':
    import os
    if not os.path.exists('templates'):
        os.makedirs('templates')
    with open('templates/index.html', 'w') as f:
        f.write('''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ANPR System</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 20px; background-color: #f0f2f5; color: #1c1e21; }
        h1 { color: #333; text-align: center; }
        .container { display: flex; flex-wrap: wrap; gap: 20px; max-width: 1400px; margin: auto; }
        .video-container, .log-container { flex: 1; min-width: 500px; padding: 20px; background: #fff; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .log-header { display: flex; justify-content: space-between; align-items: center; }
        img { width: 100%; border-radius: 8px; background-color: #e9ecef; }
        table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
        th { background-color: #f5f6f7; font-weight: 600; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        button { background-color: #dc3545; color: white; border: none; padding: 8px 12px; border-radius: 5px; cursor: pointer; font-size: 14px; }
        button:hover { background-color: #c82333; }
    </style>
</head>
<body>
    <h1>Automatic Number Plate Recognition System</h1>
    <div class="container">
        <div class="video-container">
            <h2>Live Feed</h2>
            <img src="{{ url_for('video_feed') }}">
        </div>
        <div class="log-container">
            <div class="log-header">
                <h2>Detection Logs</h2>
                <button id="clear-logs-btn">Clear Logs</button>
            </div>
            <table id="log-table">
                <thead>
                    <tr>
                        <th>Timestamp</th>
                        <th>Plate Number</th>
                        <th>Type</th>
                    </tr>
                </thead>
                <tbody></tbody>
            </table>
        </div>
    </div>
    <script>
        function fetchLogs() {
            fetch('/get_logs')
                .then(response => response.json())
                .then(data => {
                    const tableBody = document.querySelector('#log-table tbody');
                    let newHtml = '';
                    if (Array.isArray(data)) {
                        data.forEach(log => {
                            newHtml += `<tr>
                                <td>${log.timestamp}</td>
                                <td>${log.plate_number}</td>
                                <td>${log.entry_type}</td>
                            </tr>`;
                        });
                    }
                    if (tableBody.innerHTML !== newHtml) {
                        tableBody.innerHTML = newHtml;
                    }
                })
                .catch(error => console.error('Error fetching logs:', error));
        }

        function clearLogs() {
            if (confirm('Are you sure you want to clear all logs?')) {
                fetch('/clear_logs', { method: 'POST' })
                    .then(response => response.json())
                    .then(data => {
                        if (data.status === 'success') {
                            fetchLogs(); // Refresh the table
                        } else {
                            alert('Error clearing logs: ' + data.message);
                        }
                    })
                    .catch(error => console.error('Error clearing logs:', error));
            }
        }

        setInterval(fetchLogs, 2000);
        document.addEventListener('DOMContentLoaded', () => {
            fetchLogs();
            document.getElementById('clear-logs-btn').addEventListener('click', clearLogs);
        });
    </script>
</body>
</html>
            ''')
    app.run(debug=True, threaded=True)

