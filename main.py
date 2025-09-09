import cv2
import easyocr
import sqlite3
from datetime import datetime, timedelta

# --- Configuration ---
VIDEO_SOURCE = 'test_video.mp4'  # Path to your video file or 0 for webcam
CONFIDENCE_THRESHOLD = 0.4       # Minimum confidence to consider a detection valid
DB_FILE = 'plates.db'            # Database file name
# Time to wait before logging the same plate again (simulating exit)
RE_LOG_DELAY = timedelta(minutes=5) 

# In-memory dictionary to track recently seen plates and their last log time
# This prevents logging the same plate in every single frame
logged_plates = {}

def log_plate(plate_number):
    """Logs the detected plate number with a timestamp into the database."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Check if this is an entry or an exit
        entry_type = "Entry"
        # Check the last log for this plate number
        cursor.execute("SELECT timestamp FROM logs WHERE plate_number = ? ORDER BY timestamp DESC LIMIT 1", (plate_number,))
        last_entry = cursor.fetchone()
        
        # If there was a previous entry, this is an exit
        if last_entry:
            entry_type = "Exit"
            
        # Insert the new record
        cursor.execute("INSERT INTO logs (timestamp, plate_number, entry_type) VALUES (?, ?, ?)", (timestamp, plate_number, entry_type))
        conn.commit()
        
        print(f"LOGGED: Timestamp: {timestamp}, Plate: {plate_number}, Type: {entry_type}")
        
    except sqlite3.Error as e:
        print(f"Database error: {e}")
    finally:
        if conn:
            conn.close()

def main():
    """Main function to capture video, detect plates, and log them."""
    
    reader = easyocr.Reader(['en'], gpu=False)
    cap = cv2.VideoCapture(VIDEO_SOURCE)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{VIDEO_SOURCE}'")
        return

    print("Starting number plate detection... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or error reading frame.")
            break

        results = reader.readtext(frame)
        current_time = datetime.now()

        for (bbox, text, prob) in results:
            if prob >= CONFIDENCE_THRESHOLD:
                plate_text = text.upper().replace(' ', '')
                
                # --- NEW LOGIC ---
                # Check if the plate has been logged recently.
                # If it's a new plate OR it was last seen more than RE_LOG_DELAY ago,
                # then we log it.
                if (plate_text not in logged_plates) or \
                   (current_time - logged_plates[plate_text] > RE_LOG_DELAY):
                    
                    log_plate(plate_text)
                    # Update the dictionary with the current time for this plate
                    logged_plates[plate_text] = current_time 
                
                (top_left, _, bottom_right, _) = bbox
                top_left = tuple(map(int, top_left))
                bottom_right = tuple(map(int, bottom_right))
                
                cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (top_left[0], top_left[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Automatic Number Plate Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application terminated.")

if __name__ == "__main__":
    main()

