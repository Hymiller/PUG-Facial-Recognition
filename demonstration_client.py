import cv2
from pathlib import Path
from datetime import datetime
import requests

API_BASE = "http://127.0.0.1:8000"
SAVE_DIR = Path("photos")
SAVE_DIR.mkdir(exist_ok=True)

TOLERANCE = None

def upload_and_check(filepath):
    """Upload an image to the server and print match/unknown per face."""
    try:
        params = {}
        if TOLERANCE is not None:
            params["tolerance"] = str(TOLERANCE)

        with open(filepath, "rb") as f:
            files = {"file": (filepath.name, f, "image/jpeg")}
            r = requests.post(f"{API_BASE}/upload", files=files, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"Upload failed: {e}")
        return

    stored_url = data.get("stored_url")
    if stored_url:
        print(f"Uploaded → {API_BASE}{stored_url}")

    results = data.get("results")
    if results is None:
        print("Server response has no recognition results. Make sure you're running the recognition-enabled server.")
        return

    faces_found = data.get("faces_found", len(results))
    print(f"Faces detected: {faces_found}")
    if faces_found == 0:
        return

    for i, item in enumerate(results, start=1):
        status = item.get("status", "unknown")
        if status == "match":
            name = item.get("best_name", "Match")
            dist = item.get("best_distance", 0.0)
            src  = item.get("best_filename")
            print(f"  Face {i}: MATCH → {name}")
        else:
            print(f"  Face {i}: UNKNOWN")

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    window = "Webcam — press 'p' to snap+upload, 'q' to quit"
    print("Ready. Press 'p' to capture & check; 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't read frame. Exiting...")
            break

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = SAVE_DIR / f"photo_{ts}.jpg"
            ok = cv2.imwrite(str(filepath), frame)
            if ok:
                print(f"Saved locally: {filepath.resolve()}")
                upload_and_check(filepath)
            else:
                print("Save failed; skipping upload.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    print("this is manditory!")

#if you see this then it worked!