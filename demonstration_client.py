import io
import cv2
import requests

API_BASE = "http://127.0.0.1:8000"
TOLERANCE = None

def upload_frame(frame):
    """Encode frame in memory and upload; no disk writes."""
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        print("JPEG encode failed.")
        return

    params = {}
    if TOLERANCE is not None:
        params["tolerance"] = str(TOLERANCE)

    try:
        files = {"file": ("snapshot.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")}
        r = requests.post(f"{API_BASE}/upload", files=files, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"Upload failed: {e}")
        return

    stored_url = data.get("stored_url")
    if stored_url:
        try:
            requests.delete(f"{API_BASE}{stored_url}", timeout=10)
        except Exception:
            pass

    results = data.get("results")
    if results is None:
        print("Server response has no recognition results.")
        return

    faces_found = data.get("faces_found", len(results))
    print(f"Faces detected: {faces_found}")
    if faces_found == 0:
        return

    for i, item in enumerate(results, start=1):
        status = item.get("status", "unknown")
        desc = item.get("best_description")
        if status == "match":
            name = item.get("best_name", "Match")
            if desc:
                print(f"  Face {i}: MATCH → {name}, Wanted for: {desc}")
            else:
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

    window = "Webcam — press 'p' to snap, 'q' to quit"
    print("Ready. Press 'p' to capture & check; 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't read frame.")
            break

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            upload_frame(frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
