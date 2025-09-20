from flask import Flask, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename
import os, uuid, json, shutil
from pathlib import Path
import face_recognition
import numpy as np

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
SEED_DIR = BASE_DIR / "seed"
DB_PATH = BASE_DIR / "labels.json"

ALLOWED = {"png", "jpg", "jpeg", "gif", "webp"}
UPLOAD_DIR.mkdir(exist_ok=True)

FACE_TOLERANCE = float(os.getenv("FACE_TOLERANCE", "0.6"))

def load_db():
    if DB_PATH.exists():
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_db(db):
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)

def infer_name_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    return stem.replace("_", " ").replace("-", " ").strip().title()

def seed_if_needed():
    has_files = any(
        (UPLOAD_DIR / f).is_file()
        for f in os.listdir(UPLOAD_DIR)
        if f.rsplit(".", 1)[-1].lower() in ALLOWED
    )
    if has_files or not SEED_DIR.exists():
        return
    label_map_path = SEED_DIR / "labels.json"
    label_map = {}
    if label_map_path.exists():
        try:
            with open(label_map_path, "r", encoding="utf-8") as f:
                label_map = json.load(f)
        except Exception:
            label_map = {}
    db = load_db()
    count = 0
    for p in SEED_DIR.iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower().lstrip(".")
        if ext not in ALLOWED:
            continue
        new_name = f"{uuid.uuid4().hex}.{ext}"
        dest = UPLOAD_DIR / secure_filename(new_name)
        shutil.copy2(p, dest)
        display_name = label_map.get(p.name) or infer_name_from_filename(p.name)
        db[new_name] = {"name": display_name}
        count += 1
    save_db(db)
    print(f"Seeded {count} images into {UPLOAD_DIR}")

KNOWN_ENCODINGS = []
KNOWN_NAMES = []
KNOWN_FILES = []

def _encodings_for_image(path: Path):
    try:
        img = face_recognition.load_image_file(str(path))
        boxes = face_recognition.face_locations(img)
        return face_recognition.face_encodings(img, boxes)
    except Exception:
        return []

def rebuild_seed_index():
    global KNOWN_ENCODINGS, KNOWN_NAMES, KNOWN_FILES
    KNOWN_ENCODINGS, KNOWN_NAMES, KNOWN_FILES = [], [], []
    if not SEED_DIR.exists():
        print("No seed directory; index is empty.")
        return
    seed_labels = {}
    sp = SEED_DIR / "labels.json"
    if sp.exists():
        try:
            with open(sp, "r", encoding="utf-8") as f:
                seed_labels = json.load(f)
        except Exception:
            seed_labels = {}
    count_imgs, count_faces = 0, 0
    for p in SEED_DIR.iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower().lstrip(".")
        if ext not in ALLOWED:
            continue
        encs = _encodings_for_image(p)
        if not encs:
            continue
        name = seed_labels.get(p.name) or infer_name_from_filename(p.name)
        for e in encs:
            KNOWN_ENCODINGS.append(e)
            KNOWN_NAMES.append(name)
            KNOWN_FILES.append(p.name)
            count_faces += 1
        count_imgs += 1
    print(f"Indexed {count_faces} faces from {count_imgs} seed images in {SEED_DIR}")

def recognize_against_seed(img_path: Path, tolerance: float):
    try:
        img = face_recognition.load_image_file(str(img_path))
    except Exception as e:
        return {"error": f"load failed: {e}"}, 400
    boxes = face_recognition.face_locations(img)
    encs = face_recognition.face_encodings(img, boxes)
    out = []
    if not encs:
        return {"faces_found": 0, "results": []}, 200
    if not KNOWN_ENCODINGS:
        for (t, r, b, l) in boxes:
            out.append({
                "status": "unknown",
                "box": [int(t), int(r), int(b), int(l)],
                "reason": "no_seed_faces_indexed"
            })
        return {"faces_found": len(encs), "results": out}, 200
    known_matrix = np.array(KNOWN_ENCODINGS)
    for enc, (t, r, b, l) in zip(encs, boxes):
        dists = face_recognition.face_distance(known_matrix, enc)
        idx = int(np.argmin(dists))
        best = float(dists[idx])
        if best <= tolerance:
            out.append({
                "status": "match",
                "box": [int(t), int(r), int(b), int(l)],
                "best_distance": best,
                "best_name": KNOWN_NAMES[idx],
                "best_seed_file": KNOWN_FILES[idx]
            })
        else:
            out.append({
                "status": "unknown",
                "box": [int(t), int(r), int(b), int(l)],
                "best_distance": best,
                "best_name": KNOWN_NAMES[idx],
                "best_seed_file": KNOWN_FILES[idx]
            })
    return {"faces_found": len(encs), "tolerance": tolerance, "results": out}, 200

@app.post("/upload")
def upload():
    f = request.files.get("file")
    if not f:
        return {"error": "no file"}, 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED:
        return {"error": "bad type"}, 400
    display_name = request.form.get("name")
    fname = f"{uuid.uuid4().hex}.{ext}"
    fpath = UPLOAD_DIR / secure_filename(fname)
    f.save(fpath)
    db = load_db()
    db[fname] = {"name": display_name or infer_name_from_filename(f.filename)}
    save_db(db)
    tol = float(request.args.get("tolerance", FACE_TOLERANCE))
    rec_json, code = recognize_against_seed(fpath, tol)
    base = {"stored_filename": fname, "stored_url": f"/image/{fname}"}
    base.update(rec_json if isinstance(rec_json, dict) else {})
    return base, code

@app.route("/image/<name>", methods=["GET"])
def image(name):
    return send_from_directory(UPLOAD_DIR, name, as_attachment=False)

@app.route("/image/<name>", methods=["DELETE"])
def delete_image(name):
    if secure_filename(name) != name:
        return {"error": "bad filename"}, 400
    path = (UPLOAD_DIR / name).resolve()
    try:
        if UPLOAD_DIR.resolve() not in path.parents:
            return {"error": "forbidden"}, 403
        if not path.exists():
            return {"error": "not found"}, 404
        os.remove(path)
        db = load_db()
        if name in db:
            db.pop(name, None)
            save_db(db)
        return {"ok": True, "deleted": name}
    except Exception as e:
        return {"error": str(e)}, 500

@app.get("/images")
def images_index():
    db = load_db()
    items = []
    for fn in os.listdir(UPLOAD_DIR):
        if fn.rsplit(".", 1)[-1].lower() not in ALLOWED:
            continue
        meta = db.get(fn, {"name": infer_name_from_filename(fn)})
        items.append({
            "filename": fn,
            "name": meta.get("name"),
            "url": f"/image/{fn}"
        })
    return jsonify(sorted(items, key=lambda x: x["name"] or ""))

@app.post("/label/<filename>")
def set_label(filename):
    path = UPLOAD_DIR / filename
    if not path.exists():
        return {"error": "not found"}, 404
    data = request.get_json(silent=True) or {}
    name = data.get("name")
    if not name:
        return {"error": "missing name"}, 400
    db = load_db()
    db[filename] = {"name": name}
    save_db(db)
    return {"ok": True, "filename": filename, "name": name}

def _seed_list():
    labels = {}
    lp = SEED_DIR / "labels.json"
    if lp.exists():
        try:
            with open(lp, "r", encoding="utf-8") as f:
                labels = json.load(f)
        except Exception:
            labels = {}
    files = []
    if SEED_DIR.exists():
        for fn in os.listdir(SEED_DIR):
            ext = fn.rsplit(".", 1)[-1].lower() if "." in fn else ""
            if ext in ALLOWED and (SEED_DIR / fn).is_file():
                files.append(fn)
    items = []
    for fn in sorted(files):
        items.append({
            "filename": fn,
            "name": labels.get(fn) or infer_name_from_filename(fn),
            "url": f"/seed/{fn}"
        })
    return items

@app.get("/seed_images")
def seed_images_json():
    return jsonify(_seed_list())

@app.get("/seed/<name>")
def seed_image(name):
    return send_from_directory(SEED_DIR, name, as_attachment=False)

@app.get("/seed")
def seed_gallery():
    items = _seed_list()
    figures = []
    for it in items:
        figures.append(
            f"""
            <figure style="display:inline-block;margin:12px;text-align:center">
                <img src="{it['url']}" style="max-width:250px;display:block;border:1px solid #ccc;padding:6px;border-radius:8px"/>
                <figcaption style="margin-top:6px;font-family:system-ui">{it['name']}</figcaption>
            </figure>
            """
        )
    html = f"""
    <html>
    <head><title>Seed Gallery</title></head>
    <body>
        <h1 style="font-family:system-ui">Seed Images</h1>
        {' '.join(figures) if figures else '<p>No seed images found.</p>'}
    </body>
    </html>
    """
    return html

@app.post("/reindex")
def reindex():
    rebuild_seed_index()
    return {"ok": True, "indexed_faces": len(KNOWN_ENCODINGS)}

@app.get("/ping")
def ping():
    return {"ok": True}

@app.get("/")
def gallery():
    db = load_db()
    imgs = [
        fn for fn in os.listdir(UPLOAD_DIR)
        if fn.rsplit(".", 1)[-1].lower() in ALLOWED and (UPLOAD_DIR / fn).is_file()
    ]
    imgs.sort()
    cards = []
    for fn in imgs:
        name = db.get(fn, {}).get("name") or infer_name_from_filename(fn)
        cards.append(f"""
        <div class="card" data-fn="{fn}" style="display:inline-block;margin:12px;text-align:center;font-family:system-ui">
          <img src="/image/{fn}" alt="{name}" style="max-width:250px;display:block;border:1px solid #ccc;padding:6px;border-radius:8px"/>
          <div style="margin-top:6px">{name}</div>
          <div style="margin-top:6px">
            <a href="/image/{fn}" target="_blank" style="margin-right:8px">Open</a>
            <button class="del" style="padding:6px 10px;border-radius:8px;border:1px solid #c00;background:#f44;color:#fff;cursor:pointer">
              Delete
            </button>
          </div>
        </div>
        """)
    html = f"""
    <html>
    <head><title>Uploads</title></head>
    <body style="font-family:system-ui">
      <h1>Uploads</h1>
      {' '.join(cards) if cards else '<p>No images yet.</p>'}
      <p style="margin-top:24px">Seed gallery: <a href="/seed">/seed</a></p>
      <script>
        document.addEventListener('click', async (e) => {{
          if (!e.target.matches('.del')) return;
          const card = e.target.closest('.card');
          const fn = card?.dataset.fn;
          if (!fn) return;
          if (!confirm('Delete ' + fn + '?')) return;
          try {{
            const res = await fetch('/image/' + encodeURIComponent(fn), {{ method: 'DELETE' }});
            const j = await res.json().catch(() => ({{}}));
            if (res.ok && j.ok) {{
              card.remove();
            }} else {{
              alert('Delete failed: ' + (j.error || JSON.stringify(j)));
            }}
          }} catch (err) {{
            alert('Delete error: ' + err);
          }}
        }});
      </script>
    </body>
    </html>
    """
    return html

if __name__ == "__main__":
    seed_if_needed()
    print("Saving uploads to:", os.path.abspath(UPLOAD_DIR))
    rebuild_seed_index()
    app.run(host="127.0.0.1", port=8000, debug=True)