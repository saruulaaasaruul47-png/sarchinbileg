import json
import os
import tkinter as tk

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image, ImageTk


# ================= CONFIG =================
ZAGVAR_FILE = "trained_model.json"
TANIGDAAGUI_NER = "Burtgelgui hereglegch"

NUUR_ILRUULEGCH = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ================= MODEL =================
def model_achaalah():
    if not os.path.exists(ZAGVAR_FILE):
        print("Model oldsongui")
        return {}

    try:
        with open(ZAGVAR_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Model unshihad aldaa garlaa: {e}")
        return {}

    if not isinstance(data, list):
        print("Model format buruu baina.")
        return {}

    db = {}
    for d in data:
        if "name" not in d or "embedding" not in d:
            continue

        emb = np.array(d["embedding"], dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm == 0:
            continue

        emb /= norm
        db.setdefault(d["name"], []).append(emb)

    return db


# ================= CAMERA =================
def kamer_neeh():
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            return cap
    return None


# ================= RECOGNITION =================
def huniig_todorhoiloh(emb, db, threshold=0.7):
    if not db:
        return TANIGDAAGUI_NER, 0

    best_name = TANIGDAAGUI_NER
    best_score = 0

    for name, emb_list in db.items():
        sims = [np.dot(e, emb) for e in emb_list]
        score = max(sims)

        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= threshold:
        return best_name, best_score

    return TANIGDAAGUI_NER, best_score


def neg_ner_neg_ur_dun(results):
    filtered = []
    seen_known = {}

    for r in results:
        name = r["name"]

        if name == TANIGDAAGUI_NER:
            filtered.append(r)
            continue

        existing_index = seen_known.get(name)
        if existing_index is None:
            seen_known[name] = len(filtered)
            filtered.append(r)
            continue

        if r["score"] > filtered[existing_index]["score"]:
            filtered[existing_index] = r

    return filtered


def bugd_nuuriig_tanih(frame, db):
    results = []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = NUUR_ILRUULEGCH.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        try:
            rep = DeepFace.represent(
                img_path=face,
                model_name="Facenet",
                detector_backend="skip",
                enforce_detection=False
            )

            emb = np.array(rep[0]["embedding"], dtype=np.float32)
            norm = np.linalg.norm(emb)
            if norm == 0:
                raise ValueError("Zero norm embedding")
            emb /= norm

            name, score = huniig_todorhoiloh(emb, db)

        except Exception:
            name, score = TANIGDAAGUI_NER, 0

        color = (255, 0, 255) if name != TANIGDAAGUI_NER else (255, 0, 100)

        results.append({
            "box": (x, y, w, h),
            "name": name,
            "score": score,
            "color": color
        })

    return neg_ner_neg_ur_dun(results)


def ur_dun_zurah(frame, results):
    for r in results:
        x, y, w, h = r["box"]
        text = f"{r['name']} ({r['score']:.2f})"

        cv2.rectangle(frame, (x, y), (x+w, y+h), r["color"], 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, r["color"], 2)


# ================= GUI =================
class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Face Recognition")
        self.root.geometry("600x460")
        self.root.minsize(560, 500)
        self.root.configure(bg="#1a0125")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.running = False
        self.cap = None
        self.db = model_achaalah()

        # ===== CARD =====
        self.card = tk.Frame(self.root, bg="#2a0a3d")
        self.card.pack(fill="both", expand=True, padx=15, pady=15)

        # ===== TITLE =====
        tk.Label(
            self.card,
            text="💜 Face Recognition",
            font=("Segoe UI Semibold", 20),
            fg="#f5d0fe",
            bg="#2a0a3d"
        ).pack(anchor="w", pady=(0, 8))

        # ===== STATUS =====
        self.status_text = tk.StringVar(value="STOPPED")
        self.status_label = tk.Label(
            self.card,
            textvariable=self.status_text,
            font=("Segoe UI", 10, "bold"),
            fg="#fb7185",
            bg="#14021f",
            padx=8,
            pady=4
        )
        self.status_label.pack(anchor="w", pady=(0, 8))

        # ===== VIDEO (FIXED HEIGHT) =====
        self.video_frame = tk.Frame(self.card, bg="#14021f", bd=2, relief="ridge")
        self.video_frame.pack(fill="x", pady=(0, 5))
        self.video_frame.config(height=320)
        self.video_frame.pack_propagate(False)

        self.video_label = tk.Label(self.video_frame, bg="#000")
        self.video_label.pack(fill="both")

        # ===== BUTTONS =====
        btn_frame = tk.Frame(self.card, bg="#2a0a3d")
        btn_frame.pack(pady=10)

        self.start_btn = tk.Button(
            btn_frame,
            text="▶ Camera neeh",
            command=self.start,
            bg="#c084fc",
            fg="#1a0125",
            activebackground="#a855f7",
            font=("Segoe UI Semibold", 10),
            bd=0,
            padx=16,
            pady=8,
            cursor="hand2"
        )
        self.start_btn.pack(side="left", padx=8)

        self.stop_btn = tk.Button(
            btn_frame,
            text="■ Camera haah",
            command=self.stop,
            bg="#f472b6",
            fg="#1a0125",
            activebackground="#ec4899",
            font=("Segoe UI Semibold", 10),
            bd=0,
            padx=16,
            pady=8,
            state="disabled",
            cursor="hand2"
        )
        self.stop_btn.pack(side="left", padx=8)

    # ===== LOGIC =====
    def start(self):
        if self.running:
            return

        self.cap = kamer_neeh()
        if self.cap is None:
            self.status_text.set("Camera oldsongui")
            return

        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

        self.status_text.set("💜 LIVE")
        self.update()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

        self.status_text.set("STOPPED")

    def on_close(self):
        self.stop()
        self.root.destroy()

    def update(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self.update)
            return

        frame = cv2.flip(frame, 1)

        results = bugd_nuuriig_tanih(frame, self.db)
        ur_dun_zurah(frame, results)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update)

    def run(self):
        self.root.mainloop()


# ================= RUN =================
if __name__ == "__main__":
    App().run()
