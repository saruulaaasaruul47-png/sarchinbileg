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
EMBEDDING_HEMJEE = (160, 160)

NUUR_ILRUULEGCH = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def env_too_unshih(tulhuur_ner, anhdagch_utga, hamgiin_baga=0):
    tuuhii_utga = os.getenv(tulhuur_ner, str(anhdagch_utga))
    try:
        too_utga = int(tuuhii_utga)
    except ValueError:
        too_utga = anhdagch_utga
    return max(hamgiin_baga, too_utga)


def env_float_unshih(tulhuur_ner, anhdagch_utga, hamgiin_baga=None, hamgiin_ih=None):
    tuuhii_utga = os.getenv(tulhuur_ner, str(anhdagch_utga))
    try:
        float_utga = float(tuuhii_utga)
    except ValueError:
        float_utga = float(anhdagch_utga)

    if hamgiin_baga is not None:
        float_utga = max(float_utga, hamgiin_baga)
    if hamgiin_ih is not None:
        float_utga = min(float_utga, hamgiin_ih)
    return float_utga


TANILT_BOSGO = env_float_unshih("FR_RECOG_THRESHOLD", 0.78, hamgiin_baga=0.0, hamgiin_ih=1.0)
YALGAA_BOSGO = env_float_unshih("FR_RECOG_MARGIN", 0.05, hamgiin_baga=0.0, hamgiin_ih=1.0)
TOPK_DUNDAJ_HEMJEE = env_too_unshih("FR_RECOG_TOPK", 5, hamgiin_baga=1)
MIN_NUUR_HEMJEE = env_too_unshih("FR_RECOG_FACE_MIN_SIZE", 80, hamgiin_baga=20)
NUUR_PADDING_HARITSAA = env_float_unshih(
    "FR_RECOG_FACE_PADDING", 0.15, hamgiin_baga=0.0, hamgiin_ih=0.5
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

    humuusiin_embeddinguud = {}
    for d in data:
        if "name" not in d or "embedding" not in d:
            continue

        emb = np.array(d["embedding"], dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm == 0:
            continue

        emb /= norm
        humuusiin_embeddinguud.setdefault(d["name"], []).append(emb)

    db = {}
    for ner, emb_jagsaalt in humuusiin_embeddinguud.items():
        centroid = np.mean(np.stack(emb_jagsaalt, axis=0), axis=0)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm == 0:
            continue

        centroid = centroid / centroid_norm
        db[ner] = {"embeddings": emb_jagsaalt, "centroid": centroid.astype(np.float32)}

    niit_embedding = sum(len(v["embeddings"]) for v in db.values())
    print(f"Model load hiigdlee: {len(db)} hun, {niit_embedding} embedding")
    return db


# ================= CAMERA =================
def kamer_neeh():
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            return cap
    return None


# ================= RECOGNITION =================
def neg_hund_onoonii_tootsoo(emb, emb_jagsaalt, centroid, topk_hemjee):
    sims = [float(np.dot(e, emb)) for e in emb_jagsaalt]
    sims.sort(reverse=True)
    ashiglah_topk = min(topk_hemjee, len(sims))
    topk_dundaj = float(np.mean(sims[:ashiglah_topk]))
    centroid_onoo = float(np.dot(centroid, emb))
    # Top-k ni outlier-iin nuluug buuruulna, centroid ni niit huviirlittei niitsne.
    niilber_onoo = (topk_dundaj * 0.7) + (centroid_onoo * 0.3)
    return niilber_onoo


def huniig_todorhoiloh(emb, db, threshold=TANILT_BOSGO, margin=YALGAA_BOSGO, topk=TOPK_DUNDAJ_HEMJEE):
    if not db:
        return TANIGDAAGUI_NER, 0

    onoony_ereglelt = []
    for name, medeelel in db.items():
        score = neg_hund_onoonii_tootsoo(
            emb=emb,
            emb_jagsaalt=medeelel["embeddings"],
            centroid=medeelel["centroid"],
            topk_hemjee=topk,
        )
        onoony_ereglelt.append((name, score))

    onoony_ereglelt.sort(key=lambda item: item[1], reverse=True)
    best_name, best_score = onoony_ereglelt[0]

    if best_score < threshold:
        return TANIGDAAGUI_NER, best_score

    if len(onoony_ereglelt) > 1:
        daraagiin_onoo = onoony_ereglelt[1][1]
        if (best_score - daraagiin_onoo) < margin:
            return TANIGDAAGUI_NER, best_score

    return best_name, best_score


def nuur_tasalbar_beldeh(frame, x, y, w, h, padding_haritsaa=NUUR_PADDING_HARITSAA):
    urgun_padding = int(w * padding_haritsaa)
    undur_padding = int(h * padding_haritsaa)

    x1 = max(0, x - urgun_padding)
    y1 = max(0, y - undur_padding)
    x2 = min(frame.shape[1], x + w + urgun_padding)
    y2 = min(frame.shape[0], y + h + undur_padding)

    nuur_tasalbar = frame[y1:y2, x1:x2]
    if nuur_tasalbar.size == 0:
        return None

    return cv2.resize(nuur_tasalbar, EMBEDDING_HEMJEE)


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
    faces = NUUR_ILRUULEGCH.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(MIN_NUUR_HEMJEE, MIN_NUUR_HEMJEE),
    )

    for (x, y, w, h) in faces:
        face = nuur_tasalbar_beldeh(frame, x, y, w, h)
        if face is None:
            continue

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
        print(
            f"Recognition settings -> threshold: {TANILT_BOSGO:.2f}, margin: {YALGAA_BOSGO:.2f}, "
            f"topk: {TOPK_DUNDAJ_HEMJEE}, min_face: {MIN_NUUR_HEMJEE}"
        )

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


if __name__ == "__main__":
    App().run()