import os
import tkinter as tk

import cv2
from PIL import Image, ImageTk


# ================= CONFIG =================
BAAZ_HAVTAS = "database"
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


def env_bool_unshih(tulhuur_ner, anhdagch_utga=True):
    tuuhii_utga = os.getenv(tulhuur_ner)
    if tuuhii_utga is None:
        return anhdagch_utga
    return tuuhii_utga.strip().lower() in ("1", "true", "yes", "on")


# ================= CAMERA =================
def kamer_neeh():
    ashiglah_backenduud = [cv2.CAP_ANY]
    if os.name == "nt":
        ashiglah_backenduud = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    songomol_index = env_too_unshih("FR_CAMERA_INDEX", 1, hamgiin_baga=0)
    candid_indexuud = [songomol_index] + [
        index for index in range(0, 6) if index != songomol_index
    ]

    for kamer_index in candid_indexuud:
        for backend in ashiglah_backenduud:
            cap = cv2.VideoCapture(kamer_index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            amjilttai, _ = cap.read()
            if amjilttai:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap

            cap.release()
    return None


def hamgiin_tom_nuur_oloh(kadr, hamgiin_baga_hemjee=80):
    saaral_kadr = cv2.cvtColor(kadr, cv2.COLOR_BGR2GRAY)
    ilersen_nuuruud = NUUR_ILRUULEGCH.detectMultiScale(
        saaral_kadr,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(hamgiin_baga_hemjee, hamgiin_baga_hemjee),
    )

    if len(ilersen_nuuruud) == 0:
        return None, None

    x, y, urgun, undur = max(ilersen_nuuruud, key=lambda box: box[2] * box[3])

    urgun_padding = int(urgun * 0.15)
    undur_padding = int(undur * 0.15)
    x1 = max(0, x - urgun_padding)
    y1 = max(0, y - undur_padding)
    x2 = min(kadr.shape[1], x + urgun + urgun_padding)
    y2 = min(kadr.shape[0], y + undur + undur_padding)

    nuur_tasalbar = kadr[y1:y2, x1:x2]
    if nuur_tasalbar.size == 0:
        return None, None

    nuur_tasalbar = cv2.resize(nuur_tasalbar, (160, 160))
    return nuur_tasalbar, (x1, y1, x2 - x1, y2 - y1)


# ================= GUI =================
class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Face Register")
        self.root.geometry("620x560")
        self.root.minsize(580, 540)
        self.root.configure(bg="#1a0125")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.running = False
        self.capturing = False
        self.cap = None

        self.capture_every = env_too_unshih("FR_REGISTER_CAPTURE_EVERY", 3, hamgiin_baga=1)
        self.min_face_size = env_too_unshih("FR_REGISTER_FACE_MIN_SIZE", 80, hamgiin_baga=20)
        self.selfie_mirror = env_bool_unshih("FR_SELFIE_MIRROR", anhdagch_utga=True)

        self.person_name = ""
        self.person_folder = ""
        self.target_count = 50
        self.saved_count = 0
        self.capture_tick = 0

        self.card = tk.Frame(self.root, bg="#2a0a3d")
        self.card.pack(fill="both", expand=True, padx=15, pady=15)

        tk.Label(
            self.card,
            text="Face Register",
            font=("Segoe UI Semibold", 20),
            fg="#f5d0fe",
            bg="#2a0a3d",
        ).pack(anchor="w", pady=(0, 8))

        self.status_text = tk.StringVar(value="STOPPED")
        self.status_label = tk.Label(
            self.card,
            textvariable=self.status_text,
            font=("Segoe UI", 10, "bold"),
            fg="#fb7185",
            bg="#14021f",
            padx=8,
            pady=4,
        )
        self.status_label.pack(anchor="w", pady=(0, 8))

        info_frame = tk.Frame(self.card, bg="#2a0a3d")
        info_frame.pack(fill="x", pady=(0, 8))

        tk.Label(
            info_frame,
            text="Ner",
            font=("Segoe UI", 10, "bold"),
            fg="#f5d0fe",
            bg="#2a0a3d",
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.name_entry = tk.Entry(
            info_frame,
            font=("Segoe UI", 10),
            bg="#14021f",
            fg="#f5d0fe",
            insertbackground="#f5d0fe",
            bd=0,
            relief="flat",
            width=22,
        )
        self.name_entry.grid(row=0, column=1, sticky="w", padx=(0, 16))

        tk.Label(
            info_frame,
            text="Too",
            font=("Segoe UI", 10, "bold"),
            fg="#f5d0fe",
            bg="#2a0a3d",
        ).grid(row=0, column=2, sticky="w", padx=(0, 8))

        self.count_entry = tk.Entry(
            info_frame,
            font=("Segoe UI", 10),
            bg="#14021f",
            fg="#f5d0fe",
            insertbackground="#f5d0fe",
            bd=0,
            relief="flat",
            width=8,
        )
        self.count_entry.insert(0, "50")
        self.count_entry.grid(row=0, column=3, sticky="w")

        self.video_frame = tk.Frame(self.card, bg="#14021f", bd=2, relief="ridge")
        self.video_frame.pack(fill="x", pady=(0, 8))
        self.video_frame.config(height=320)
        self.video_frame.pack_propagate(False)

        self.video_label = tk.Label(self.video_frame, bg="#000")
        self.video_label.pack(fill="both")

        self.progress_text = tk.StringVar(value="Capturing: 0/0")
        self.progress_label = tk.Label(
            self.card,
            textvariable=self.progress_text,
            font=("Segoe UI", 10, "bold"),
            fg="#f5d0fe",
            bg="#2a0a3d",
        )
        self.progress_label.pack(anchor="w", pady=(0, 8))

        btn_frame = tk.Frame(self.card, bg="#2a0a3d")
        btn_frame.pack(pady=10)

        self.start_btn = tk.Button(
            btn_frame,
            text="Camera neeh",
            command=self.start_camera,
            bg="#c084fc",
            fg="#1a0125",
            activebackground="#a855f7",
            font=("Segoe UI Semibold", 10),
            bd=0,
            padx=16,
            pady=8,
            cursor="hand2",
        )
        self.start_btn.pack(side="left", padx=8)

        self.capture_btn = tk.Button(
            btn_frame,
            text="Burtgej ehleh",
            command=self.start_capture,
            bg="#22d3ee",
            fg="#082f49",
            activebackground="#06b6d4",
            font=("Segoe UI Semibold", 10),
            bd=0,
            padx=16,
            pady=8,
            state="disabled",
            cursor="hand2",
        )
        self.capture_btn.pack(side="left", padx=8)

        self.stop_btn = tk.Button(
            btn_frame,
            text="Camera haah",
            command=self.stop_camera,
            bg="#f472b6",
            fg="#1a0125",
            activebackground="#ec4899",
            font=("Segoe UI Semibold", 10),
            bd=0,
            padx=16,
            pady=8,
            state="disabled",
            cursor="hand2",
        )
        self.stop_btn.pack(side="left", padx=8)

    # ===== LOGIC =====
    def start_camera(self):
        if self.running:
            return

        self.cap = kamer_neeh()
        if self.cap is None:
            self.status_text.set("Camera oldsongui")
            return

        self.running = True
        self.start_btn.config(state="disabled")
        self.capture_btn.config(state="normal")
        self.stop_btn.config(state="normal")
        self.status_text.set("LIVE")
        self.update()

    def stop_camera(self):
        self.running = False
        self.capturing = False

        if self.cap:
            self.cap.release()
            self.cap = None

        self.start_btn.config(state="normal")
        self.capture_btn.config(state="disabled")
        self.stop_btn.config(state="disabled")
        self.status_text.set("STOPPED")

    def validate_form(self):
        person_name = self.name_entry.get().strip()
        if not person_name:
            self.status_text.set("Ner oruulna uu")
            return None, None

        try:
            target_count = max(1, int(self.count_entry.get().strip()))
        except ValueError:
            self.status_text.set("Too buruu baina")
            return None, None

        return person_name, target_count

    def start_capture(self):
        if not self.running:
            self.status_text.set("Ehleed camera neene uu")
            return

        person_name, target_count = self.validate_form()
        if person_name is None:
            return

        person_folder = os.path.join(BAAZ_HAVTAS, person_name)
        os.makedirs(person_folder, exist_ok=True)

        self.person_name = person_name
        self.person_folder = person_folder
        self.target_count = target_count
        self.saved_count = 0
        self.capture_tick = 0
        self.capturing = True

        self.progress_text.set(f"Capturing: {self.saved_count}/{self.target_count}")
        self.status_text.set(f"Capturing: {self.person_name}")

    def draw_progress(self, frame):
        if self.target_count <= 0:
            return

        progress_urgun = int((self.saved_count / self.target_count) * 400)
        cv2.rectangle(frame, (20, 30), (420, 55), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 30), (20 + progress_urgun, 55), (0, 255, 0), -1)
        cv2.putText(
            frame,
            f"Capturing: {self.saved_count}/{self.target_count}",
            (20, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

    def update(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self.update)
            return

        if self.selfie_mirror:
            frame = cv2.flip(frame, 1)

        display_frame = frame.copy()

        if self.capturing:
            nuur_tasalbar, box = hamgiin_tom_nuur_oloh(frame, hamgiin_baga_hemjee=self.min_face_size)

            if box is not None:
                x, y, urgun, undur = box
                cv2.rectangle(display_frame, (x, y), (x + urgun, y + undur), (0, 255, 0), 2)
                cv2.putText(
                    display_frame,
                    "Face detected",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                if self.capture_tick % self.capture_every == 0 and self.saved_count < self.target_count:
                    zurag_zam = os.path.join(self.person_folder, f"{self.saved_count}.jpg")
                    cv2.imwrite(zurag_zam, nuur_tasalbar)
                    self.saved_count += 1
                    self.progress_text.set(f"Capturing: {self.saved_count}/{self.target_count}")
            else:
                cv2.putText(
                    display_frame,
                    "No face - look at camera",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            self.capture_tick += 1
            self.draw_progress(display_frame)

            if self.saved_count >= self.target_count:
                self.capturing = False
                self.status_text.set(
                    f"{self.person_name} done ({self.saved_count} zurag). train.py ajilluulna uu."
                )

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    App().run()