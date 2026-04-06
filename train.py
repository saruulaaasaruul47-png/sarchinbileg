import json
import os

import cv2
import numpy as np
from deepface import DeepFace


BAAZ_HAVTAS = "database"
ZAGVAR_FILE = "trained_model.json"
NUUR_ILRUULEGCH = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def env_too_unshih(tulhuur_ner, anhdagch_utga, hamgiin_baga=1):
    # Env-s integer unshina; buruu bol anhdagch utga avna.
    tuuhii_utga = os.getenv(tulhuur_ner, str(anhdagch_utga))
    try:
        too_utga = int(tuuhii_utga)
    except ValueError:
        too_utga = anhdagch_utga
    return max(hamgiin_baga, too_utga)


def env_bool_unshih(tulhuur_ner, anhdagch_utga=False):
    # Env-s bool unshina.
    tuuhii_utga = os.getenv(tulhuur_ner)
    if tuuhii_utga is None:
        return anhdagch_utga
    return tuuhii_utga.strip().lower() in ("1", "true", "yes", "on")


def hamgiin_tom_nuur_oloh(zurag, hamgiin_baga_hemjee=80):
    # Zuragnaas hamgiin tom nuuriig olj, 160x160 bolgon butsaana.
    saaral_zurag = cv2.cvtColor(zurag, cv2.COLOR_BGR2GRAY)
    ilersen_nuuruud = NUUR_ILRUULEGCH.detectMultiScale(
        saaral_zurag,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(hamgiin_baga_hemjee, hamgiin_baga_hemjee),
    )

    if len(ilersen_nuuruud) == 0:
        return None

    x, y, urgun, undur = max(ilersen_nuuruud, key=lambda b: b[2] * b[3])

    urgun_padding = int(urgun * 0.15)
    undur_padding = int(undur * 0.15)
    x1 = max(0, x - urgun_padding)
    y1 = max(0, y - undur_padding)
    x2 = min(zurag.shape[1], x + urgun + urgun_padding)
    y2 = min(zurag.shape[0], y + undur + undur_padding)

    nuur_tasalbar = zurag[y1:y2, x1:x2]
    if nuur_tasalbar.size == 0:
        return None

    return cv2.resize(nuur_tasalbar, (160, 160))


def surgaltad_nuur_beldeh(zurag, hamgiin_baga_hemjee=80, albadan_ilruuleh=False):
    # Training-d oroh nuuriig beltgene.
    if zurag is None:
        return None

    if len(zurag.shape) == 2:
        zurag = cv2.cvtColor(zurag, cv2.COLOR_GRAY2BGR)
    elif len(zurag.shape) == 3 and zurag.shape[2] == 4:
        zurag = cv2.cvtColor(zurag, cv2.COLOR_BGRA2BGR)

    undur, urgun = zurag.shape[:2]
    if not albadan_ilruuleh and undur <= 220 and urgun <= 220:
        return cv2.resize(zurag, (160, 160))

    return hamgiin_tom_nuur_oloh(zurag, hamgiin_baga_hemjee=hamgiin_baga_hemjee)


def embedding_vector_bolgoh(embedding_zuil):
    # Embedding-g float32 normalize hiisen 1D list bolgono.
    vector = np.asarray(embedding_zuil, dtype=np.float32).reshape(-1)
    if vector.size == 0:
        return None

    norm_utga = float(np.linalg.norm(vector))
    if norm_utga == 0:
        return None

    return (vector / norm_utga).tolist()


def batch_embedding_bodoh(batch_nuuruud, batch_medeelel, zagvar_ner, hadgalah_jagsaalt):
    # Batch-aar embedding bodno.
    # Batch aldaa garval neg negeer ni retry hiine.
    algassanii_too = 0

    try:
        ur_dun = DeepFace.represent(
            img_path=batch_nuuruud,
            model_name=zagvar_ner,
            detector_backend="skip",
            enforce_detection=False,
        )

        if ur_dun and isinstance(ur_dun[0], dict):
            ur_dun = [ur_dun]

        if len(ur_dun) != len(batch_nuuruud):
            raise ValueError(f"unexpected embedding count ({len(ur_dun)} != {len(batch_nuuruud)})")

        for mur_medeelel, neg_ur_dun in zip(batch_medeelel, ur_dun):
            if not neg_ur_dun:
                algassanii_too += 1
                print(f"skip empty-embedding: {mur_medeelel['path']}")
                continue

            vector = embedding_vector_bolgoh(neg_ur_dun[0].get("embedding"))
            if vector is None:
                algassanii_too += 1
                print(f"skip invalid-vector: {mur_medeelel['path']}")
                continue

            hadgalah_jagsaalt.append({"name": mur_medeelel["name"], "embedding": vector})

    except Exception as aldaa:
        print(f"Batch embedding failed ({len(batch_nuuruud)} images), retrying one-by-one: {aldaa}")

        for mur_medeelel, neg_nuur in zip(batch_medeelel, batch_nuuruud):
            try:
                ur_dun = DeepFace.represent(
                    img_path=neg_nuur,
                    model_name=zagvar_ner,
                    detector_backend="skip",
                    enforce_detection=False,
                )
                if not ur_dun:
                    algassanii_too += 1
                    print(f"skip empty-embedding: {mur_medeelel['path']}")
                    continue

                vector = embedding_vector_bolgoh(ur_dun[0].get("embedding"))
                if vector is None:
                    algassanii_too += 1
                    print(f"skip invalid-vector: {mur_medeelel['path']}")
                    continue

                hadgalah_jagsaalt.append({"name": mur_medeelel["name"], "embedding": vector})
            except Exception as dotor_aldaa:
                algassanii_too += 1
                print(f"skip embed-error: {mur_medeelel['path']} -> {dotor_aldaa}")

    return algassanii_too


def zurgiin_jagsaalt_avah():
    # database/<hun>/ dotorh zurguudiin jagsaalt avna.
    buh_zurgiin_jagsaalt = []
    if not os.path.exists(BAAZ_HAVTAS):
        return buh_zurgiin_jagsaalt

    for hunii_ner in sorted(os.listdir(BAAZ_HAVTAS)):
        hunii_havtas = os.path.join(BAAZ_HAVTAS, hunii_ner)
        if not os.path.isdir(hunii_havtas):
            continue

        for zurag_ner in sorted(os.listdir(hunii_havtas)):
            if zurag_ner.lower().endswith((".jpg", ".jpeg", ".png")):
                buh_zurgiin_jagsaalt.append(
                    {"name": hunii_ner, "path": os.path.join(hunii_havtas, zurag_ner)}
                )

    return buh_zurgiin_jagsaalt


def surgalt_ajilluulah():
    # Burtgeliin zurguudaas embedding bodoj ZAGVAR_FILE ruu hadgalna.
    buh_zurag = zurgiin_jagsaalt_avah()
    if not buh_zurag:
        print("No training images found in database/. Register first.")
        return

    ashiglah_zagvar = "Facenet"
    batch_hemjee = env_too_unshih("FR_TRAIN_BATCH_SIZE", 16, hamgiin_baga=1)
    min_nuur_hemjee = env_too_unshih("FR_TRAIN_FACE_MIN_SIZE", 80, hamgiin_baga=20)
    progress_hevleh_alham = env_too_unshih("FR_TRAIN_PROGRESS_EVERY", 20, hamgiin_baga=1)
    albadan_ilruuleh = env_bool_unshih("FR_TRAIN_FORCE_DETECT", anhdagch_utga=False)

    davhtsahgui_humuus = sorted({mur["name"] for mur in buh_zurag})
    print(f"Found {len(davhtsahgui_humuus)} people, {len(buh_zurag)} images.")
    print(
        f"Settings -> model: {ashiglah_zagvar}, batch_size: {batch_hemjee}, "
        f"min_face_size: {min_nuur_hemjee}, force_detect: {albadan_ilruuleh}"
    )

    hadgalah_embeddinguud = []
    algassanii_niit = 0
    odoogiin_batch_nuuruud = []
    odoogiin_batch_medeelel = []

    for dugaar, mur in enumerate(buh_zurag, start=1):
        zurag = cv2.imread(mur["path"])
        if zurag is None:
            algassanii_niit += 1
            print(f"[{dugaar}/{len(buh_zurag)}] skip unreadable: {mur['path']}")
            continue

        beldsen_nuur = surgaltad_nuur_beldeh(
            zurag,
            hamgiin_baga_hemjee=min_nuur_hemjee,
            albadan_ilruuleh=albadan_ilruuleh,
        )
        if beldsen_nuur is None:
            algassanii_niit += 1
            print(f"[{dugaar}/{len(buh_zurag)}] skip no-face: {mur['path']}")
            continue

        odoogiin_batch_nuuruud.append(beldsen_nuur)
        odoogiin_batch_medeelel.append(mur)

        if len(odoogiin_batch_nuuruud) >= batch_hemjee:
            algassanii_niit += batch_embedding_bodoh(
                odoogiin_batch_nuuruud,
                odoogiin_batch_medeelel,
                zagvar_ner=ashiglah_zagvar,
                hadgalah_jagsaalt=hadgalah_embeddinguud,
            )
            odoogiin_batch_nuuruud = []
            odoogiin_batch_medeelel = []

        if dugaar % progress_hevleh_alham == 0 or dugaar == len(buh_zurag):
            print(
                f"[{dugaar}/{len(buh_zurag)}] progress -> saved: {len(hadgalah_embeddinguud)}, "
                f"skipped: {algassanii_niit}"
            )

    if odoogiin_batch_nuuruud:
        algassanii_niit += batch_embedding_bodoh(
            odoogiin_batch_nuuruud,
            odoogiin_batch_medeelel,
            zagvar_ner=ashiglah_zagvar,
            hadgalah_jagsaalt=hadgalah_embeddinguud,
        )

    with open(ZAGVAR_FILE, "w", encoding="utf-8") as file_obj:
        json.dump(hadgalah_embeddinguud, file_obj, ensure_ascii=False)

    print("")
    print("Training done.")
    print(f"Saved embeddings: {len(hadgalah_embeddinguud)}")
    print(f"Skipped: {algassanii_niit}")
    print(f"Output: {ZAGVAR_FILE}")


if __name__ == "__main__":
    surgalt_ajilluulah()