import json
import os
import shutil


BAAZ_HAVTAS = "database"
ZAGVAR_FILE = "trained_model.json"
ZURAG_ORGOTGOLUUD = (".jpg", ".jpeg", ".png")


def burtgeltei_humuus_haruulah():
    # Burtgeltei humuusiig niit zurgiin tootoi ni haruulna.
    if not os.path.exists(BAAZ_HAVTAS):
        print("Burtgeltei hun baihgui.")
        return []

    humuusiin_jagsaalt = []
    for hunii_ner in sorted(os.listdir(BAAZ_HAVTAS)):
        hunii_havtas = os.path.join(BAAZ_HAVTAS, hunii_ner)
        if os.path.isdir(hunii_havtas):
            zurguud = [
                file_ner
                for file_ner in os.listdir(hunii_havtas)
                if file_ner.lower().endswith(ZURAG_ORGOTGOLUUD)
            ]
            humuusiin_jagsaalt.append({"name": hunii_ner, "count": len(zurguud)})

    if not humuusiin_jagsaalt:
        print("Burtgeltei hun baihgui.")
        return []

    print("\n===== Burtgeltei humuus =====")
    for dugaar, hun in enumerate(humuusiin_jagsaalt, 1):
        print(f"  {dugaar}. {hun['name']}  ({hun['count']} zurag)")
    print("=============================\n")
    return humuusiin_jagsaalt


def modeloos_hun_hasah(hunii_ner):
    # ZAGVAR_FILE-aas songoson huniin embedding muruudiig hasna.
    if not os.path.exists(ZAGVAR_FILE):
        return

    try:
        with open(ZAGVAR_FILE, "r", encoding="utf-8") as file_obj:
            json_ogogdol = json.load(file_obj)
    except (json.JSONDecodeError, OSError):
        print(f"  '{ZAGVAR_FILE}' unshihad aldaa garlaa. Model update algaslaa.")
        return

    if not isinstance(json_ogogdol, list):
        print(f"  '{ZAGVAR_FILE}' format buruu baina. Model update algaslaa.")
        return

    tseverlesen_mur = [mur for mur in json_ogogdol if mur.get("name") != hunii_ner]

    with open(ZAGVAR_FILE, "w", encoding="utf-8") as file_obj:
        json.dump(tseverlesen_mur, file_obj, ensure_ascii=False)

    print(f"  '{hunii_ner}' model-oos ustgagdlaa.")


def huniig_ustgah(hunii_ner):
    # Songoson huniin folder bolon model dotorh embedding-g ustgana.
    hunii_havtas = os.path.join(BAAZ_HAVTAS, hunii_ner)

    if os.path.exists(hunii_havtas):
        shutil.rmtree(hunii_havtas)
        print(f"  '{hunii_ner}'-iin zurguud ustgagdlaa.")
    else:
        print(f"  '{hunii_ner}'-iin folder oldsongui.")

    modeloos_hun_hasah(hunii_ner)
    print(f"\n'{hunii_ner}' amjilttai ustgagdlaa!")


def ustgalt_ajilluulah():
    # CLI menu-r huniig songoj ustgana.
    while True:
        humuusiin_jagsaalt = burtgeltei_humuus_haruulah()
        if not humuusiin_jagsaalt:
            break

        print("Ustgah huniin dugaariig oruulna uu (0 = garah):")
        try:
            songolt = int(input(">>> ").strip())
        except ValueError:
            print("Zuvhun too oruulna uu!")
            continue

        if songolt == 0:
            print("Garlaa.")
            break

        if 1 <= songolt <= len(humuusiin_jagsaalt):
            hunii_ner = humuusiin_jagsaalt[songolt - 1]["name"]
            batalgaajuulalt = input(f"'{hunii_ner}'-g ustgah uu? (y/n): ").strip().lower()
            if batalgaajuulalt == "y":
                huniig_ustgah(hunii_ner)
            else:
                print("Tsutslalaa.")
        else:
            print("Buruu dugaar!")


if __name__ == "__main__":
    ustgalt_ajilluulah()