"""
Nécessite : 
    rps_model.h5 + class_indices.json générés par 1_train_model.py

Contrôles :
    ESPACE  →  Lancer le compte à rebours
    R       →  Reset du score
    Q / ESC →  Quitter
"""

import cv2
import numpy as np
import tensorflow as tf
import json
import random
import argparse
import time
from collections import deque

# ─── Arguments ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model",     type=str,   default="rps_model.h5")
parser.add_argument("--camera",    type=int,   default=0)
parser.add_argument("--conf",      type=float, default=0.65)
parser.add_argument("--countdown", type=int,   default=3, help="Durée chrono en secondes")
args = parser.parse_args()

# ─── Chargement modèle ────────────────────────────────────────────────────────
print("⏳ Chargement du modèle...")
model = tf.keras.models.load_model(args.model)
with open("class_indices.json") as f:
    CLASS_MAP = json.load(f)
CLASSES  = [CLASS_MAP[str(i)] for i in range(len(CLASS_MAP))]
IMG_SIZE = (224, 224)

# ─── Constantes visuelles ─────────────────────────────────────────────────────
SYMBOL = {"rock": "PIERRE", "paper": "FEUILLE", "scissors": "CISEAUX"}
EMOJI  = {"rock": "PIERRE ✊", "paper": "FEUILLE ✋", "scissors": "CISEAUX ✌"}

C_GREEN  = (60,  220, 100)
C_RED    = (60,   60, 220)
C_BLUE   = (220, 120,  60)
C_GOLD   = (40,  200, 220)
C_WHITE  = (240, 240, 240)
C_DARK   = ( 18,  18,  25)
C_MID    = ( 35,  35,  50)
C_ACCENT = (180,  80, 220)

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}

def get_outcome(player, ai):
    if player == ai: return "draw"
    return "win" if BEATS[player] == ai else "lose"

def ai_choice():
    return random.choice(CLASSES)

# ─── Prétraitement ────────────────────────────────────────────────────────────
def predict_hand(frame, rx, ry, rw, rh):
    crop  = frame[ry:ry+rh, rx:rx+rw]
    img   = cv2.resize(crop, IMG_SIZE).astype("float32") / 255.0
    preds = model.predict(np.expand_dims(img, 0), verbose=0)[0]
    idx   = int(np.argmax(preds))
    return CLASSES[idx], float(preds[idx]), preds

# ─── Helpers dessin ───────────────────────────────────────────────────────────
def txt(img, text, pos, scale=0.8, color=C_WHITE, thick=2, font=cv2.FONT_HERSHEY_DUPLEX):
    cv2.putText(img, text, pos, font, scale, C_DARK,  thick+2)
    cv2.putText(img, text, pos, font, scale, color,   thick)

def filled_rect(img, pt1, pt2, color, alpha=0.55):
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

def draw_progress_arc(img, cx, cy, r, progress, color, thick=10):
    angle = int(360 * progress)
    cv2.ellipse(img, (cx, cy), (r, r), -90, 0, 360,  (50, 50, 60), thick)
    cv2.ellipse(img, (cx, cy), (r, r), -90, 0, angle, color,        thick)

# ─── Dessin de la carte choix (machine ou joueur) ─────────────────────────────
def draw_card(canvas, x, y, w, h, move, title, border_color, revealed):
    filled_rect(canvas, (x, y), (x+w, y+h), C_MID, alpha=0.75)
    cv2.rectangle(canvas, (x, y), (x+w, y+h), border_color, 2)
    txt(canvas, title, (x + 10, y - 12), 0.7, border_color, 2)

    if revealed and move:
        label = SYMBOL.get(move, "?")
        # Grande icône au centre
        font_scale = 1.0
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 2)
        txt(canvas, label, (x + w//2 - tw//2, y + h//2 + th//2), font_scale, C_WHITE, 2)
    else:
        txt(canvas, "?", (x + w//2 - 18, y + h//2 + 20), 2.5, (80, 80, 100), 4)

# ─── Webcam ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(args.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("❌ Impossible d'ouvrir la caméra."); exit(1)

ret, test_frame = cap.read()
H, W = test_frame.shape[:2]

# ─── ROI joueur = moitié droite ───────────────────────────────────────────────
MARGIN   = 20
ROI_X    = W // 2 + MARGIN
ROI_Y    = 110
ROI_W    = W // 2 - MARGIN * 2
ROI_H    = H - 220

# Carte machine = moitié gauche
CARD_X   = MARGIN
CARD_Y   = 110
CARD_W   = W // 2 - MARGIN * 2
CARD_H   = H - 220

# ─── State ────────────────────────────────────────────────────────────────────
state           = "waiting"    # waiting → countdown → reveal
countdown_start = 0.0
player_move     = ""
ai_move         = ""
outcome         = ""
SCORE           = {"win": 0, "lose": 0, "draw": 0}
history         = deque(maxlen=5)
fps_buf         = deque(maxlen=30)
prev_t          = time.time()
REVEAL_DURATION = 2.8

print("\n🎮  Rock Paper Scissors — Écran splitté + chrono")
print(f"    Chrono : {args.countdown}s  |  ESPACE → Jouer  |  R → Reset  |  Q → Quitter\n")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)

    now = time.time()
    fps_buf.append(1 / max(now - prev_t, 1e-6))
    prev_t = now
    fps = np.mean(fps_buf)

    # ── Prédiction live ──────────────────────────────────────────────────────
    live_label, live_conf, live_preds = predict_hand(frame, ROI_X, ROI_Y, ROI_W, ROI_H)
    conf_ok = live_conf >= args.conf

    # ── Canvas ───────────────────────────────────────────────────────────────
    canvas = frame.copy()
    filled_rect(canvas, (0, 0), (W, H), C_DARK, alpha=0.30)

    # ── Header ───────────────────────────────────────────────────────────────
    filled_rect(canvas, (0, 0), (W, 95), C_MID, alpha=0.90)
    txt(canvas, "ROCK  PAPER  SCISSORS", (W//2 - 190, 48), 1.1, C_ACCENT, 2)
    txt(canvas, f"FPS {fps:.0f}", (12, 35), 0.5, (90, 90, 110), 1)

    # Score central dans le header
    sw = f"{SCORE['win']}"
    sl = f"{SCORE['lose']}"
    txt(canvas, sw,       (W//2 - 95, 75), 1.1, C_GREEN, 3)
    txt(canvas, ":",      (W//2 - 12, 75), 1.1, C_WHITE, 2)
    txt(canvas, sl,       (W//2 + 25, 75), 1.1, C_RED,   3)
    txt(canvas, "Vous",   (W//2 - 115, 92), 0.42, (110,200,110), 1)
    txt(canvas, "Machine",(W//2 +  20, 92), 0.42, (110,130,200), 1)

    # Égalités
    txt(canvas, f"Egalites: {SCORE['draw']}", (W//2 - 62, 92), 0.4, (160,160,100), 1)

    # ── Ligne centrale ───────────────────────────────────────────────────────
    cv2.line(canvas, (W//2, 95), (W//2, H - 55), (70, 70, 90), 2)

    # ── Gestion des états ────────────────────────────────────────────────────
    elapsed = now - countdown_start

    if state == "waiting":
        # Carte machine cachée
        draw_card(canvas, CARD_X, CARD_Y, CARD_W, CARD_H,
                  None, "MACHINE", C_BLUE, revealed=False)

        # Instruction
        msg = "ESPACE pour jouer !" if conf_ok else "Placez votre main dans le cadre"
        msg_color = C_GREEN if conf_ok else C_GOLD
        txt(canvas, msg, (CARD_X + CARD_W//2 - len(msg)*5, CARD_Y + CARD_H + 30),
            0.65, msg_color, 1)

        # Historique
        txt(canvas, "Historique :", (CARD_X, CARD_Y + CARD_H - 5 - len(history)*26), 0.5, (110,110,140), 1)
        for i, h in enumerate(history):
            col = C_GREEN if "WIN" in h else (C_RED if "LOSE" in h else C_GOLD)
            txt(canvas, h, (CARD_X, CARD_Y + CARD_H + 5 - (len(history)-i-1)*26 - 55),
                0.48, col, 1)

    elif state == "countdown":
        remaining = args.countdown - elapsed
        if remaining <= 0:
            # Capture !
            player_move = live_label if conf_ok else random.choice(CLASSES)
            ai_move     = ai_choice()
            outcome     = get_outcome(player_move, ai_move)
            SCORE[outcome] += 1
            outcome_sym = {"win": "WIN", "lose": "LOSE", "draw": "DRAW"}
            history.appendleft(
                f"{SYMBOL[player_move][:3]} vs {SYMBOL[ai_move][:3]} → {outcome_sym[outcome]}"
            )
            state = "reveal"
            countdown_start = now
            print(f"  {player_move} vs {ai_move} → {outcome.upper()}")
        else:
            # Affichage chrono animé côté machine
            progress = elapsed / args.countdown
            cx = CARD_X + CARD_W // 2
            cy = CARD_Y + CARD_H // 2
            draw_card(canvas, CARD_X, CARD_Y, CARD_W, CARD_H,
                      None, "MACHINE", C_ACCENT, revealed=False)
            draw_progress_arc(canvas, cx, cy, 80, progress, C_ACCENT, thick=12)
            sec_num = str(int(remaining) + 1)
            txt(canvas, sec_num, (cx - 22, cy + 22), 2.5, C_WHITE, 5)

            # Message côté joueur
            txt(canvas, "Montrez votre geste !",
                (ROI_X + ROI_W//2 - 140, ROI_Y + ROI_H//2 - 10), 0.85, C_GOLD, 2)
            txt(canvas, f"{SYMBOL.get(live_label,'?')}  ({live_conf*100:.0f}%)",
                (ROI_X + ROI_W//2 - 100, ROI_Y + ROI_H//2 + 45), 0.8,
                C_GREEN if conf_ok else C_GOLD, 2)

    elif state == "reveal":
        oc_map = {"win": C_GREEN, "lose": C_RED, "draw": C_GOLD}
        ol_map = {"win": "VOUS GAGNEZ !", "lose": "PERDU !", "draw": "EGALITE !"}
        oc = oc_map.get(outcome, C_WHITE)

        # Carte machine révélée
        draw_card(canvas, CARD_X, CARD_Y, CARD_W, CARD_H,
                  ai_move, "MACHINE", oc, revealed=True)

        # Recap joueur (sur la webcam)
        txt(canvas, f"Votre geste : {SYMBOL.get(player_move,'?')}",
            (ROI_X + 15, ROI_Y + 45), 0.85, C_WHITE, 2)

        # Bandeau résultat central
        br_h = 65
        br_y = H // 2 - br_h // 2
        filled_rect(canvas, (W//2 - 145, br_y), (W//2 + 145, br_y + br_h), (10,10,15), alpha=0.92)
        cv2.rectangle(canvas, (W//2-145, br_y), (W//2+145, br_y+br_h), oc, 3)
        label = ol_map.get(outcome, "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
        txt(canvas, label, (W//2 - tw//2, br_y + br_h//2 + th//2 + 2), 0.9, oc, 2)

        # Retour auto à waiting
        if elapsed > REVEAL_DURATION:
            state = "waiting"

    # ── ROI rectangle côté joueur ─────────────────────────────────────────────
    roi_col = C_GREEN if conf_ok else (100, 100, 180)
    cv2.rectangle(canvas, (ROI_X, ROI_Y), (ROI_X+ROI_W, ROI_Y+ROI_H), roi_col, 2)
    txt(canvas, "VOUS", (ROI_X + ROI_W//2 - 30, ROI_Y - 12), 0.7, C_GREEN, 2)

    # ── Barres confiance (bas droite) ─────────────────────────────────────────
    bx = ROI_X + 10
    by = ROI_Y + ROI_H + 12
    bar_colors = [C_BLUE, C_GREEN, C_GOLD]
    for i, cls in enumerate(CLASSES):
        p  = float(live_preds[i])
        bw = int((ROI_W - 110) * p)
        c  = bar_colors[i % 3]
        cv2.rectangle(canvas, (bx+70, by+i*26), (bx+70+ROI_W-110, by+i*26+16), (45,45,55), -1)
        cv2.rectangle(canvas, (bx+70, by+i*26), (bx+70+bw,         by+i*26+16), c, -1)
        txt(canvas, f"{SYMBOL[cls][:3]} {p*100:4.0f}%",
            (bx, by+i*26+13), 0.45, (170,170,195), 1)

    # ── Prédiction live ───────────────────────────────────────────────────────
    txt(canvas,
        f"{'✓' if conf_ok else '?'}  {SYMBOL.get(live_label, live_label)}  ({live_conf*100:.0f}%)",
        (ROI_X + 10, ROI_Y - 12), 0.65,
        C_GREEN if conf_ok else (110, 110, 200))

    # ── Footer ────────────────────────────────────────────────────────────────
    filled_rect(canvas, (0, H-48), (W, H), C_MID, alpha=0.85)
    txt(canvas, "[ESPACE] Jouer", (15, H-18), 0.55, C_GOLD, 1)
    txt(canvas, "[R] Reset",      (185, H-18), 0.55, (150,150,170), 1)
    txt(canvas, "[Q] Quitter",    (305, H-18), 0.55, (150,150,170), 1)
    txt(canvas, f"Chrono : {args.countdown}s  |  Seuil conf : {args.conf*100:.0f}%",
        (W - 360, H-18), 0.5, (100,100,120), 1)

    cv2.imshow("Rock  Paper  Scissors", canvas)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):
        break
    elif key == ord('r'):
        SCORE = {"win": 0, "lose": 0, "draw": 0}
        history.clear(); state = "waiting"
        print("🔄 Score remis à zéro")
    elif key == ord(' ') and state == "waiting":
        if not conf_ok:
            print(f"⚠️  Confiance trop faible ({live_conf*100:.0f}%). Repositionnez votre main.")
        else:
            state = "countdown"
            countdown_start = time.time()
            print(f"⏱  Chrono lancé ({args.countdown}s)...")

cap.release()
cv2.destroyAllWindows()
print(f"\n🏁 Fin  |  Victoires: {SCORE['win']}  Défaites: {SCORE['lose']}  Égalités: {SCORE['draw']}")
