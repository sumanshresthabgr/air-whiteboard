import cv2
import numpy as np
import urllib.request
import os
import time
import math
import threading
import pymupdf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    import speech_recognition as sr
    VOICE_AVAILABLE = True
except ImportError:
    sr = None
    VOICE_AVAILABLE = False

# ==============================================================================
# PC / USB CAMERA CONFIG:
#   0 -> Default PC webcam or first USB camera
#   1, 2, ... -> Additional USB cameras (press [C] at runtime to cycle cameras)
# ==============================================================================
CAMERA_INDEX = 0
MAX_CAMERA_SCAN = 6

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# 21-point hand skeleton pairs (matches MediaPipe hand connections)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                # Palm base to pinky MCP
]


class handDetector:
    def __init__(self, mode=False, maxHands=1, detectionCon=0.45, trackCon=0.45, model_path=MODEL_PATH):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.tipIds = [4, 8, 12, 16, 20]

        self.lmList = []
        self.normLandmarks = None
        self._use_tasks = hasattr(mp, "tasks") and hasattr(vision, "HandLandmarker")

        if self._use_tasks:
            if not os.path.exists(model_path):
                print(f"Downloading {model_path} model...")
                urllib.request.urlretrieve(MODEL_URL, model_path)
            base_options = python.BaseOptions(model_asset_path=model_path)
            running_mode = (
                vision.RunningMode.IMAGE if self.mode else vision.RunningMode.VIDEO
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=running_mode,
                num_hands=self.maxHands,
                min_hand_detection_confidence=self.detectionCon,
                min_hand_presence_confidence=self.trackCon,
                min_tracking_confidence=self.trackCon,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            self._last_ts_ms = 0
        else:
            self.mpHands = mp.solutions.hands
            self.hands = self.mpHands.Hands(
                self.mode, self.maxHands, self.detectionCon, self.trackCon
            )
            self.mpDraw = mp.solutions.drawing_utils
            self.results = None

    def _next_timestamp_ms(self):
        now_ms = int(time.time() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms
        return now_ms

    def findHands(self, img, draw=False):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.normLandmarks = None

        if self._use_tasks:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
            if self.mode:
                res = self.detector.detect(mp_image)
            else:
                res = self.detector.detect_for_video(mp_image, self._next_timestamp_ms())
            if res.hand_landmarks:
                self.normLandmarks = res.hand_landmarks[0]
        else:
            self.results = self.hands.process(imgRGB)
            if self.results.multi_hand_landmarks:
                self.normLandmarks = self.results.multi_hand_landmarks[0].landmark

        if draw and self.normLandmarks is not None:
            self.drawLandmarks(img)

        return img

    def drawLandmarks(self, img, radius=4):
        """Draw full 21-point hand skeleton (green lines + red joint dots) as in the figure."""
        if self.normLandmarks is None:
            return img
        h_img, w_img, _ = img.shape
        pts = [(int(lm.x * w_img), int(lm.y * h_img)) for lm in self.normLandmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], (0, 220, 0), 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(img, (px, py), radius, (0, 0, 230), cv2.FILLED)
        return img

    def findPosition(self, img, handNo=0, draw=False):
        self.lmList = []
        if self.normLandmarks is not None:
            h_img, w_img, _ = img.shape
            for lm_id, lm in enumerate(self.normLandmarks):
                cx, cy = int(lm.x * w_img), int(lm.y * h_img)
                self.lmList.append([lm_id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), radius=4, color=(0, 0, 230), thickness=cv2.FILLED)
        return self.lmList

    def fingersUp(self):
        if not self.lmList or len(self.lmList) < 21:
            return []
        fingers = []
        # Thumb
        if self.lmList[self.tipIds[0]][1] < self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 4 Fingers
        for idx in range(1, 5):
            if self.lmList[self.tipIds[idx]][2] < self.lmList[self.tipIds[idx] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers

    def close(self):
        if self._use_tasks and hasattr(self, "detector"):
            self.detector.close()
        elif not self._use_tasks and hasattr(self, "hands"):
            self.hands.close()


detector = handDetector(mode=False, maxHands=1, detectionCon=0.45, trackCon=0.45)


def open_pc_camera(preferred_idx=0):
    candidates = [preferred_idx] + [i for i in range(MAX_CAMERA_SCAN) if i != preferred_idx]
    for idx in candidates:
        cap_obj = cv2.VideoCapture(idx)
        if not cap_obj.isOpened():
            cap_obj.release()
            continue
        cap_obj.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap_obj.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, test_frame = cap_obj.read()
        if ok and test_frame is not None and test_frame.size > 0:
            return cap_obj, idx, test_frame
        cap_obj.release()
    return None, None, None


cap, active_cam_idx, frame = open_pc_camera(CAMERA_INDEX)
if cap is None or frame is None:
    raise RuntimeError("Could not open any PC webcam or USB camera.")

h, w, _ = frame.shape

# PDF & File Browser State
pdf_doc = None
total_pages = 0
current_page = 0
page_canvases = {0: np.zeros((h, w, 3), dtype=np.uint8)}
undo_stacks = {0: []}
redo_stacks = {0: []}
MAX_HISTORY = 30
pdf_full_img = None
pdf_page_cache = {}
pdf_scroll_y = 0.0
SCROLL_STEP_PX = 180
show_camera_pip = True
show_hand_skeleton = True
status_notice = ""
status_notice_until = 0.0

# DIP processing preview
show_dip_preview = False

# App Interaction Mode: 'WRITE' or 'READ'
app_mode = "WRITE"

browser_open = False
current_dir = os.path.expanduser("~")
dir_items = []
browser_scroll_idx = 0
browser_scroll_accum = 0.0
BROWSER_TOGGLE_COOLDOWN = 0.65
last_browser_toggle_time = 0.0

# Dwell Selection State for File Browser
dwell_target = None
dwell_start_time = 0.0
DWELL_CLICK_SECONDS = 0.65

# Immediate Gesture Selection State (two fingers on toolbar/PDF)
last_triggered_target = None
last_triggered_time = 0.0
TARGET_RETRIGGER_COOLDOWN = 0.35
armed_target = None

# Velocity-Adaptive Drawing & Cursor States
prev_x, prev_y = None, None
mid_x, mid_y = None, None
smooth_x, smooth_y = None, None
cursor_x, cursor_y = None, None
MIN_SMOOTHING = 0.25
MAX_SMOOTHING = 0.94
SPEED_LOW_PX = 5.0
SPEED_HIGH_PX = 38.0

# Palm Erasing State
palm_erasing_active = False
palm_erase_x, palm_erase_y = None, None
PALM_ERASE_RADIUS = 52
voice_erase_armed = False

shape_start = None
tools = ["UNDO", "REDO", "FREE", "LINE", "RECT", "CIRCLE", "CLEAR", "OPEN PDF"]
current_tool = "FREE"

colors = {
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "BLUE": (255, 100, 0),
    "GREEN": (0, 220, 0),
}
color_names = list(colors.keys())
current_color = colors["RED"]

# Mouse Cursor State
mouse_x, mouse_y = None, None
mouse_down = False
mouse_panning = False
mouse_prev_x, mouse_prev_y = None, None
mouse_shape_start = None

# Touchpad Scroll State
prev_touch_y = None
SCROLL_GAIN = 2.2
SCROLL_DEADZONE_PX = 3.0

# Voice Command Queue
voice_queue = []
voice_lock = threading.Lock()
voice_stop_event = threading.Event()


def set_notice(msg, duration=2.5):
    global status_notice, status_notice_until
    status_notice = msg
    status_notice_until = time.time() + duration
    print(msg)


def enqueue_voice_text(text):
    if not text:
        return
    with voice_lock:
        voice_queue.append(text.strip().lower())


def switch_camera(next_idx=None):
    global cap, active_cam_idx, frame
    start_from = ((active_cam_idx + 1) % MAX_CAMERA_SCAN) if next_idx is None else next_idx
    order = [(start_from + offset) % MAX_CAMERA_SCAN for offset in range(MAX_CAMERA_SCAN)]
    for idx in order:
        if idx == active_cam_idx and next_idx is None:
            continue
        candidate_cap = cv2.VideoCapture(idx)
        if not candidate_cap.isOpened():
            candidate_cap.release()
            continue
        candidate_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        candidate_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, test_frame = candidate_cap.read()
        if ok and test_frame is not None and test_frame.size > 0:
            cap.release()
            cap = candidate_cap
            active_cam_idx = idx
            frame = test_frame
            return True
        candidate_cap.release()
    return False


def adaptive_smooth_point(raw_x, raw_y, cur_smooth_x, cur_smooth_y):
    if cur_smooth_x is None or cur_smooth_y is None:
        return float(raw_x), float(raw_y), 0.0

    dist = math.hypot(raw_x - cur_smooth_x, raw_y - cur_smooth_y)
    t = max(0.0, min(1.0, (dist - SPEED_LOW_PX) / (SPEED_HIGH_PX - SPEED_LOW_PX)))
    alpha = MIN_SMOOTHING + t * (MAX_SMOOTHING - MIN_SMOOTHING)

    nx = alpha * raw_x + (1.0 - alpha) * cur_smooth_x
    ny = alpha * raw_y + (1.0 - alpha) * cur_smooth_y
    return nx, ny, dist


def smooth_selection_cursor(raw_x, raw_y, alpha=0.65):
    global cursor_x, cursor_y
    if cursor_x is None or cursor_y is None:
        cursor_x, cursor_y = float(raw_x), float(raw_y)
    else:
        cursor_x = alpha * raw_x + (1.0 - alpha) * cursor_x
        cursor_y = alpha * raw_y + (1.0 - alpha) * cursor_y
    return cursor_x, cursor_y


def reset_dwell_state():
    global dwell_target, dwell_start_time
    dwell_target = None
    dwell_start_time = 0.0


def draw_smooth_stroke(canvas, p0, p1, p2, color, thickness=5):
    if p0 is None or p1 is None:
        return
    if p2 is None:
        cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), color, thickness, cv2.LINE_AA)
        return

    m1 = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
    m2 = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)

    seg_len = math.hypot(m2[0] - m1[0], m2[1] - m1[1])
    steps = max(2, int(seg_len / 3.0))

    prev_pt = (int(round(m1[0])), int(round(m1[1])))
    for i in range(1, steps + 1):
        t = i / steps
        inv_t = 1.0 - t
        bx = inv_t * inv_t * m1[0] + 2.0 * inv_t * t * p1[0] + t * t * m2[0]
        by = inv_t * inv_t * m1[1] + 2.0 * inv_t * t * p1[1] + t * t * m2[1]
        cur_pt = (int(round(bx)), int(round(by)))
        cv2.line(canvas, prev_pt, cur_pt, color, thickness, cv2.LINE_AA)
        prev_pt = cur_pt


def get_palm_center(lmList):
    palm_ids = [0, 5, 9, 13, 17]
    px = sum(lmList[i][1] for i in palm_ids) / len(palm_ids)
    py = sum(lmList[i][2] for i in palm_ids) / len(palm_ids)
    return px, py


def erase_with_palm(canvas, prev_pt, cur_pt, radius=PALM_ERASE_RADIUS):
    if canvas is None or cur_pt is None:
        return
    cx, cy = int(round(cur_pt[0])), int(round(cur_pt[1]))
    if prev_pt is not None:
        px, py = int(round(prev_pt[0])), int(round(prev_pt[1]))
        cv2.line(canvas, (px, py), (cx, cy), (0, 0, 0), radius * 2)
    cv2.circle(canvas, (cx, cy), radius, (0, 0, 0), -1)


def reset_palm_erase():
    global palm_erasing_active, palm_erase_x, palm_erase_y
    palm_erasing_active = False
    palm_erase_x, palm_erase_y = None, None


def save_undo_state(page_idx):
    undo_stacks.setdefault(page_idx, [])
    redo_stacks.setdefault(page_idx, [])
    undo_stacks[page_idx].append(page_canvases[page_idx].copy())
    if len(undo_stacks[page_idx]) > MAX_HISTORY:
        undo_stacks[page_idx].pop(0)
    redo_stacks[page_idx].clear()


def undo_action(page_idx):
    if undo_stacks.get(page_idx):
        redo_stacks.setdefault(page_idx, []).append(page_canvases[page_idx].copy())
        page_canvases[page_idx] = undo_stacks[page_idx].pop()


def redo_action(page_idx):
    if redo_stacks.get(page_idx):
        undo_stacks.setdefault(page_idx, []).append(page_canvases[page_idx].copy())
        page_canvases[page_idx] = redo_stacks[page_idx].pop()


def clear_page_canvas(page_idx):
    canvas = page_canvases.get(page_idx)
    if canvas is not None and np.any(canvas):
        save_undo_state(page_idx)
        page_canvases[page_idx] = np.zeros((h, w, 3), dtype=np.uint8)
    reset_stroke_history()
    reset_palm_erase()


def refresh_directory(path):
    """Lists parent folder, subdirectories, and PDF files in the given directory."""
    parent = os.path.dirname(path)
    items = [(".. (Parent Folder)", parent if parent else path, "DIR")]
    try:
        entries = sorted(os.listdir(path), key=lambda s: s.lower())
        for name in entries:
            if name.startswith("."):
                continue
            full = os.path.join(path, name)
            try:
                if os.path.isdir(full):
                    items.append((f"[DIR] {name}", full, "DIR"))
            except OSError:
                continue
        for name in entries:
            if name.startswith("."):
                continue
            full = os.path.join(path, name)
            try:
                if os.path.isfile(full) and name.lower().endswith(".pdf"):
                    items.append((f"[PDF] {name}", full, "PDF"))
            except OSError:
                continue
    except PermissionError:
        set_notice(f"Permission denied: {path}")
    except OSError as e:
        set_notice(f"Folder error: {e}")
    return items


dir_items = refresh_directory(current_dir)


def reset_selection_state():
    global armed_target, last_triggered_target, last_triggered_time, browser_scroll_accum
    armed_target = None
    last_triggered_target = None
    last_triggered_time = 0.0
    browser_scroll_accum = 0.0
    reset_dwell_state()


def open_directory_in_browser(new_path):
    global current_dir, dir_items, browser_scroll_idx
    if new_path and os.path.isdir(new_path):
        current_dir = os.path.abspath(new_path)
    dir_items = refresh_directory(current_dir)
    browser_scroll_idx = 0
    reset_selection_state()


def get_downloads_dir():
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, "Downloads"),
        os.path.join(home, "downloads"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return home


def _normalize_search_text(text):
    cleaned = text.lower().replace(".pdf", " ")
    for ch in ("-", "_", ".", "(", ")", "[", "]", ","):
        cleaned = cleaned.replace(ch, " ")
    return " ".join(cleaned.split())


def _score_candidate(norm_target, tokens, candidate_name, is_dir):
    norm_cand = _normalize_search_text(candidate_name)
    if not norm_cand:
        return 0
    score = 0
    if norm_target and norm_target == norm_cand:
        score += 100
    elif norm_target and norm_target in norm_cand:
        score += 40
    elif norm_target and norm_cand in norm_target:
        score += 25

    for tok in tokens:
        if tok in ("folder", "directory", "dir", "pdf", "file"):
            score += 1
            continue
        if tok in norm_cand.split():
            score += 15
        elif tok in norm_cand:
            score += 8

    if score > 0 and is_dir and any(t in ("folder", "directory", "dir") for t in tokens):
        score += 10
    return score


def open_matching_entry_by_voice(raw_phrase):
    """Dynamically opens any folder or PDF in the current directory (or Downloads) matching the spoken target."""
    global browser_open
    phrase = raw_phrase.strip().lower()
    for prefix in ("open folder", "open file", "open pdf", "choose folder", "choose file", "choose", "select", "open"):
        if phrase.startswith(prefix + " "):
            phrase = phrase[len(prefix):].strip()
            break
        if phrase == prefix:
            phrase = ""
            break

    norm_target = _normalize_search_text(phrase)
    tokens = [t for t in norm_target.split() if t]
    if not tokens:
        toggle_pdf_browser(force_open=True)
        set_notice("Voice: Opened file browser")
        return True

    # 1. Search current directory first, then Downloads as fallback
    search_roots = [current_dir]
    dl_dir = get_downloads_dir()
    if os.path.abspath(dl_dir) != os.path.abspath(current_dir):
        search_roots.append(dl_dir)

    best_match = None
    best_score = 0

    for root_idx, root_dir in enumerate(search_roots):
        if not root_dir or not os.path.isdir(root_dir):
            continue
        # Check immediate entries in root_dir first, then subdirectories up to depth 2
        for current_root, subdirs, files in os.walk(root_dir):
            rel_depth = os.path.relpath(current_root, root_dir)
            depth = 0 if rel_depth == "." else len(rel_depth.split(os.sep))
            if depth > 2:
                subdirs[:] = []
                continue

            for dname in subdirs:
                if dname.startswith("."):
                    continue
                full_d = os.path.join(current_root, dname)
                sc = _score_candidate(norm_target, tokens, dname, is_dir=True)
                if sc > 0:
                    sc -= root_idx * 3 + depth * 2
                    if sc > best_score:
                        best_score = sc
                        best_match = ("DIR", full_d, dname)

            for fname in files:
                if fname.startswith(".") or not fname.lower().endswith(".pdf"):
                    continue
                full_f = os.path.join(current_root, fname)
                sc = _score_candidate(norm_target, tokens, fname, is_dir=False)
                if sc > 0:
                    sc -= root_idx * 3 + depth * 2
                    if sc > best_score:
                        best_score = sc
                        best_match = ("PDF", full_f, fname)

    if best_match is not None and best_score > 0:
        kind, full_path, display_name = best_match
        if kind == "DIR":
            browser_open = True
            open_directory_in_browser(full_path)
            set_notice(f"Voice: Opened folder '{display_name}'")
            return True
        elif kind == "PDF":
            return load_pdf_file(full_path)

    set_notice(f"Voice: No matching folder or PDF for '{phrase}'")
    return False


def render_pdf_page_highres(page_idx, doc=None):
    """Renders the full PDF page scaled cleanly to the viewport width."""
    target_doc = doc if doc is not None else pdf_doc
    if target_doc is None:
        return None
    if doc is None and page_idx in pdf_page_cache:
        return pdf_page_cache[page_idx]

    page = target_doc[page_idx]
    target_w = max(1, w - 80)
    page_w = max(1.0, float(page.rect.width))
    zoom = max(0.5, target_w / page_w)
    mat = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if img.shape[1] != target_w:
        scale = target_w / max(1, img.shape[1])
        new_h = max(1, int(img.shape[0] * scale))
        img = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)

    if doc is None:
        pdf_page_cache[page_idx] = img
    return img


def load_pdf_file(path):
    global pdf_doc, total_pages, current_page, page_canvases, pdf_full_img, pdf_page_cache, pdf_scroll_y, app_mode, undo_stacks, redo_stacks, browser_open
    try:
        doc = pymupdf.open(path)
        if doc.is_encrypted and not doc.authenticate(""):
            doc.close()
            set_notice("PDF is password-protected and cannot be opened.")
            return False
        if len(doc) == 0:
            doc.close()
            set_notice("PDF has 0 pages.")
            return False
        first_page_img = render_pdf_page_highres(0, doc=doc)
    except Exception as e:
        set_notice(f"Failed to open PDF: {e}")
        return False

    if pdf_doc is not None:
        try:
            pdf_doc.close()
        except Exception:
            pass

    pdf_doc = doc
    total_pages = len(pdf_doc)
    current_page = 0
    page_canvases = {0: np.zeros((h, w, 3), dtype=np.uint8)}
    undo_stacks = {0: []}
    redo_stacks = {0: []}
    pdf_page_cache = {0: first_page_img}
    pdf_scroll_y = 0.0
    app_mode = "READ"
    browser_open = False
    pdf_full_img = first_page_img
    reset_selection_state()
    set_notice(f"Opened full PDF: {os.path.basename(path)} ({total_pages} pages)")
    return True


def close_pdf_file():
    global pdf_doc, total_pages, current_page, page_canvases, pdf_full_img, pdf_page_cache, pdf_scroll_y, undo_stacks, redo_stacks
    if pdf_doc is not None:
        try:
            pdf_doc.close()
        except Exception:
            pass
    pdf_doc = None
    total_pages = 0
    current_page = 0
    page_canvases = {0: np.zeros((h, w, 3), dtype=np.uint8)}
    undo_stacks = {0: []}
    redo_stacks = {0: []}
    pdf_page_cache = {}
    pdf_full_img = None
    pdf_scroll_y = 0.0


def scroll_pdf_by(delta_px):
    global pdf_scroll_y
    if pdf_doc is None or pdf_full_img is None:
        return
    view_h = max(1, h - 115)
    max_scroll = max(0.0, float(pdf_full_img.shape[0] - view_h))
    pdf_scroll_y = max(0.0, min(max_scroll, pdf_scroll_y + float(delta_px)))


def change_pdf_page(delta):
    global current_page, pdf_full_img, pdf_scroll_y
    if pdf_doc is None:
        return
    new_page = current_page + delta
    if 0 <= new_page < total_pages:
        try:
            rendered = render_pdf_page_highres(new_page)
        except Exception as e:
            set_notice(f"Page render error: {e}")
            return
        current_page = new_page
        page_canvases.setdefault(current_page, np.zeros((h, w, 3), dtype=np.uint8))
        undo_stacks.setdefault(current_page, [])
        redo_stacks.setdefault(current_page, [])
        pdf_full_img = rendered
        pdf_scroll_y = 0.0


def compose_pdf_viewport():
    bg = np.full((h, w, 3), 28, dtype=np.uint8)
    if pdf_full_img is None:
        return bg
    view_top = 80
    view_h = max(1, h - 115)
    img_h, img_w, _ = pdf_full_img.shape
    max_scroll = max(0, img_h - view_h)
    clamped_scroll = int(max(0, min(round(pdf_scroll_y), max_scroll)))

    slice_h = min(view_h, img_h - clamped_scroll)
    y_dest = view_top + (view_h - slice_h) // 2
    x_dest = max(0, (w - img_w) // 2)
    bg[y_dest:y_dest + slice_h, x_dest:x_dest + img_w] = pdf_full_img[clamped_scroll:clamped_scroll + slice_h, :]
    return bg


def get_index_joint_angle(lmList):
    a = np.array([lmList[5][1], lmList[5][2]], dtype=float)
    b = np.array([lmList[6][1], lmList[6][2]], dtype=float)
    c = np.array([lmList[8][1], lmList[8][2]], dtype=float)
    ba = a - b
    bc = c - b
    norm_prod = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm_prod < 1e-6:
        return 170.0
    cos_angle = np.clip(np.dot(ba, bc) / norm_prod, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def get_index_vertical_reach(lmList):
    palm_len = math.hypot(lmList[0][1] - lmList[9][1], lmList[0][2] - lmList[9][2])
    if palm_len < 1e-5:
        return 0.75
    return (lmList[5][2] - lmList[8][2]) / palm_len


def commit_shape(canvas, tool, start_pt, end_pt, color, thickness=4):
    if start_pt is None or end_pt is None:
        return
    sp = (int(start_pt[0]), int(start_pt[1]))
    ep = (int(end_pt[0]), int(end_pt[1]))
    if tool == "LINE":
        cv2.line(canvas, sp, ep, color, thickness, cv2.LINE_AA)
    elif tool == "RECT":
        cv2.rectangle(canvas, sp, ep, color, thickness, cv2.LINE_AA)
    elif tool == "CIRCLE":
        radius = int(math.dist(sp, ep))
        cv2.circle(canvas, sp, radius, color, thickness, cv2.LINE_AA)


def reset_stroke_history():
    global prev_x, prev_y, mid_x, mid_y
    prev_x, prev_y = None, None
    mid_x, mid_y = None, None


def reset_touchpad_tracking():
    global prev_touch_y, browser_scroll_accum
    prev_touch_y = None
    browser_scroll_accum = 0.0


def reset_air_selection():
    global armed_target, cursor_x, cursor_y
    armed_target = None
    cursor_x, cursor_y = None, None
    reset_dwell_state()

//
def get_active_tools():
    active = list(tools)
    if pdf_doc is not None:
        active.append("CLOSE PDF")
    return active


def get_toolbar_layout():
    box_w, box_h, gap = 64, 48, 6
    color_boxes = []
    for i, name in enumerate(color_names):
        x1 = 12 + i * (box_w + gap)
        color_boxes.append((name, x1, 12, x1 + box_w, 12 + box_h))

    mode_x1 = 12 + len(color_names) * (box_w + gap) + 10
    mode_x2 = mode_x1 + 128
    mode_box = (mode_x1, 12, mode_x2, 60)

    active_tools = get_active_tools()
    tool_w = 82
    start_x = w - (len(active_tools) * (tool_w + gap)) - 12
    tool_boxes = []
    for i, tool in enumerate(active_tools):
        x1 = start_x + i * (tool_w + gap)
        tool_boxes.append((tool, x1, 12, x1 + tool_w, 12 + box_h))

    return color_boxes, mode_box, tool_boxes


def toggle_pdf_browser(force_open=None):
    global browser_open, last_browser_toggle_time
    now = time.time()
    if force_open is True:
        browser_open = True
        open_directory_in_browser(current_dir)
        last_browser_toggle_time = now
        return
    if force_open is False:
        browser_open = False
        reset_selection_state()
        last_browser_toggle_time = now
        return

    if (now - last_browser_toggle_time) > BROWSER_TOGGLE_COOLDOWN:
        browser_open = not browser_open
        if browser_open:
            open_directory_in_browser(current_dir)
        else:
            reset_selection_state()
        last_browser_toggle_time = now


def activate_toolbar_item(kind, value):
    global current_color, app_mode, current_tool, voice_erase_armed
    if kind == "COLOR":
        current_color = colors[value]
        current_tool = "FREE"
        app_mode = "WRITE"
        voice_erase_armed = False
    elif kind == "MODE":
        app_mode = "READ" if app_mode == "WRITE" else "WRITE"
    elif kind == "TOOL":
        if value == "UNDO":
            undo_action(current_page)
        elif value == "REDO":
            redo_action(current_page)
        elif value == "CLEAR":
            clear_page_canvas(current_page)
        elif value == "OPEN PDF":
            toggle_pdf_browser()
        elif value == "CLOSE PDF":
            close_pdf_file()
        else:
            current_tool = value
            app_mode = "WRITE"
            voice_erase_armed = False


def process_voice_commands():
    global app_mode, current_color, current_tool, browser_scroll_idx, voice_erase_armed, browser_open

    commands = []
    with voice_lock:
        if voice_queue:
            commands = list(voice_queue)
            voice_queue.clear()

    for cmd in commands:
        if "close pdf" in cmd or "close browser" in cmd:
            if browser_open:
                toggle_pdf_browser(force_open=False)
                set_notice("Voice: Closed browser")
            elif pdf_doc is not None:
                close_pdf_file()
                set_notice("Voice: Closed PDF")
        elif cmd in ("downloads", "download", "open downloads", "choose downloads"):
            dl_dir = get_downloads_dir()
            browser_open = True
            open_directory_in_browser(dl_dir)
            set_notice(f"Voice: Opened Downloads ({dl_dir})")
        elif cmd in ("open pdf", "open folder", "open file", "file browser"):
            toggle_pdf_browser(force_open=True)
            set_notice("Voice: Opened PDF / Folder browser")
        elif cmd.startswith(("open ", "choose ", "select ")):
            open_matching_entry_by_voice(cmd)
        elif "scroll up" in cmd or cmd == "up" or "move up" in cmd:
            if browser_open:
                browser_scroll_idx = max(0, browser_scroll_idx - 3)
            else:
                scroll_pdf_by(-SCROLL_STEP_PX * 1.5)
            set_notice("Voice: Scroll Up")
        elif "scroll down" in cmd or cmd == "down" or "move down" in cmd:
            if browser_open:
                browser_scroll_idx += 3
            else:
                scroll_pdf_by(SCROLL_STEP_PX * 1.5)
            set_notice("Voice: Scroll Down")
        elif "erase" in cmd or "eraser" in cmd:
            app_mode = "WRITE"
            voice_erase_armed = True
            set_notice("Voice: Erase mode ready (open palm to erase or use Clear)")
        elif "color" in cmd or any(c.lower() in cmd.split() for c in color_names):
            matched_color = None
            for cname in color_names:
                if cname.lower() in cmd.split() or cname.lower() in cmd:
                    matched_color = cname
                    break
            if matched_color:
                current_color = colors[matched_color]
                current_tool = "FREE"
                app_mode = "WRITE"
                voice_erase_armed = False
                set_notice(f"Voice: Color -> {matched_color}")
        elif "undo" in cmd:
            undo_action(current_page)
            set_notice("Voice: Undo")
        elif "redo" in cmd:
            redo_action(current_page)
            set_notice("Voice: Redo")
        elif "clear" in cmd:
            clear_page_canvas(current_page)
            set_notice("Voice: Cleared canvas")
        elif "read mode" in cmd:
            app_mode = "READ"
            set_notice("Voice: Mode -> READ")
        elif "write mode" in cmd or "draw mode" in cmd:
            app_mode = "WRITE"
            voice_erase_armed = False
            set_notice("Voice: Mode -> WRITE")


def voice_listener_loop():
    if not VOICE_AVAILABLE:
        return
    try:
        recognizer = sr.Recognizer()
        recognizer.pause_threshold = 0.5
        mic = sr.Microphone()
    except Exception as e:
        print(f"Voice mic unavailable: {e}")
        return

    with mic as source:
        try:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
        except Exception:
            pass

    while not voice_stop_event.is_set():
        try:
            with mic as source:
                audio = recognizer.listen(source, timeout=1.5, phrase_time_limit=4.0)
            phrase = recognizer.recognize_google(audio)
            if phrase:
                enqueue_voice_text(phrase)
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            continue
        except Exception:
            time.sleep(0.5)


if VOICE_AVAILABLE:
    voice_thread = threading.Thread(target=voice_listener_loop, daemon=True)
    voice_thread.start()


def activate_side_control(action_name):
    if action_name == "UP":
        scroll_pdf_by(-SCROLL_STEP_PX)
    elif action_name == "DOWN":
        scroll_pdf_by(SCROLL_STEP_PX)
    elif action_name == "PREV":
        change_pdf_page(-1)
    elif action_name == "NEXT":
        change_pdf_page(1)


def try_immediate_trigger(target_id, action, now):
    global armed_target, last_triggered_target, last_triggered_time
    if armed_target == target_id:
        return False
    if target_id == last_triggered_target and (now - last_triggered_time) < TARGET_RETRIGGER_COOLDOWN:
        armed_target = target_id
        return False

    armed_target = target_id
    last_triggered_target = target_id
    last_triggered_time = now
    action()
    return True


def handle_toolbar_click(x, y):
    if not (12 <= y <= 60):
        return False

    color_boxes, mode_box, tool_boxes = get_toolbar_layout()

    for name, x1, y1, x2, y2 in color_boxes:
        if x1 <= x <= x2 and y1 <= y <= y2:
            activate_toolbar_item("COLOR", name)
            return True

    mx1, my1, mx2, my2 = mode_box
    if mx1 <= x <= mx2 and my1 <= y <= my2:
        activate_toolbar_item("MODE", None)
        return True

    for tool, x1, y1, x2, y2 in tool_boxes:
        if x1 <= x <= x2 and y1 <= y <= y2:
            activate_toolbar_item("TOOL", tool)
            return True

    return True


def handle_pdf_side_controls(x, y):
    if pdf_doc is None or browser_open:
        return False
    bx1, bx2 = w - 75, w - 12
    if not (bx1 <= x <= bx2):
        return False
    for by1, by2, lbl in [(90, 140, "UP"), (150, 200, "DOWN"), (215, 265, "PREV"), (275, 325, "NEXT")]:
        if by1 <= y <= by2:
            activate_side_control(lbl)
            return True
    return False


def handle_browser_mouse_click(x, y):
    global browser_open
    panel_x1, panel_y1 = 140, 95
    panel_x2, panel_y2 = w - 140, h - 55

    close_rect = (panel_x2 - 120, panel_y1 + 10, panel_x2 - 20, panel_y1 + 45)
    if close_rect[0] <= x <= close_rect[2] and close_rect[1] <= y <= close_rect[3]:
        browser_open = False
        reset_selection_state()
        return True

    row_h = 46
    list_top = panel_y1 + 60
    max_rows = (panel_y2 - list_top - 20) // row_h
    rx1, rx2 = panel_x1 + 20, panel_x2 - 20

    for idx in range(max_rows):
        item_idx = browser_scroll_idx + idx
        if item_idx >= len(dir_items):
            break
        ry1 = list_top + idx * row_h
        ry2 = ry1 + row_h - 6
        if rx1 <= x <= rx2 and ry1 <= y <= ry2:
            _, full_path, kind = dir_items[item_idx]
            if kind == "DIR":
                open_directory_in_browser(full_path)
            elif kind == "PDF":
                load_pdf_file(full_path)
            return True
    return False


def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y, mouse_down, mouse_panning, mouse_prev_x, mouse_prev_y, mouse_shape_start
    global browser_scroll_idx

    mouse_x, mouse_y = x, y

    if event == cv2.EVENT_LBUTTONDOWN:
        if y <= 72:
            handle_toolbar_click(x, y)
            return
        if browser_open:
            handle_browser_mouse_click(x, y)
            return
        if handle_pdf_side_controls(x, y):
            return

        if app_mode == "READ" and pdf_doc is not None:
            mouse_panning = True
            mouse_prev_x, mouse_prev_y = x, y
            return

        if app_mode == "WRITE":
            save_undo_state(current_page)
            mouse_down = True
            mouse_prev_x, mouse_prev_y = x, y
            if current_tool in ("LINE", "RECT", "CIRCLE"):
                mouse_shape_start = (x, y)

    elif event == cv2.EVENT_MBUTTONDOWN:
        if pdf_doc is not None and not browser_open:
            mouse_panning = True
            mouse_prev_x, mouse_prev_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if mouse_panning and mouse_prev_y is not None:
            dy = y - mouse_prev_y
            scroll_pdf_by(-dy * 1.4)
            mouse_prev_x, mouse_prev_y = x, y
        elif mouse_down and app_mode == "WRITE" and not browser_open and y > 72:
            if current_tool == "FREE":
                if mouse_prev_x is not None and mouse_prev_y is not None:
                    cv2.line(
                        page_canvases[current_page],
                        (mouse_prev_x, mouse_prev_y),
                        (x, y),
                        current_color,
                        5,
                        cv2.LINE_AA,
                    )
                mouse_prev_x, mouse_prev_y = x, y

    elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MBUTTONUP):
        if mouse_down and app_mode == "WRITE":
            if current_tool in ("LINE", "RECT", "CIRCLE") and mouse_shape_start is not None:
                commit_shape(page_canvases[current_page], current_tool, mouse_shape_start, (x, y), current_color)
        mouse_down = False
        mouse_panning = False
        mouse_prev_x, mouse_prev_y = None, None
        mouse_shape_start = None

    elif event == cv2.EVENT_RBUTTONDOWN:
        if pdf_doc is not None and not browser_open:
            if x >= w // 2:
                change_pdf_page(1)
            else:
                change_pdf_page(-1)

    elif event == cv2.EVENT_MOUSEWHEEL:
        step = -1 if flags > 0 else 1
        if browser_open:
            browser_scroll_idx = max(0, browser_scroll_idx + step)
        elif pdf_doc is not None:
            scroll_pdf_by(step * 110)


WINDOW_NAME = "Air Whiteboard & PDF Touchpad"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, mouse_callback)


def get_active_selection_pt():
    if cursor_x is not None and cursor_y is not None:
        return cursor_x, cursor_y
    if mouse_x is not None and mouse_y is not None:
        return float(mouse_x), float(mouse_y)
    return None, None


def is_hovered(x1, y1, x2, y2):
    sx, sy = get_active_selection_pt()
    return sx is not None and x1 <= sx <= x2 and y1 <= sy <= y2


def process_air_selection(img, sel_x, sel_y, now, is_two_finger_choosing):
    global armed_target

    if not is_two_finger_choosing or sel_x is None or sel_y is None:
        armed_target = None
        return False

    hit_id = None
    hit_rect = None
    hit_action = None

    color_boxes, mode_box, tool_boxes = get_toolbar_layout()
    for name, x1, y1, x2, y2 in color_boxes:
        if x1 <= sel_x <= x2 and y1 <= sel_y <= y2:
            hit_id = f"COLOR_{name}"
            hit_rect = (x1, y1, x2, y2)
            hit_action = lambda n=name: activate_toolbar_item("COLOR", n)
            break

    if hit_id is None:
        mx1, my1, mx2, my2 = mode_box
        if mx1 <= sel_x <= mx2 and my1 <= sel_y <= my2:
            hit_id = "MODE_TOGGLE"
            hit_rect = (mx1, my1, mx2, my2)
            hit_action = lambda: activate_toolbar_item("MODE", None)

    if hit_id is None:
        for tool, x1, y1, x2, y2 in tool_boxes:
            if x1 <= sel_x <= x2 and y1 <= sel_y <= y2:
                hit_id = f"TOOL_{tool}"
                hit_rect = (x1, y1, x2, y2)
                hit_action = lambda t=tool: activate_toolbar_item("TOOL", t)
                break

    if hit_id is None and pdf_doc is not None and not browser_open:
        bx1, bx2 = w - 75, w - 12
        if bx1 <= sel_x <= bx2:
            for by1, by2, lbl in [(90, 140, "UP"), (150, 200, "DOWN"), (215, 265, "PREV"), (275, 325, "NEXT")]:
                if by1 <= sel_y <= by2:
                    hit_id = f"SIDE_{lbl}"
                    hit_rect = (bx1, by1, bx2, by2)
                    hit_action = lambda l=lbl: activate_side_control(l)
                    break

    if hit_id is None:
        armed_target = None
        return False

    x1, y1, x2, y2 = hit_rect
    triggered = try_immediate_trigger(hit_id, hit_action, now)
    flash_col = (0, 255, 160) if triggered else (0, 255, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), flash_col, 3)
    return True


def draw_toolbar(img):
    cv2.rectangle(img, (0, 0), (w, 72), (22, 22, 22), -1)
    color_boxes, mode_box, tool_boxes = get_toolbar_layout()

    for name, x1, y1, x2, y2 in color_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), colors[name], -1)
        is_sel = (colors[name] == current_color) and (app_mode == "WRITE")
        hov = is_hovered(x1, y1, x2, y2)
        border_col = (0, 255, 255) if hov else (255, 255, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 3 if (is_sel or hov) else 1)
        txt_col = (0, 0, 0) if name == "YELLOW" else (255, 255, 255)
        cv2.putText(img, name, (x1 + 6, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt_col, 2)

    mx1, my1, mx2, my2 = mode_box
    mode_col = (0, 150, 255) if app_mode == "READ" else (200, 90, 0)
    cv2.rectangle(img, (mx1, my1), (mx2, my2), mode_col, -1)
    hov_m = is_hovered(mx1, my1, mx2, my2)
    cv2.rectangle(img, (mx1, my1), (mx2, my2), (0, 255, 255) if hov_m else (255, 255, 255), 2)
    cv2.putText(img, f"MODE: {app_mode}", (mx1 + 10, my1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2)

    can_undo = bool(undo_stacks.get(current_page))
    can_redo = bool(redo_stacks.get(current_page))
    has_ink = bool(np.any(page_canvases.get(current_page)))

    for tool, x1, y1, x2, y2 in tool_boxes:
        hov = is_hovered(x1, y1, x2, y2)
        if tool == "OPEN PDF":
            bg_col = (0, 165, 110) if not browser_open else (0, 100, 220)
        elif tool == "CLOSE PDF":
            bg_col = (40, 40, 190)
        elif tool == "UNDO":
            bg_col = (85, 70, 35) if can_undo else (38, 38, 42)
        elif tool == "REDO":
            bg_col = (85, 70, 35) if can_redo else (38, 38, 42)
        elif tool == "CLEAR":
            bg_col = (55, 55, 130) if has_ink else (38, 38, 42)
        else:
            is_active = (tool == current_tool) and (app_mode == "WRITE")
            bg_col = (0, 140, 255) if is_active else (58, 58, 58)

        cv2.rectangle(img, (x1, y1), (x2, y2), bg_col, -1)
        border_col = (0, 255, 255) if hov else (220, 220, 220)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 2 if hov else 1)

        if tool == "UNDO":
            txt_col = (255, 255, 255) if can_undo else (120, 120, 120)
        elif tool == "REDO":
            txt_col = (255, 255, 255) if can_redo else (120, 120, 120)
        elif tool == "CLEAR":
            txt_col = (255, 255, 255) if has_ink else (130, 130, 130)
        else:
            txt_col = (255, 255, 255)

        cv2.putText(img, tool, (x1 + 8, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt_col, 2)

    if pdf_doc is not None:
        page_txt = f"Page {current_page + 1}/{total_pages}"
        cv2.putText(img, page_txt, (mx2 + 14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 200), 2)

        if not browser_open:
            bx1, bx2 = w - 75, w - 12
            side_btns = [
                (90, 140, "UP"),
                (150, 200, "DOWN"),
                (215, 265, "PREV"),
                (275, 325, "NEXT"),
            ]
            for by1, by2, lbl in side_btns:
                s_hov = is_hovered(bx1, by1, bx2, by2)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (80, 95, 120) if s_hov else (45, 48, 55), -1)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 255, 255) if s_hov else (180, 180, 180), 1)
                cv2.putText(img, lbl, (bx1 + 10, by1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_file_browser(img, cursor_pt_x, cursor_pt_y, is_choosing, now):
    """Extracted file browser & PDF chooser with dwell selection from reference snippet."""
    global browser_scroll_idx, current_dir, dir_items, browser_open, dwell_target, dwell_start_time

    panel_x1, panel_y1 = 140, 95
    panel_x2, panel_y2 = w - 140, h - 55
    cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (32, 34, 40), -1)
    cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (0, 200, 255), 2)

    short_dir = current_dir if len(current_dir) < 62 else "..." + current_dir[-59:]
    cv2.putText(
        img,
        f"SELECT PDF FILE: {short_dir}",
        (panel_x1 + 20, panel_y1 + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 200),
        2,
    )

    close_rect = (panel_x2 - 120, panel_y1 + 10, panel_x2 - 20, panel_y1 + 45)
    cv2.rectangle(img, (close_rect[0], close_rect[1]), (close_rect[2], close_rect[3]), (50, 50, 180), -1)
    cv2.putText(
        img,
        "CLOSE [X]",
        (close_rect[0] + 12, close_rect[1] + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
    )

    row_h = 46
    list_top = panel_y1 + 60
    max_rows = (panel_y2 - list_top - 20) // row_h
    max_scroll = max(0, len(dir_items) - max_rows)
    browser_scroll_idx = max(0, min(browser_scroll_idx, max_scroll))

    hovered_item_id = None

    if (
        cursor_pt_x is not None
        and close_rect[0] <= cursor_pt_x <= close_rect[2]
        and close_rect[1] <= cursor_pt_y <= close_rect[3]
    ):
        hovered_item_id = "CLOSE_BTN"
        if is_choosing:
            if dwell_target != hovered_item_id:
                dwell_target = hovered_item_id
                dwell_start_time = now
            elif now - dwell_start_time >= DWELL_CLICK_SECONDS:
                browser_open = False
                reset_selection_state()
                return

    for idx in range(max_rows):
        item_idx = browser_scroll_idx + idx
        if item_idx >= len(dir_items):
            break
        label, full_path, kind = dir_items[item_idx]
        ry1 = list_top + idx * row_h
        ry2 = ry1 + row_h - 6
        rx1, rx2 = panel_x1 + 20, panel_x2 - 20

        is_hover = cursor_pt_x is not None and rx1 <= cursor_pt_x <= rx2 and ry1 <= cursor_pt_y <= ry2
        row_col = (75, 85, 105) if is_hover else (48, 50, 58)
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), row_col, -1)

        text_col = (120, 220, 255) if kind == "DIR" else (140, 255, 160)
        cv2.putText(img, label[:72], (rx1 + 15, ry1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 2)

        if is_hover:
            hovered_item_id = f"ROW_{item_idx}"
            if is_choosing:
                if dwell_target != hovered_item_id:
                    dwell_target = hovered_item_id
                    dwell_start_time = now
                else:
                    progress = min(1.0, (now - dwell_start_time) / DWELL_CLICK_SECONDS)
                    bar_w = int((rx2 - rx1) * progress)
                    cv2.rectangle(img, (rx1, ry2 - 4), (rx1 + bar_w, ry2), (0, 255, 180), -1)
                    if progress >= 1.0:
                        reset_selection_state()
                        if kind == "DIR":
                            open_directory_in_browser(full_path)
                        elif kind == "PDF":
                            load_pdf_file(full_path)
                        break

    if hovered_item_id is None or not is_choosing:
        reset_dwell_state()


pTime = 0.0

while cap.isOpened():
    success, frame = cap.read()
    if not success or frame is None:
        continue

    if frame.shape[1] != w or frame.shape[0] != h:
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

    frame = cv2.flip(frame, 1)

    # Apply queued voice commands safely on the main loop
    process_voice_commands()

    # DIP STEP 1: Original Image
    original_image = frame.copy()

    # DIP STEP 2: Grayscale Conversion
    gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)

    # DIP STEP 3: Gaussian Blur
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # Run handDetector pipeline
    detector.findHands(original_image, draw=False)
    lmList = detector.findPosition(original_image, handNo=0, draw=False)
    fingers = detector.fingersUp()

    canvas = page_canvases[current_page]
    preview_layer = np.zeros_like(canvas)
    now = time.time()
    mode = f"CAM #{active_cam_idx} | MOUSE ACTIVE (NO HAND)"
    two_fingers_up = False
    index_only_posture = False
    active_sel_x, active_sel_y = None, None
    browser_sel_x, browser_sel_y = None, None

    if mouse_down and app_mode == "WRITE" and mouse_shape_start is not None and mouse_x is not None:
        commit_shape(preview_layer, current_tool, mouse_shape_start, (mouse_x, mouse_y), current_color)

    if len(lmList) == 21 and len(fingers) == 5:
        raw_x = float(lmList[8][1])
        raw_y = float(lmList[8][2])
        smooth_x, smooth_y, hand_speed_px = adaptive_smooth_point(raw_x, raw_y, smooth_x, smooth_y)

        _, index_up, middle_up, ring_up, pinky_up = [bool(f) for f in fingers]
        joint_angle = get_index_joint_angle(lmList)
        vertical_reach = get_index_vertical_reach(lmList)

        other_fingers_down = (not middle_up) and (not ring_up) and (not pinky_up)
        is_fist_punch = (not index_up) and other_fingers_down and (joint_angle < 95.0) and (vertical_reach < 0.22)
        index_only_posture = other_fingers_down and (not is_fist_punch)
        two_fingers_up = index_up and middle_up and (not ring_up) and (not pinky_up)
        is_palm_erase = index_up and middle_up and ring_up and pinky_up

        # 1. PUNCH / CLOSED FIST -> Immediately Freeze & Commit Active Shape
        if is_fist_punch:
            mode = f"CAM #{active_cam_idx} | PUNCH LOCKED (FROZEN)"
            reset_touchpad_tracking()
            reset_air_selection()
            reset_palm_erase()
            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None
            reset_stroke_history()

        # 2. OPEN PALM (4 FINGERS UP) -> Palm Erasing in WRITE Mode (when browser is closed)
        elif is_palm_erase and app_mode == "WRITE" and not browser_open:
            reset_touchpad_tracking()
            reset_air_selection()
            reset_stroke_history()
            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None

            px, py = get_palm_center(lmList)
            if not palm_erasing_active:
                save_undo_state(current_page)
                palm_erasing_active = True
                palm_erase_x, palm_erase_y = px, py
                erase_with_palm(canvas, None, (px, py), PALM_ERASE_RADIUS)
            else:
                erase_with_palm(canvas, (palm_erase_x, palm_erase_y), (px, py), PALM_ERASE_RADIUS)
                palm_erase_x, palm_erase_y = px, py

            mode = f"CAM #{active_cam_idx} | PALM ERASING"

        # 3. TWO FINGERS UP -> Instant Select UI / PDF Controls + Touchpad Scroll
        elif two_fingers_up:
            reset_stroke_history()
            reset_palm_erase()
            reset_dwell_state()
            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None

            mid_touch_x = 0.5 * (lmList[8][1] + lmList[12][1])
            mid_touch_y = 0.5 * (lmList[8][2] + lmList[12][2])
            active_sel_x, active_sel_y = smooth_selection_cursor(mid_touch_x, mid_touch_y, alpha=0.65)

            in_toolbar_zone = active_sel_y <= 72
            in_side_zone = (
                pdf_doc is not None
                and not browser_open
                and (w - 75) <= active_sel_x <= (w - 12)
                and 90 <= active_sel_y <= 325
            )

            if in_toolbar_zone or in_side_zone:
                mode = f"CAM #{active_cam_idx} | 2 FINGERS: INSTANT SELECT"
                reset_touchpad_tracking()
            elif browser_open:
                mode = f"CAM #{active_cam_idx} | BROWSER OPEN: HOLD 1 INDEX TO CHOOSE (WHEEL TO SCROLL)"
                reset_touchpad_tracking()
            elif app_mode == "READ" and pdf_doc is not None:
                mode = f"CAM #{active_cam_idx} | READ: 2 FINGERS TOUCHPAD SCROLL"
                if prev_touch_y is not None:
                    dy = active_sel_y - prev_touch_y
                    if abs(dy) > SCROLL_DEADZONE_PX:
                        scroll_pdf_by(-dy * SCROLL_GAIN)
                prev_touch_y = active_sel_y
            else:
                mode = f"CAM #{active_cam_idx} | 2 FINGERS: INSTANT SELECT"
                reset_touchpad_tracking()

        # 4. INDEX FINGER ONLY -> Choose Folder/PDF in Browser, or Draw in WRITE Mode
        elif index_only_posture:
            reset_touchpad_tracking()
            reset_palm_erase()

            if browser_open:
                if shape_start is not None:
                    commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                    shape_start = None
                reset_stroke_history()
                browser_sel_x, browser_sel_y = smooth_selection_cursor(raw_x, raw_y, alpha=0.45)
                mode = f"CAM #{active_cam_idx} | FILE SELECT (HOLD TO OPEN)"
            elif app_mode == "WRITE":
                armed_target = None
                reset_dwell_state()
                speed_tag = "FAST TRACK" if hand_speed_px > 20.0 else "PRECISION"
                mode = f"CAM #{active_cam_idx} | WRITE ({current_tool} | {speed_tag})"
                if current_tool == "FREE":
                    if prev_x is None:
                        save_undo_state(current_page)
                        prev_x, prev_y = smooth_x, smooth_y
                    elif mid_x is None:
                        mid_x, mid_y = smooth_x, smooth_y
                        cv2.line(
                            canvas,
                            (int(prev_x), int(prev_y)),
                            (int(mid_x), int(mid_y)),
                            current_color,
                            5,
                            cv2.LINE_AA,
                        )
                    else:
                        draw_smooth_stroke(
                            canvas,
                            (prev_x, prev_y),
                            (mid_x, mid_y),
                            (smooth_x, smooth_y),
                            current_color,
                            5,
                        )
                        prev_x, prev_y = mid_x, mid_y
                        mid_x, mid_y = smooth_x, smooth_y
                elif current_tool in ("LINE", "RECT", "CIRCLE"):
                    if shape_start is None:
                        save_undo_state(current_page)
                        shape_start = (smooth_x, smooth_y)
                    commit_shape(preview_layer, current_tool, shape_start, (smooth_x, smooth_y), current_color)
            else:
                armed_target = None
                reset_dwell_state()
                if shape_start is not None:
                    commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                    shape_start = None
                reset_stroke_history()
                mode = f"CAM #{active_cam_idx} | 1 INDEX: DRAW | PALM: ERASE | 2 FINGERS: SELECT"

        else:
            reset_touchpad_tracking()
            reset_air_selection()
            reset_stroke_history()
            reset_palm_erase()
            mode = f"CAM #{active_cam_idx} | 1 INDEX: DRAW | PALM: ERASE | 2 FINGERS: SELECT | FIST: LOCK"

    else:
        reset_stroke_history()
        reset_touchpad_tracking()
        reset_air_selection()
        reset_palm_erase()

    canvas = page_canvases[current_page]

    # Compose base display (PDF viewport or camera feed)
    if pdf_doc is not None and not browser_open:
        display = compose_pdf_viewport()
    else:
        if show_dip_preview:
            display = cv2.cvtColor(blurred_image, cv2.COLOR_GRAY2BGR)
        else:
            display = original_image.copy()

    # Draw full 21-point hand skeleton (green lines + red joint dots)
    if show_hand_skeleton and not show_dip_preview and not (pdf_doc is not None and not browser_open):
        detector.drawLandmarks(display, radius=4)

    # Merge persistent ink + live shape preview
    combined_ink = cv2.add(canvas, preview_layer)
    ink_mask = cv2.cvtColor(combined_ink, cv2.COLOR_BGR2GRAY) > 0
    display[ink_mask] = combined_ink[ink_mask]

    draw_toolbar(display)
    process_air_selection(display, active_sel_x, active_sel_y, now, bool(len(lmList) == 21 and two_fingers_up))

    if browser_open:
        draw_file_browser(
            display,
            browser_sel_x,
            browser_sel_y,
            bool(len(lmList) == 21 and index_only_posture),
            now,
        )

    # Draw cursor / eraser indicator
    if palm_erasing_active and palm_erase_x is not None and palm_erase_y is not None:
        cv2.circle(display, (int(palm_erase_x), int(palm_erase_y)), PALM_ERASE_RADIUS, (0, 255, 255), 2)
    elif browser_open and len(lmList) == 21 and browser_sel_x is not None and browser_sel_y is not None:
        cx_i, cy_i = int(browser_sel_x), int(browser_sel_y)
        cv2.circle(display, (cx_i, cy_i), 11, (0, 255, 180), 2)
        if dwell_target is not None:
            prog = min(1.0, (now - dwell_start_time) / DWELL_CLICK_SECONDS)
            cv2.ellipse(display, (cx_i, cy_i), (16, 16), -90, 0, int(360.0 * prog), (0, 255, 255), 3)
        cv2.circle(display, (cx_i, cy_i), 3, (0, 255, 255), -1)
    elif len(lmList) == 21 and two_fingers_up and active_sel_x is not None and active_sel_y is not None:
        cv2.circle(display, (int(active_sel_x), int(active_sel_y)), 11, (0, 255, 255), 2)
        cv2.circle(display, (int(active_sel_x), int(active_sel_y)), 3, (0, 255, 180), -1)
    elif (
        len(lmList) == 21
        and smooth_x is not None
        and smooth_y is not None
        and app_mode == "WRITE"
        and not browser_open
    ):
        cv2.circle(display, (int(smooth_x), int(smooth_y)), 8, current_color, 2)

    # FPS calculation & bottom status bar
    cTime = time.time()
    fps = 1.0 / max(cTime - pTime, 1e-6)
    pTime = cTime

    active_notice = status_notice if now < status_notice_until else ""
    cv2.rectangle(display, (0, h - 32), (w, h), (18, 18, 18), -1)
    voice_tag = "VOICE:ON" if VOICE_AVAILABLE else "VOICE:OFF"
    status_msg = (
        f"FPS: {int(fps)} | {voice_tag} | {mode} | "
        f"[C] Cam [Z] Undo [Y] Redo [K] Clear [O] Browser [H] Skeleton [M] Mode [P] PIP [D] DIP [Q] Quit"
    )
    if active_notice:
        status_msg = f"{active_notice}  ||  {status_msg}"
    cv2.putText(display, status_msg, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

    # Optional Picture-in-Picture camera preview when reading a PDF
    if pdf_doc is not None and show_camera_pip and not browser_open:
        pip_w, pip_h = 224, 126
        pip = original_image.copy()
        if show_hand_skeleton:
            detector.drawLandmarks(pip, radius=3)
        pip = cv2.resize(pip, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
        px1, py1 = 12, h - pip_h - 42
        display[py1:py1 + pip_h, px1:px1 + pip_w] = pip
        cv2.rectangle(display, (px1, py1), (px1 + pip_w, py1 + pip_h), (0, 200, 255), 2)

    cv2.imshow(WINDOW_NAME, display)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q"), 27):
        break
    elif key in (ord("c"), ord("C")):
        switch_camera()
    elif key in (ord("z"), ord("Z")):
        undo_action(current_page)
    elif key in (ord("y"), ord("Y")):
        redo_action(current_page)
    elif key in (ord("k"), ord("K")):
        clear_page_canvas(current_page)
    elif key in (ord("o"), ord("O")):
        toggle_pdf_browser()
    elif key in (ord("h"), ord("H")):
        show_hand_skeleton = not show_hand_skeleton
    elif key in (ord("m"), ord("M")):
        app_mode = "READ" if app_mode == "WRITE" else "WRITE"
    elif key in (ord("p"), ord("P")):
        show_camera_pip = not show_camera_pip
    elif key in (ord("d"), ord("D")):
        show_dip_preview = not show_dip_preview

voice_stop_event.set()
detector.close()
close_pdf_file()
cap.release()
cv2.destroyAllWindows()