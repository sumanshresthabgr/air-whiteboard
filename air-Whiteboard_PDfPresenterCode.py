import cv2
import numpy as np
import urllib.request
import os
import time
import math
import pymupdf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Auto-download MediaPipe Hand Landmarker model
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

# 2. Configure MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.45,
    min_hand_presence_confidence=0.45,
    min_tracking_confidence=0.45
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not open webcam.")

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
pdf_scroll_y = 0
SCROLL_STEP_PX = 180
show_camera_pip = True

# DIP processing preview
show_dip_preview = False

# App Interaction Mode: 'WRITE' or 'READ'
app_mode = 'WRITE'

browser_open = False
current_dir = os.path.expanduser("~")
dir_items = []
browser_scroll_idx = 0
dwell_target = None
dwell_start_time = 0.0
DWELL_CLICK_SECONDS = 0.65

# Velocity-Adaptive Drawing & Shape States
prev_x, prev_y = None, None
mid_x, mid_y = None, None
smooth_x, smooth_y = None, None
MIN_SMOOTHING = 0.25   # High stability for slow/precise writing
MAX_SMOOTHING = 0.94   # Near-zero lag for fast hand movements
SPEED_LOW_PX = 5.0
SPEED_HIGH_PX = 38.0

shape_start = None
tools = ['FREE', 'LINE', 'RECT', 'CIRCLE', 'CLEAR', 'OPEN PDF']
current_tool = 'FREE'

colors = {
    'RED': (0, 0, 255),
    'YELLOW': (0, 255, 255),
    'BLUE': (255, 100, 0),
    'GREEN': (0, 220, 0),
}
color_names = list(colors.keys())
current_color = colors['RED']

# Mouse Cursor State
mouse_x, mouse_y = None, None
mouse_down = False
mouse_panning = False
mouse_prev_x, mouse_prev_y = None, None
mouse_shape_start = None

# Index Finger Flick Scroll & Palm Tracking
palm_x_history = []
prev_palm_pos = None
base_tip_offset_y = None
flick_state = "NEUTRAL"
flick_state_time = 0.0
last_scroll_dir = "NONE"
scroll_feedback_until = 0.0
prev_touch_x, prev_touch_y = None, None
last_ui_action_time = 0.0
PAGE_TURN_COOLDOWN = 0.9


def adaptive_smooth_point(raw_x, raw_y, cur_smooth_x, cur_smooth_y):
    """
    Dynamically scales smoothing factor based on hand velocity:
    - Slow hand -> low alpha (smooths out micro-jitter)
    - Fast hand -> high alpha up to 0.94 (follows rapid strokes immediately without lag)
    """
    if cur_smooth_x is None or cur_smooth_y is None:
        return float(raw_x), float(raw_y), 0.0

    dist = math.hypot(raw_x - cur_smooth_x, raw_y - cur_smooth_y)
    t = max(0.0, min(1.0, (dist - SPEED_LOW_PX) / (SPEED_HIGH_PX - SPEED_LOW_PX)))
    alpha = MIN_SMOOTHING + t * (MAX_SMOOTHING - MIN_SMOOTHING)

    nx = alpha * raw_x + (1.0 - alpha) * cur_smooth_x
    ny = alpha * raw_y + (1.0 - alpha) * cur_smooth_y
    return nx, ny, dist


def draw_smooth_stroke(canvas, p0, p1, p2, color, thickness=5):
    """
    Draws a continuous quadratic Bezier curve across (p0 -> p1 -> p2) so fast hand
    strokes remain fluid and rounded rather than choppy straight segments.
    """
    if p0 is None or p1 is None:
        return
    if p2 is None:
        cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), color, thickness, cv2.LINE_AA)
        return

    # Midpoints for C1-continuous quadratic spline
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
        
#for redo undo
def save_undo_state(page_idx):
    undo_stacks.setdefault(page_idx, [])
    redo_stacks.setdefault(page_idx, [])

    undo_stacks[page_idx].append(page_canvases[page_idx].copy())

    if len(undo_stacks[page_idx]) > MAX_HISTORY:
        undo_stacks[page_idx].pop(0)

    redo_stacks[page_idx].clear()


def undo_action(page_idx):
    if undo_stacks.get(page_idx):
        redo_stacks.setdefault(page_idx, []).append(
            page_canvases[page_idx].copy()
        )
        page_canvases[page_idx] = undo_stacks[page_idx].pop()


def redo_action(page_idx):
    if redo_stacks.get(page_idx):
        undo_stacks.setdefault(page_idx, []).append(
            page_canvases[page_idx].copy()
        )
        page_canvases[page_idx] = redo_stacks[page_idx].pop()


def refresh_directory(path):
    items = [(".. (Parent Folder)", os.path.dirname(path), "DIR")]
    try:
        entries = sorted(os.listdir(path), key=lambda s: s.lower())
        for name in entries:
            if name.startswith('.'):
                continue
            full = os.path.join(path, name)
            if os.path.isdir(full):
                items.append((f"[DIR] {name}", full, "DIR"))
        for name in entries:
            full = os.path.join(path, name)
            if os.path.isfile(full) and name.lower().endswith(".pdf"):
                items.append((f"[PDF] {name}", full, "PDF"))
    except PermissionError:
        pass
    return items


dir_items = refresh_directory(current_dir)


def load_pdf_file(path):
    global pdf_doc, total_pages, current_page, page_canvases, pdf_full_img, pdf_scroll_y, last_scroll_dir, app_mode, undo_stacks, redo_stacks
    pdf_doc = pymupdf.open(path)
    total_pages = len(pdf_doc)
    current_page = 0
    page_canvases = {0: np.zeros((h, w, 3), dtype=np.uint8)}
    undo_stacks = {0: []}
    redo_stacks = {0: []}
    pdf_scroll_y = 0
    last_scroll_dir = "NONE"
    app_mode = 'READ'
    pdf_full_img = render_pdf_page_highres(0)


def close_pdf_file():
    global pdf_doc, total_pages, current_page, page_canvases, pdf_full_img, pdf_scroll_y, last_scroll_dir, undo_stacks, redo_stacks
    if pdf_doc is not None:
        pdf_doc.close()
    pdf_doc = None
    total_pages = 0
    current_page = 0
    page_canvases = {0: np.zeros((h, w, 3), dtype=np.uint8)}
    undo_stacks = {0: []}
    redo_stacks = {0: []}
    pdf_full_img = None
    pdf_scroll_y = 0
    last_scroll_dir = "NONE"


def scroll_pdf_by(delta_px):
    global pdf_scroll_y
    if pdf_doc is None or pdf_full_img is None:
        return
    max_scroll = max(0, pdf_full_img.shape[0] - (h - 115))
    pdf_scroll_y = max(0, min(max_scroll, pdf_scroll_y + delta_px))


def change_pdf_page(delta):
    global current_page, pdf_full_img, pdf_scroll_y, last_scroll_dir
    if pdf_doc is None:
        return
    new_page = current_page + delta
    if 0 <= new_page < total_pages:
        current_page = new_page
        page_canvases.setdefault(current_page, np.zeros((h, w, 3), dtype=np.uint8))
        undo_stacks.setdefault(current_page, [])
        redo_stacks.setdefault(current_page, [])
        pdf_full_img = render_pdf_page_highres(current_page)
        pdf_scroll_y = 0
        last_scroll_dir = "NONE"


def render_pdf_page_highres(page_idx):
    if pdf_doc is None:
        return None
    page = pdf_doc[page_idx]
    pix = page.get_pixmap(dpi=150)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    target_w = w - 80
    scale = target_w / img.shape[1]
    new_h = int(img.shape[0] * scale)
    return cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_AREA)


def compose_pdf_viewport():
    bg = np.full((h, w, 3), 28, dtype=np.uint8)
    if pdf_full_img is None:
        return bg
    view_top = 80
    view_h = h - 115
    img_h, img_w, _ = pdf_full_img.shape
    max_scroll = max(0, img_h - view_h)
    clamped_scroll = max(0, min(pdf_scroll_y, max_scroll))

    slice_h = min(view_h, img_h - clamped_scroll)
    y_dest = view_top + (view_h - slice_h) // 2
    bg[y_dest:y_dest + slice_h, 40:40 + img_w] = pdf_full_img[clamped_scroll:clamped_scroll + slice_h, :]
    return bg


def get_finger_states(landmarks):
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y
    return index_up, middle_up, ring_up, pinky_up


def get_index_joint_angle(landmarks):
    a = np.array([landmarks[5].x, landmarks[5].y])
    b = np.array([landmarks[6].x, landmarks[6].y])
    c = np.array([landmarks[8].x, landmarks[8].y])
    ba = a - b
    bc = c - b
    norm_prod = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm_prod < 1e-6:
        return 170.0
    cos_angle = np.clip(np.dot(ba, bc) / norm_prod, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def get_index_vertical_reach(landmarks):
    palm_len = math.dist((landmarks[0].x, landmarks[0].y), (landmarks[9].x, landmarks[9].y))
    if palm_len < 1e-5:
        return 0.75
    return (landmarks[5].y - landmarks[8].y) / palm_len


def is_palm_shaking(palm_x, now):
    global palm_x_history
    palm_x_history.append((now, palm_x))
    palm_x_history = [p for p in palm_x_history if now - p[0] < 0.65]
    if len(palm_x_history) < 6:
        return False

    xs = [p[1] for p in palm_x_history]
    if (max(xs) - min(xs)) < 0.065:
        return False

    reversals = 0
    last_dir = 0
    for i in range(1, len(xs)):
        diff = xs[i] - xs[i - 1]
        if abs(diff) > 0.012:
            cur_dir = 1 if diff > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir
    return reversals >= 2


def commit_shape(canvas, tool, start_pt, end_pt, color, thickness=4):
    if start_pt is None or end_pt is None:
        return
    sp = (int(start_pt[0]), int(start_pt[1]))
    ep = (int(end_pt[0]), int(end_pt[1]))
    if tool == 'LINE':
        cv2.line(canvas, sp, ep, color, thickness, cv2.LINE_AA)
    elif tool == 'RECT':
        cv2.rectangle(canvas, sp, ep, color, thickness, cv2.LINE_AA)
    elif tool == 'CIRCLE':
        radius = int(math.dist(sp, ep))
        cv2.circle(canvas, sp, radius, color, thickness, cv2.LINE_AA)


def reset_stroke_history():
    global prev_x, prev_y, mid_x, mid_y
    prev_x, prev_y = None, None
    mid_x, mid_y = None, None


def get_active_tools():
    active = list(tools)
    if pdf_doc is not None:
        active.append('CLOSE PDF')
    return active


def handle_toolbar_click(x, y):
    global current_color, app_mode, browser_open, dir_items, current_tool
    if not (12 <= y <= 60):
        return False

    box_w, gap = 64, 6
    for i, name in enumerate(color_names):
        x1 = 12 + i * (box_w + gap)
        if x1 <= x <= x1 + box_w:
            current_color = colors[name]
            app_mode = 'WRITE'
            return True

    mode_x1 = 12 + len(color_names) * (box_w + gap) + 10
    mode_x2 = mode_x1 + 128
    if mode_x1 <= x <= mode_x2:
        app_mode = 'READ' if app_mode == 'WRITE' else 'WRITE'
        return True

    active_tools = get_active_tools()
    tool_w = 88
    start_x = w - (len(active_tools) * (tool_w + gap)) - 12
    for i, tool in enumerate(active_tools):
        x1 = start_x + i * (tool_w + gap)
        if x1 <= x <= x1 + tool_w:
            if tool == 'CLEAR':
                if app_mode == 'WRITE':
                    page_canvases[current_page] = np.zeros((h, w, 3), dtype=np.uint8)
            elif tool == 'OPEN PDF':
                browser_open = not browser_open
                if browser_open:
                    dir_items = refresh_directory(current_dir)
            elif tool == 'CLOSE PDF':
                close_pdf_file()
            else:
                current_tool = tool
                app_mode = 'WRITE'
            return True

    return True


def handle_pdf_side_controls(x, y):
    if pdf_doc is None or browser_open:
        return False
    bx1, bx2 = w - 75, w - 12
    if not (bx1 <= x <= bx2):
        return False
    if 90 <= y <= 140:
        scroll_pdf_by(-SCROLL_STEP_PX)
        return True
    if 150 <= y <= 200:
        scroll_pdf_by(SCROLL_STEP_PX)
        return True
    if 215 <= y <= 265:
        change_pdf_page(-1)
        return True
    if 275 <= y <= 325:
        change_pdf_page(1)
        return True
    return False


def handle_browser_mouse_click(x, y):
    global browser_open, current_dir, dir_items, browser_scroll_idx
    panel_x1, panel_y1 = 140, 95
    panel_x2, panel_y2 = w - 140, h - 55

    close_rect = (panel_x2 - 120, panel_y1 + 10, panel_x2 - 20, panel_y1 + 45)
    if close_rect[0] <= x <= close_rect[2] and close_rect[1] <= y <= close_rect[3]:
        browser_open = False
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
                current_dir = full_path
                dir_items = refresh_directory(current_dir)
                browser_scroll_idx = 0
            elif kind == "PDF":
                load_pdf_file(full_path)
                browser_open = False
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

        if app_mode == 'READ' and pdf_doc is not None:
            mouse_panning = True
            mouse_prev_x, mouse_prev_y = x, y
            return

        if app_mode == 'WRITE':
            save_undo_state(current_page)
            mouse_down = True
            mouse_prev_x, mouse_prev_y = x, y
            if current_tool in ('LINE', 'RECT', 'CIRCLE'):
                mouse_shape_start = (x, y)

    elif event == cv2.EVENT_MBUTTONDOWN:
        if pdf_doc is not None and not browser_open:
            mouse_panning = True
            mouse_prev_x, mouse_prev_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if mouse_panning and mouse_prev_y is not None:
            dy = y - mouse_prev_y
            scroll_pdf_by(-dy)
            mouse_prev_x, mouse_prev_y = x, y
        elif mouse_down and app_mode == 'WRITE' and not browser_open and y > 72:
            if current_tool == 'FREE':
                if mouse_prev_x is not None and mouse_prev_y is not None:
                    cv2.line(page_canvases[current_page], (mouse_prev_x, mouse_prev_y), (x, y),
                             current_color, 5, cv2.LINE_AA)
                mouse_prev_x, mouse_prev_y = x, y

    elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MBUTTONUP):
        if mouse_down and app_mode == 'WRITE':
            if current_tool in ('LINE', 'RECT', 'CIRCLE') and mouse_shape_start is not None:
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
            scroll_pdf_by(step * 90)


WINDOW_NAME = "Air Whiteboard & PDF Touchpad"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, mouse_callback)


def is_hovered(x1, y1, x2, y2):
    if mouse_x is not None and x1 <= mouse_x <= x2 and y1 <= mouse_y <= y2:
        return True
    if smooth_x is not None and x1 <= smooth_x <= x2 and y1 <= smooth_y <= y2:
        return True
    return False


def draw_toolbar(img):
    cv2.rectangle(img, (0, 0), (w, 72), (22, 22, 22), -1)

    box_w, box_h, gap = 64, 48, 6
    for i, name in enumerate(color_names):
        x1 = 12 + i * (box_w + gap)
        y1 = 12
        x2, y2 = x1 + box_w, y1 + box_h
        cv2.rectangle(img, (x1, y1), (x2, y2), colors[name], -1)
        is_sel = (colors[name] == current_color) and (app_mode == 'WRITE')
        border_col = (0, 255, 255) if is_hovered(x1, y1, x2, y2) else (255, 255, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 3 if (is_sel or is_hovered(x1, y1, x2, y2)) else 1)
        txt_col = (0, 0, 0) if name == 'YELLOW' else (255, 255, 255)
        cv2.putText(img, name, (x1 + 6, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, txt_col, 2)

    mode_x1 = 12 + len(color_names) * (box_w + gap) + 10
    mode_x2 = mode_x1 + 128
    mode_col = (0, 150, 255) if app_mode == 'READ' else (200, 90, 0)
    cv2.rectangle(img, (mode_x1, 12), (mode_x2, 60), mode_col, -1)
    border_col = (0, 255, 255) if is_hovered(mode_x1, 12, mode_x2, 60) else (255, 255, 255)
    cv2.rectangle(img, (mode_x1, 12), (mode_x2, 60), border_col, 2)
    cv2.putText(img, f"MODE: {app_mode}", (mode_x1 + 10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2)

    active_tools = get_active_tools()
    tool_w = 88
    start_x = w - (len(active_tools) * (tool_w + gap)) - 12
    for i, tool in enumerate(active_tools):
        x1 = start_x + i * (tool_w + gap)
        y1 = 12
        x2, y2 = x1 + tool_w, y1 + box_h
        if tool == 'OPEN PDF':
            bg_col = (0, 165, 110) if not browser_open else (0, 100, 220)
        elif tool == 'CLOSE PDF':
            bg_col = (40, 40, 190)
        else:
            is_active = (tool == current_tool) and (app_mode == 'WRITE')
            bg_col = (0, 140, 255) if is_active else (58, 58, 58)
        cv2.rectangle(img, (x1, y1), (x2, y2), bg_col, -1)
        border_col = (0, 255, 255) if is_hovered(x1, y1, x2, y2) else (220, 220, 220)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_col, 2 if is_hovered(x1, y1, x2, y2) else 1)
        cv2.putText(img, tool, (x1 + 6, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 2)

    if pdf_doc is not None:
        page_txt = f"Page {current_page + 1}/{total_pages}"
        cv2.putText(img, page_txt, (mode_x2 + 16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 200), 2)

        if not browser_open:
            bx1, bx2 = w - 75, w - 12
            side_btns = [
                (90, 140, "UP"),
                (150, 200, "DOWN"),
                (215, 265, "PREV"),
                (275, 325, "NEXT"),
            ]
            for by1, by2, lbl in side_btns:
                hov = is_hovered(bx1, by1, bx2, by2)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (80, 95, 120) if hov else (45, 48, 55), -1)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 255, 255) if hov else (180, 180, 180), 1)
                cv2.putText(img, lbl, (bx1 + 10, by1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_file_browser(img, hand_x, hand_y, is_clicking, now):
    global browser_scroll_idx, current_dir, dir_items, browser_open, dwell_target, dwell_start_time

    panel_x1, panel_y1 = 140, 95
    panel_x2, panel_y2 = w - 140, h - 55
    cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (32, 34, 40), -1)
    cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (0, 200, 255), 2)

    short_dir = current_dir if len(current_dir) < 62 else "..." + current_dir[-59:]
    cv2.putText(img, f"SELECT PDF FILE: {short_dir}", (panel_x1 + 20, panel_y1 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 200), 2)

    close_rect = (panel_x2 - 120, panel_y1 + 10, panel_x2 - 20, panel_y1 + 45)
    cv2.rectangle(img, (close_rect[0], close_rect[1]), (close_rect[2], close_rect[3]), (50, 50, 180), -1)
    cv2.putText(img, "CLOSE [X]", (close_rect[0] + 12, close_rect[1] + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    row_h = 46
    list_top = panel_y1 + 60
    max_rows = (panel_y2 - list_top - 20) // row_h
    max_scroll = max(0, len(dir_items) - max_rows)
    browser_scroll_idx = max(0, min(browser_scroll_idx, max_scroll))

    hovered_item_id = None

    if hand_x is not None and close_rect[0] <= hand_x <= close_rect[2] and close_rect[1] <= hand_y <= close_rect[3]:
        hovered_item_id = "CLOSE_BTN"
        if is_clicking:
            if dwell_target != hovered_item_id:
                dwell_target = hovered_item_id
                dwell_start_time = now
            elif now - dwell_start_time >= DWELL_CLICK_SECONDS:
                browser_open = False
                dwell_target = None
                return

    for idx in range(max_rows):
        item_idx = browser_scroll_idx + idx
        if item_idx >= len(dir_items):
            break
        label, full_path, kind = dir_items[item_idx]
        ry1 = list_top + idx * row_h
        ry2 = ry1 + row_h - 6
        rx1, rx2 = panel_x1 + 20, panel_x2 - 20

        hand_hover = (hand_x is not None and rx1 <= hand_x <= rx2 and ry1 <= hand_y <= ry2)
        mouse_hover = (mouse_x is not None and rx1 <= mouse_x <= rx2 and ry1 <= mouse_y <= ry2)
        row_col = (75, 85, 105) if (hand_hover or mouse_hover) else (48, 50, 58)
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), row_col, -1)

        text_col = (120, 220, 255) if kind == "DIR" else (140, 255, 160)
        cv2.putText(img, label[:72], (rx1 + 15, ry1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 2)

        if hand_hover:
            hovered_item_id = f"ROW_{item_idx}"
            if is_clicking:
                if dwell_target != hovered_item_id:
                    dwell_target = hovered_item_id
                    dwell_start_time = now
                else:
                    progress = min(1.0, (now - dwell_start_time) / DWELL_CLICK_SECONDS)
                    bar_w = int((rx2 - rx1) * progress)
                    cv2.rectangle(img, (rx1, ry2 - 4), (rx1 + bar_w, ry2), (0, 255, 180), -1)
                    if progress >= 1.0:
                        dwell_target = None
                        if kind == "DIR":
                            current_dir = full_path
                            dir_items = refresh_directory(current_dir)
                            browser_scroll_idx = 0
                        elif kind == "PDF":
                            load_pdf_file(full_path)
                            browser_open = False
                        break

    if hovered_item_id is None or not is_clicking:
        dwell_target = None


while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)

    # DIP STEP 1: Original Image
    original_image = frame.copy()

    # DIP STEP 2: Grayscale Conversion
    gray_image = cv2.cvtColor(
        original_image, cv2.COLOR_BGR2GRAY
    )

    # DIP STEP 3: Gaussian Blur
    blurred_image = cv2.GaussianBlur(
        gray_image, (5, 5), 0
    )

    # Keep original RGB image for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect(mp_image)
    canvas = page_canvases[current_page]
    preview_layer = np.zeros_like(canvas)
    now = time.time()
    mode = "MOUSE ACTIVE (NO HAND)"
    single_finger_active = False

    if mouse_down and app_mode == 'WRITE' and mouse_shape_start is not None and mouse_x is not None:
        commit_shape(preview_layer, current_tool, mouse_shape_start, (mouse_x, mouse_y), current_color)

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        raw_x = landmarks[8].x * w
        raw_y = landmarks[8].y * h

        # Velocity-adaptive smoothing: tracks fast hand strokes instantly, smooths slow jitter
        smooth_x, smooth_y, hand_speed_px = adaptive_smooth_point(raw_x, raw_y, smooth_x, smooth_y)

        index_up, middle_up, ring_up, pinky_up = get_finger_states(landmarks)
        joint_angle = get_index_joint_angle(landmarks)
        vertical_reach = get_index_vertical_reach(landmarks)

        wrist_pos = (landmarks[0].x, landmarks[0].y)
        palm_speed = 0.0 if prev_palm_pos is None else math.dist(wrist_pos, prev_palm_pos)
        prev_palm_pos = wrist_pos

        other_fingers_down = (not middle_up) and (not ring_up) and (not pinky_up)
        is_fist_punch = (not index_up) and other_fingers_down and (joint_angle < 95.0) and (vertical_reach < 0.22)
        index_only_posture = other_fingers_down and (not is_fist_punch)
        two_fingers_up = index_up and middle_up and (not ring_up) and (not pinky_up)

        # 1. PUNCH / CLOSED FIST -> Immediately Freeze & Stop Scroll
        if is_fist_punch:
            if last_scroll_dir == "UP":
                mode = "PUNCH LOCK: STOPPED AT SCROLL UP"
            elif last_scroll_dir == "DOWN":
                mode = "PUNCH LOCK: STOPPED AT SCROLL DOWN"
            else:
                mode = "PUNCH LOCKED (FROZEN)"
            palm_x_history.clear()
            base_tip_offset_y = None
            flick_state = "NEUTRAL"
            prev_touch_x, prev_touch_y = None, None
            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None
            reset_stroke_history()

        # 2. INDEX FINGER ONLY -> Index Flick Scroll (READ mode / Browser) OR Adaptive Draw (WRITE mode)
        elif index_only_posture:
            single_finger_active = (joint_angle > 140.0)
            palm_x_history.clear()
            prev_touch_x, prev_touch_y = None, None

            if flick_state != "NEUTRAL" and (now - flick_state_time) > 1.4:
                flick_state = "NEUTRAL"

            if flick_state == "NEUTRAL" and 148.0 <= joint_angle <= 172.0:
                if base_tip_offset_y is None:
                    base_tip_offset_y = vertical_reach
                else:
                    base_tip_offset_y = 0.97 * base_tip_offset_y + 0.03 * vertical_reach

            if base_tip_offset_y is None:
                base_tip_offset_y = vertical_reach

            reach_delta = vertical_reach - base_tip_offset_y

            if palm_speed < 0.035:
                if flick_state == "NEUTRAL":
                    if joint_angle < 136.0 or reach_delta < -0.14:
                        flick_state = "FLICKED_DOWN"
                        flick_state_time = now
                    elif reach_delta > 0.10:
                        flick_state = "FLICKED_UP"
                        flick_state_time = now

                elif flick_state == "FLICKED_DOWN":
                    if joint_angle >= 148.0 and reach_delta >= -0.07:
                        flick_state = "NEUTRAL"
                        if browser_open:
                            browser_scroll_idx += 1
                            last_scroll_dir = "DOWN"
                            scroll_feedback_until = now + 0.85
                        elif pdf_doc is not None and app_mode == 'READ':
                            scroll_pdf_by(SCROLL_STEP_PX)
                            last_scroll_dir = "DOWN"
                            scroll_feedback_until = now + 0.85

                elif flick_state == "FLICKED_UP":
                    if reach_delta <= 0.045:
                        flick_state = "NEUTRAL"
                        if browser_open:
                            browser_scroll_idx = max(0, browser_scroll_idx - 1)
                            last_scroll_dir = "UP"
                            scroll_feedback_until = now + 0.85
                        elif pdf_doc is not None and app_mode == 'READ':
                            scroll_pdf_by(-SCROLL_STEP_PX)
                            last_scroll_dir = "UP"
                            scroll_feedback_until = now + 0.85

            if browser_open:
                mode = f"FILE BROWSER [{flick_state}] - HOOK/LIFT INDEX + RETURN TO SCROLL"
                reset_stroke_history()
            elif app_mode == 'READ':
                if now < scroll_feedback_until:
                    mode = f"READ MODE: 1 SCROLL {last_scroll_dir}!"
                elif flick_state == "FLICKED_UP":
                    mode = "READ MODE: FLICKED UP -> RETURN TO NEUTRAL FOR 1 SCROLL UP"
                elif flick_state == "FLICKED_DOWN":
                    mode = "READ MODE: HOOKED DOWN -> RETURN TO NEUTRAL FOR 1 SCROLL DOWN"
                else:
                    mode = "READ MODE [READY] (Index Flick Up/Down | Mouse Drag/Wheel/Click)"
                if shape_start is not None:
                    commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                    shape_start = None
                reset_stroke_history()
            else:
                speed_tag = "FAST TRACK" if hand_speed_px > 20.0 else "PRECISION"
                mode = f"WRITE MODE ({current_tool} | {speed_tag})"
                if current_tool == 'FREE':
                    if prev_x is None:
                        save_undo_state(current_page)
                        prev_x, prev_y = smooth_x, smooth_y
                    elif mid_x is None:
                        mid_x, mid_y = smooth_x, smooth_y
                        cv2.line(canvas, (int(prev_x), int(prev_y)), (int(mid_x), int(mid_y)),
                                 current_color, 5, cv2.LINE_AA)
                    else:
                        draw_smooth_stroke(canvas, (prev_x, prev_y), (mid_x, mid_y),
                                           (smooth_x, smooth_y), current_color, 5)
                        prev_x, prev_y = mid_x, mid_y
                        mid_x, mid_y = smooth_x, smooth_y
                elif current_tool in ('LINE', 'RECT', 'CIRCLE'):
                    if shape_start is None:
                        save_undo_state(current_page)
                        shape_start = (smooth_x, smooth_y)
                    commit_shape(preview_layer, current_tool, shape_start, (smooth_x, smooth_y), current_color)

        # 3. TWO FINGERS UP -> Toolbar Selection & Horizontal Page Swipe
        elif two_fingers_up:
            mode = "AIR CURSOR (TOOLBAR / SWIPE PAGE)"
            palm_x_history.clear()
            base_tip_offset_y = None
            flick_state = "NEUTRAL"

            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None
            reset_stroke_history()

            if (now - last_ui_action_time) > 0.65:
                if handle_toolbar_click(smooth_x, smooth_y) or handle_pdf_side_controls(smooth_x, smooth_y):
                    last_ui_action_time = now

            if prev_touch_x is not None and pdf_doc is not None and not browser_open:
                dx = smooth_x - prev_touch_x
                if abs(dx) > 65 and (now - last_ui_action_time) > PAGE_TURN_COOLDOWN:
                    if dx < 0 and current_page < total_pages - 1:
                        change_pdf_page(1)
                        last_ui_action_time = now
                    elif dx > 0 and current_page > 0:
                        change_pdf_page(-1)
                        last_ui_action_time = now

            prev_touch_x, prev_touch_y = smooth_x, smooth_y

        # 4. OPEN HAND -> Palm Shake Eraser (in WRITE mode only)
        else:
            base_tip_offset_y = None
            flick_state = "NEUTRAL"
            if shape_start is not None:
                commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
                shape_start = None
            reset_stroke_history()
            prev_touch_x, prev_touch_y = None, None

            palm_cx = int(landmarks[9].x * w)
            palm_cy = int(landmarks[9].y * h)

            if app_mode == 'WRITE' and is_palm_shaking(landmarks[9].x, now):
                mode = "PALM SHAKE ERASER"
                cv2.circle(canvas, (palm_cx, palm_cy), 55, (0, 0, 0), -1)
                cv2.circle(preview_layer, (palm_cx, palm_cy), 55, (255, 255, 255), 2)
            else:
                mode = "HAND OPEN (SHAKE PALM TO ERASE IN WRITE MODE)"
    else:
        if shape_start is not None and smooth_x is not None:
            commit_shape(canvas, current_tool, shape_start, (smooth_x, smooth_y), current_color)
            shape_start = None
        reset_stroke_history()
        smooth_x, smooth_y = None, None
        prev_touch_x, prev_touch_y = None, None
        base_tip_offset_y = None
        flick_state = "NEUTRAL"
        prev_palm_pos = None
        palm_x_history.clear()

    # Compose Base Layer (PDF Viewport or Live Webcam)
    if pdf_doc is not None:
        base_display = compose_pdf_viewport()
        if show_camera_pip:
            pip_w, pip_h = 220, 124
            pip = cv2.resize(frame, (pip_w, pip_h))
            base_display[h - pip_h - 35:h - 35, w - pip_w - 15:w - 15] = pip
            cv2.rectangle(base_display, (w - pip_w - 15, h - pip_h - 35), (w - 15, h - 35), (255, 255, 255), 1)
    else:
        base_display = frame.copy()

    # Merge Ink + Shape Preview onto Base Layer
    combined_ink = cv2.add(page_canvases[current_page], preview_layer)
    gray = cv2.cvtColor(combined_ink, cv2.COLOR_BGR2GRAY)
    _, ink_mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    output = cv2.add(cv2.bitwise_and(base_display, base_display, mask=cv2.bitwise_not(ink_mask)), combined_ink)

    draw_toolbar(output)

    if browser_open:
        draw_file_browser(output, smooth_x, smooth_y, single_finger_active, now)

    # Render Hand Cursor Indicator
    if smooth_x is not None and smooth_y is not None:
        cx, cy = int(round(smooth_x)), int(round(smooth_y))
        if flick_state == "FLICKED_UP":
            cursor_col = (255, 180, 0)
        elif flick_state == "FLICKED_DOWN":
            cursor_col = (0, 140, 255)
        elif single_finger_active:
            cursor_col = (0, 255, 180) if app_mode == 'READ' else current_color
        else:
            cursor_col = (0, 255, 255)
        cv2.circle(output, (cx, cy), 9, cursor_col, -1)
        cv2.circle(output, (cx, cy), 11, (255, 255, 255), 2)
        if flick_state != "NEUTRAL":
            cv2.putText(output, flick_state, (cx + 15, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, cursor_col, 2)

    # Render Explicit Physical Mouse Crosshair Cursor
    if mouse_x is not None and mouse_y is not None:
        cv2.line(output, (mouse_x - 10, mouse_y), (mouse_x + 10, mouse_y), (255, 255, 255), 2)
        cv2.line(output, (mouse_x, mouse_y - 10), (mouse_x, mouse_y + 10), (255, 255, 255), 2)
        cv2.circle(output, (mouse_x, mouse_y), 5, (255, 0, 220), -1)

    footer = f"{mode} | Mouse: Click/Drag/Wheel | [M] Read/Write | [X] Close PDF | [ESC] Exit"
    cv2.putText(output, footer, (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1)

    cv2.imshow(WINDOW_NAME, output)
    # DIP Processing Preview
    if show_dip_preview:
        original_small = cv2.resize(original_image, (400, 225))
        gray_small = cv2.resize(gray_image, (400, 225))
        blur_small = cv2.resize(blurred_image, (400, 225))

        gray_small = cv2.cvtColor(gray_small, cv2.COLOR_GRAY2BGR)
        blur_small = cv2.cvtColor(blur_small, cv2.COLOR_GRAY2BGR)

        cv2.putText(original_small, "ORIGINAL", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(gray_small, "GRAYSCALE", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(blur_small, "GAUSSIAN BLUR", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        dip_preview = np.hstack((original_small, gray_small, blur_small))
        cv2.imshow("DIP Processing Stages", dip_preview)

    key = cv2.waitKey(1) & 0xFF
    # Check if DIP preview window was closed
    if show_dip_preview:
        if cv2.getWindowProperty(
            "DIP Processing Stages",
            cv2.WND_PROP_VISIBLE
        ) < 1:
            show_dip_preview = False

    # Press P to show/hide DIP preview        
    if key == ord('r'):
        show_dip_preview = not show_dip_preview
        if not show_dip_preview:
            cv2.destroyWindow("DIP Processing Stages")

    elif key == ord('u'):
        print("UNDO PRESSED")
        undo_action(current_page)

    elif key == ord('y'):
        print("REDO PRESSED")
        redo_action(current_page)

    elif key == 27:
        break

    elif key == ord('m'):
        app_mode = 'READ' if app_mode == 'WRITE' else 'WRITE'

    elif key == ord('x'):
        close_pdf_file()

    elif key == ord('c') and app_mode == 'WRITE':
        page_canvases[current_page] = np.zeros((h, w, 3), dtype=np.uint8)

    elif key == ord('v'):
        show_camera_pip = not show_camera_pip

    elif key == ord('o'):
        browser_open = not browser_open
        if browser_open:
            dir_items = refresh_directory(current_dir)

    elif key in (81, ord('a')):
        change_pdf_page(-1)

    elif key in (83, ord('d')):
        change_pdf_page(1)

cap.release()
cv2.destroyAllWindows()