"""EyeComm main app: ergonomic gaze/auto-scan navigation, 1-button auto-calibration, ML auto-eval & caregiver sync."""
import os
import statistics
import time
import cv2
import numpy as np

from speech_service import SpeechService
from board_config import CONFIG_PATH, load_pages
from caregiver_store import (
    log_patient_event,
    get_unnotified_patient_updates,
    mark_patient_update_notified,
)
from gaze_logger import EyeCommMLLogger

from step2_blinkdetector import BlinkDetector
from step3_calibratedgaze import (
    Calibrator, GazeFilter, Navigator, load_profile,
    make_mesh, open_camera, read_frame, read_key,
)

# ===================================
# SESSION METADATA (UPDATE PER USER)
# ===================================
PARTICIPANT_ID = os.getenv("EYECOMM_PARTICIPANT_ID", "UIA-S01").strip() or "UIA-S01"
COHORT = os.getenv("EYECOMM_COHORT", "HEALTHY_STUDENT").strip().upper() or "HEALTHY_STUDENT"
GLASSES = os.getenv("EYECOMM_GLASSES", "none").strip() or "none"
LIGHTING = os.getenv("EYECOMM_LIGHTING", "bright").strip() or "bright"

RESEARCH_LOG_INTERVAL_SECONDS = 0.10  # maximum 10 labelled samples per second
RESEARCH_SETTLE_SECONDS = 1.0
AUTO_SCAN_INTERVAL_SECONDS = 1.35     # seconds per button in hands-free Auto-Scan mode

BOARD_PAGES = load_pages()
CURRENT_PAGE_INDEX = 0
BOARD_ITEMS = BOARD_PAGES[CURRENT_PAGE_INDEX]["items"]
WORDS = tuple(item["label"] for item in BOARD_ITEMS) + ("PREVIOUS PAGE", "NEXT PAGE")
WINDOW = "EyeComm - Webcam Communication"
BG = (30, 24, 19)
WHITE = (245, 245, 245)
CYAN = (235, 205, 35)
GREEN = (110, 230, 100)
RED = (60, 75, 245)
AMBER = (50, 185, 255)

class ErgonomicGazeFilter(GazeFilter):
    """Balanced threshold (0.54) + center deadzone so resting gaze at CENTER never drifts LEFT/RIGHT."""

    def __init__(self, profile, activate_threshold=0.54, release_threshold=0.38, min_delta=0.018):
        super().__init__(profile)
        self.activate_threshold = activate_threshold
        self.release_threshold = release_threshold
        self.min_delta = min_delta

    def update(self, ratio):
        self.recent.append(ratio)
        median = statistics.median(self.recent)
        self.smooth = (
            median if self.smooth is None
            else 0.4 * median + 0.6 * self.smooth
        )
        c = self.profile["center"]
        delta = self.smooth - c

        # Deadzone: ignore tiny resting jitter when looking straight at CENTER
        if abs(delta) < self.min_delta:
            self.direction = "CENTER"
            return self.direction

        left_span = self.profile["left"] - c
        right_span = self.profile["right"] - c
        left_score = (delta / left_span) if abs(left_span) > 1e-6 else 0.0
        right_score = (delta / right_span) if abs(right_span) > 1e-6 else 0.0

        if self.direction == "LEFT" and left_score > self.release_threshold:
            return self.direction
        if self.direction == "RIGHT" and right_score > self.release_threshold:
            return self.direction

        if left_score >= self.activate_threshold:
            self.direction = "LEFT"
        elif right_score >= self.activate_threshold:
            self.direction = "RIGHT"
        else:
            self.direction = "CENTER"
        return self.direction


class ErgonomicNavigator(Navigator):
    """Hold-to-Scroll navigation: holding LEFT/RIGHT steps smoothly without forcing CENTER ping-pong."""

    def __init__(self, initial_delay=0.50, repeat_delay=0.72, center_rearm=0.20):
        self.initial_delay = initial_delay
        self.repeat_delay = repeat_delay
        self.center_rearm = center_rearm
        super().__init__()

    def reset(self):
        self.armed = True
        self.center_at = None
        self.side = None
        self.side_at = None
        self.scrolling = False

    def update(self, direction, now):
        if direction == "CENTER":
            if self.center_at is None:
                self.center_at = now
            if now - self.center_at >= self.center_rearm:
                self.armed = True
            self.side = None
            self.side_at = None
            self.scrolling = False
            return 0

        self.center_at = None
        if not self.armed:
            return 0

        if direction != self.side:
            self.side = direction
            self.side_at = now
            self.scrolling = False
            return 0

        if self.side_at is None:
            self.side_at = now
            return 0

        delay = self.repeat_delay if self.scrolling else self.initial_delay
        if now - self.side_at >= delay:
            self.side_at = now
            self.scrolling = True
            return -1 if direction == "LEFT" else 1
        return 0
        if self.side_at is None:
            self.side_at = now
            return 0

        delay = self.repeat_delay if self.scrolling else self.initial_delay
        if now - self.side_at >= delay:
            self.side_at = now
            self.scrolling = True
            return -1 if direction == "LEFT" else 1
        return 0


def refresh_current_page_globals():
    """Refresh active-page data and the labels used by gaze navigation."""
    global BOARD_ITEMS, WORDS
    BOARD_ITEMS = BOARD_PAGES[CURRENT_PAGE_INDEX]["items"]
    controls = []
    if CURRENT_PAGE_INDEX > 0:
        controls.append("PREVIOUS PAGE")
    if CURRENT_PAGE_INDEX < len(BOARD_PAGES) - 1:
        controls.append("NEXT PAGE")
    WORDS = tuple(item["label"] for item in BOARD_ITEMS) + tuple(controls)


def get_selectable_items():
    """Words followed by the page controls that are valid on the current page."""
    items = list(BOARD_ITEMS)
    if CURRENT_PAGE_INDEX > 0:
        items.append({
            "label": "PREVIOUS PAGE",
            "spoken_phrase": "",
            "category": "Page navigation",
            "action": "previous_page",
        })
    if CURRENT_PAGE_INDEX < len(BOARD_PAGES) - 1:
        items.append({
            "label": "NEXT PAGE",
            "spoken_phrase": "",
            "category": "Page navigation",
            "action": "next_page",
        })
    return items


def change_board_page(step, speech=None):
    """Change page while leaving all eye-detection and gaze algorithms untouched."""
    global CURRENT_PAGE_INDEX
    target = CURRENT_PAGE_INDEX + step
    if target < 0 or target >= len(BOARD_PAGES):
        return False
    CURRENT_PAGE_INDEX = target
    refresh_current_page_globals()
    if speech is not None:
        speech.speak(f"{BOARD_PAGES[CURRENT_PAGE_INDEX]['title']} page")
    return True


def put(img, txt, x, y, size=0.75, color=WHITE, thick=2):
    cv2.putText(
        img, str(txt), (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size, color, thick, cv2.LINE_AA
    )


def fit_text(text, max_pixels, scale):
    text = str(text)

    while len(text) > 4 and cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX,
            scale, 2)[0][0] > max_pixels:
        text = text[:-5].rstrip(".") + "..."

    return text


def draw_calibration(screen, calib, auto_calib=False):
    put(
        screen,
        "CALIBRATION - follow the highlighted dot",
        42, 215, 0.88
    )

    for label, x in (
        ("LEFT", 165),
        ("CENTER", 640),
        ("RIGHT", 1115)
    ):
        active = label == calib.label

        cv2.circle(
            screen, (x, 340), 27,
            CYAN if active else (92, 92, 92), -1
        )

        put(
            screen, label, x - 60, 404, 0.78,
            WHITE if active else (150, 150, 150)
        )

    if calib.started is not None:
        instruction = f"Recording {calib.label}... keep looking at the dot"
    elif auto_calib:
        instruction = f"Auto-Calibrate active: look at {calib.label}..."
    else:
        instruction = f"Look at {calib.label}; press SPACE once for Auto-Calibrate"

    put(screen, instruction, 42, 495, 0.85)

    if calib.error:
        put(
            screen,
            fit_text(calib.error, 1170, 0.65),
            42, 548, 0.65, (0, 170, 255)
        )


def draw_auto_eval(screen, target_label, frames_done, frames_total):
    put(
        screen,
        "AUTO ACCURACY TEST - Follow the RED dot (keep both eyes open)",
        42, 185, 0.85, CYAN, 2
    )

    for label, x in (
        ("LEFT", 165),
        ("CENTER", 640),
        ("RIGHT", 1115)
    ):
        active = label == target_label
        cv2.circle(
            screen, (x, 330), 34 if active else 24,
            RED if active else (80, 80, 80), -1
        )
        put(
            screen, label, x - 60, 405, 0.85,
            WHITE if active else (140, 140, 140), 2
        )

    bar_w = int(600 * (frames_done / max(1, frames_total)))
    cv2.rectangle(screen, (340, 455), (940, 483), (65, 65, 65), -1)
    cv2.rectangle(screen, (340, 455), (340 + bar_w, 483), GREEN, -1)

    put(
        screen,
        f"Recording {target_label}: {frames_done} / {frames_total} frames (~1 sec)",
        455, 520, 0.78, WHITE, 2
    )


def draw_board(screen, selected, tokens, auto_scan=False, scan_progress=0.0):
    cv2.rectangle(screen, (32, 92), (1248, 173), (45, 42, 37), -1)
    put(screen, "MESSAGE", 52, 120, 0.56, (155, 185, 202), 1)
    message = " ".join(tokens) if tokens else "No message yet"
    put(screen, fit_text(message, 1160, 0.95), 52, 156, 0.95)

    page = BOARD_PAGES[CURRENT_PAGE_INDEX]
    mode_tag = (
        "MODE: AUTO-SCAN (Eyes relaxed at CENTER)"
        if auto_scan
        else "MODE: ERGONOMIC GAZE (Wrap + Hold-to-Scroll)"
    )
    put(
        screen,
        f"{page['title'].upper()}  |  PAGE {CURRENT_PAGE_INDEX + 1} OF {len(BOARD_PAGES)}  |  {mode_tag}",
        42, 198, 0.54, AMBER if auto_scan else (155, 185, 202), 1
    )

    display_items = get_selectable_items()
    gap = 12
    left = 32
    available = 1216
    card_w = (available - 3 * gap) // 4

    for idx, item in enumerate(display_items):
        row, col = divmod(idx, 4)
        x1 = left + col * (card_w + gap)
        y1 = 211 + row * 137
        x2 = x1 + card_w
        y2 = y1 + 124
        active = idx == selected
        is_navigation = item["action"] in ("previous_page", "next_page")
        is_clear = item["action"] == "clear"

        if active:
            fill = (35, 110, 95) if auto_scan else (115, 85, 15)
        elif is_navigation:
            fill = (48, 66, 82)
        elif is_clear:
            fill = (75, 48, 48)
        else:
            fill = (57, 52, 46)

        border_color = GREEN if (active and auto_scan) else (
            CYAN if active else (
                (100, 145, 175) if is_navigation else (95, 90, 80)
            )
        )
        cv2.rectangle(screen, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(screen, (x1, y1), (x2, y2), border_color, 3)

        if active and auto_scan and scan_progress > 0.0:
            bar_w = int((card_w - 6) * min(1.0, max(0.0, scan_progress)))
            cv2.rectangle(screen, (x1 + 3, y2 - 8), (x1 + 3 + bar_w, y2 - 3), GREEN, -1)

        label = item["label"]
        scale = 0.82 if len(label) > 12 else 1.02
        label = fit_text(label, card_w - 24, scale)
        text_size = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
        )[0]
        put(
            screen, label,
            x1 + (card_w - text_size[0]) // 2,
            y1 + 69, scale, WHITE, 2
        )

        category = item["category"].upper()
        cat_size = cv2.getTextSize(
            category, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1
        )[0]
        put(
            screen, category,
            x1 + (card_w - cat_size[0]) // 2,
            y1 + 101, 0.43, (190, 190, 190), 1
        )


def draw_research_board(screen, research_target, research_capturing):
    """Display controlled LEFT/CENTER/RIGHT targets during manual data collection."""
    put(screen, "RESEARCH DATA COLLECTION", 42, 150, 0.95, CYAN, 2)
    put(
        screen,
        "Look at the highlighted target and keep your head/camera position steady.",
        42, 195, 0.62, WHITE, 1
    )

    target_positions = (("LEFT", 190), ("CENTER", 640), ("RIGHT", 1090))
    for label, x in target_positions:
        active = label == research_target
        color = CYAN if active else (90, 90, 90)
        cv2.circle(screen, (x, 355), 42 if active else 30, color, -1)
        cv2.circle(screen, (x, 355), 52, WHITE if active else (120, 120, 120), 2)
        put(screen, label, x - 62, 435, 0.75, WHITE if active else (155, 155, 155), 2)

    if research_target is None:
        message = "Choose a target: 1 = LEFT   2 = CENTER   3 = RIGHT"
    elif research_capturing:
        message = f"RECORDING {research_target} samples... press 0 to pause target"
    else:
        message = f"TARGET {research_target}: settling; keep looking at the highlighted circle"
    put(screen, fit_text(message, 1160, 0.70), 42, 500, 0.70, (255, 220, 125), 2)
    put(screen, "R: Exit research mode   0: Pause target   Q: Quit", 42, 535, 0.58, (190, 190, 190), 1)


def draw_screen(
    state, frame, sample, calib, selected,
    tokens, direction, notice, caregiver, emergency_confirmation,
    caregiver_update, research_mode=False, research_target=None,
    research_capturing=False, auto_eval_info=None, auto_calib=False,
    auto_scan=False, scan_progress=0.0
):
    screen = np.zeros((720, 1280, 3), dtype=np.uint8)
    screen[:] = BG

    put(screen, "EYECOMM", 32, 54, 1.1, CYAN, 3)
    put(screen, state.replace("_", " "), 270, 54, 0.75)

    put(
        screen, "A: Auto-Scan   K: Calibrate   T: Auto-Test   M: Cam   R: Research   Q: Quit",
        495, 52, 0.52, (190, 190, 190), 1
    )

    if state == "CALIBRATING":
        draw_calibration(screen, calib, auto_calib)

    elif state == "BLINK_TEST":
        put(
            screen, "BLINK VERIFICATION",
            125, 230, 1.3, CYAN, 3
        )

        put(
            screen,
            "Close BOTH eyes for 0.4-1.6 seconds, then reopen.",
            125, 320, 0.85
        )

        put(
            screen,
            "A successful intentional blink unlocks the board.",
            125, 385, 0.8
        )

    elif state == "COMM_BOARD" and auto_eval_info is not None:
        draw_auto_eval(screen, *auto_eval_info)

    elif state == "COMM_BOARD" and research_mode:
        draw_research_board(screen, research_target, research_capturing)

    else:
        draw_board(screen, selected, tokens, auto_scan=auto_scan, scan_progress=scan_progress)

    cv2.line(
        screen, (32, 560), (1248, 560),
        (70, 70, 70), 2
    )

    status = (
        f"ID: {PARTICIPANT_ID}  |  "
        f"Face: {'DETECTED' if sample else 'LOST'}  |  "
        f"Gaze: {direction}  |  "
        f"EAR: {sample['ear_left']:.2f}/{sample['ear_right']:.2f}"
        if sample
        else f"ID: {PARTICIPANT_ID}  |  TRACKING LOST - navigation and selection disabled"
    )

    put(
        screen,
        fit_text(status, 1130, 0.62),
        38, 605, 0.62,
        GREEN if sample else (50, 110, 245)
    )

    put(
        screen,
        fit_text(notice, 1160, 0.63),
        38, 645, 0.63,
        (255, 220, 125)
    )

    if caregiver_update:
        update_type = caregiver_update.get("type")
        banner_color = (
            (150, 95, 25) if update_type == "acknowledged"
            else (45, 125, 55)
        )
        cv2.rectangle(screen, (32, 510), (1248, 552), banner_color, -1)
        cv2.rectangle(screen, (32, 510), (1248, 552), WHITE, 1)
        put(
            screen,
            fit_text(caregiver_update.get("text", ""), 1180, 0.62),
            48, 538, 0.62, WHITE, 2
        )

    if emergency_confirmation:
        put(
            screen,
            fit_text("CONFIRM EMERGENCY: blink again to send alert", 950, 0.62),
            38, 493, 0.62, (40, 40, 255), 2
        )

    footer_hint = (
        "AUTO-SCAN ON: Relax eyes at CENTER, blink ~0.5s when highlighted | Press A for Gaze mode"
        if auto_scan
        else "Hold LEFT/RIGHT to scroll (wraps around) | Blink ~0.5s to select | Press A for Auto-Scan"
    )
    put(
        screen,
        footer_hint,
        38, 687, 0.54,
        (170, 170, 170), 1
    )

    if caregiver and frame is not None:
        thumb = cv2.resize(frame, (235, 132))
        screen[565:697, 1020:1255] = thumb

        cv2.rectangle(
            screen,
            (1020, 565), (1255, 697),
            CYAN, 2
        )

    return screen


def run_app(show_caregiver=False):
    global BOARD_PAGES, CURRENT_PAGE_INDEX, BOARD_ITEMS, WORDS
    BOARD_PAGES = load_pages()
    CURRENT_PAGE_INDEX = 0
    refresh_current_page_globals()

    profile = load_profile()

    state = "BLINK_TEST" if profile else "CALIBRATING"
    calibrator = Calibrator()

    blink = (
        BlinkDetector(
            profile["open_ear_left"],
            profile["open_ear_right"]
        )
        if profile else None
    )

    gaze = ErgonomicGazeFilter(profile) if profile else None
    nav = ErgonomicNavigator()

    selected = 0
    tokens = []
    direction = "CENTER"
    caregiver = show_caregiver

    # Auto-Scan state (press 'A' to toggle hands-free scanning so eyes can rest at CENTER)
    auto_scan = False
    last_scan_step = time.monotonic()

    research_mode = False
    research_target = None
    research_settle_until = 0.0
    last_research_log_at = 0.0

    notice = (
        "Saved profile loaded: close both eyes ~0.5s to unlock (or K to recalibrate)."
        if profile
        else "No valid profile: press SPACE once to auto-calibrate."
    )

    last_select = float("-inf")
    emergency_confirmation = None
    emergency_confirmation_deadline = 0.0
    emergency_confirmation_seconds = 8.0
    try:
        board_mtime = CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        board_mtime = None

    speech = SpeechService()

    ml_logger = EyeCommMLLogger(
        participant_id=PARTICIPANT_ID,
        cohort=COHORT,
        glasses=GLASSES,
        lighting=LIGHTING,
    )
    use_ml_model = ml_logger.model is not None

    # 1-button auto-calibration state (CENTER -> LEFT -> RIGHT)
    auto_calib = False
    auto_calib_wait_start = 0.0

    # 1-button automatic evaluation state (LEFT -> CENTER -> RIGHT, 30 frames each)
    AUTO_TARGETS = ["LEFT", "CENTER", "RIGHT"]
    FRAMES_PER_TARGET = 30
    auto_eval_active = False
    auto_stage = 0
    auto_frames_done = 0
    auto_stage_start = 0.0

    if speech.error:
        notice = f"Speech unavailable: {speech.error}"
    elif use_ml_model:
        notice += " [ML RandomForest active]"

    last_caregiver_update_poll = 0.0
    caregiver_update_banner = None
    caregiver_update_banner_deadline = 0.0
    caregiver_update_poll_seconds = 0.5

    try:
        cap = open_camera(0)
    except RuntimeError:
        cap = open_camera(1)
    mesh = make_mesh()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    warmup_misses = 0

    try:
        while True:
            frame_start = time.perf_counter()
            frame, sample = read_frame(cap, mesh)

            if frame is None:
                warmup_misses += 1
                if warmup_misses <= 15:
                    time.sleep(0.05)
                    continue
                notice = "Camera read failed."
                print(notice)
                break
            warmup_misses = 0

            now = time.monotonic()
            rule_direction_for_log = None
            research_valid_gaze_frame = False
            auto_eval_info = None
            scan_progress = 0.0

            # Poll caregiver acknowledgements / resolutions
            if now - last_caregiver_update_poll >= caregiver_update_poll_seconds:
                last_caregiver_update_poll = now
                try:
                    updates = get_unnotified_patient_updates(limit=10)
                    if updates:
                        update = updates[0]
                        label = update["label"]

                        if update["notification_type"] == "acknowledged":
                            patient_message = (
                                f"Your caregiver has received your {label} request."
                            )
                            update_type = "acknowledged"
                        else:
                            patient_message = (
                                f"Your caregiver has attended to your {label} request."
                            )
                            update_type = "resolved"

                        caregiver_update_banner = {
                            "type": update_type,
                            "text": patient_message,
                        }
                        caregiver_update_banner_deadline = now + 7.0

                        if not speech.speak(patient_message):
                            print(
                                "Caregiver response voice notification unavailable: "
                                + (speech.error or "speech service is not ready")
                            )

                        mark_patient_update_notified(
                            update["event_id"], update_type
                        )
                except Exception as exc:
                    print(f"Caregiver response polling failed: {exc}")

            if caregiver_update_banner and now > caregiver_update_banner_deadline:
                caregiver_update_banner = None

            if emergency_confirmation and now > emergency_confirmation_deadline:
                expired_label = emergency_confirmation["label"]
                emergency_confirmation = None
                notice = f"Emergency confirmation expired: {expired_label}. No alert was sent."

            # Reload caregiver-edited communication pages live
            try:
                current_board_mtime = CONFIG_PATH.stat().st_mtime_ns
                if current_board_mtime != board_mtime:
                    updated_pages = load_pages()
                    if updated_pages:
                        current_page_id = BOARD_PAGES[CURRENT_PAGE_INDEX]["id"]
                        BOARD_PAGES = updated_pages
                        matching_page = next(
                            (
                                index for index, page in enumerate(BOARD_PAGES)
                                if page["id"] == current_page_id
                            ),
                            None,
                        )
                        CURRENT_PAGE_INDEX = (
                            matching_page
                            if matching_page is not None
                            else min(CURRENT_PAGE_INDEX, len(BOARD_PAGES) - 1)
                        )
                        refresh_current_page_globals()
                        selected = min(selected, len(WORDS) - 1)
                        board_mtime = current_board_mtime
                        notice = "Caregiver updated the communication pages."
            except OSError:
                pass

            # ===================================
            # STATE 1: CALIBRATION (1-BUTTON AUTO)
            # ===================================

            if state == "CALIBRATING":
                if auto_calib and sample is not None:
                    if calibrator.started is None:
                        ready = (
                            sample["ratio"] is not None
                            and min(sample["ear_left"], sample["ear_right"]) >= 0.15
                        )
                        if ready and (now - auto_calib_wait_start) >= 1.20:
                            cmd_char = calibrator.TARGETS[calibrator.index][1]
                            calibrator.begin(ord(cmd_char), now, sample)
                            auto_calib_wait_start = now
                    else:
                        auto_calib_wait_start = now

                completed = calibrator.update(sample, now)

                if completed is not None:
                    profile = completed
                    gaze = ErgonomicGazeFilter(profile)
                    auto_calib = False

                    blink = BlinkDetector(
                        profile["open_ear_left"],
                        profile["open_ear_right"]
                    )

                    nav.reset()
                    state = "BLINK_TEST"

                    notice = (
                        "Calibration saved! "
                        "Close both eyes ~0.5s to unlock board."
                    )

            # ===================================
            # TRACKING LOST
            # ===================================

            elif sample is None:
                if blink:
                    blink.reset()
                if gaze:
                    gaze.reset()
                nav.reset()
                direction = "LOST"

            else:
                event = blink.update(sample, now)

                # ===================================
                # STATE 2: BLINK VERIFICATION
                # ===================================

                if state == "BLINK_TEST":
                    if event:
                        state = "COMM_BOARD"
                        last_select = now
                        last_scan_step = now

                        nav.reset()
                        gaze.reset()

                        notice = (
                            "Board unlocked! Hold LEFT/RIGHT to scroll, "
                            "or press A for hands-free Auto-Scan."
                        )

                # ===================================
                # STATE 3: COMMUNICATION BOARD
                # ===================================

                elif state == "COMM_BOARD":

                    # 1-button guided auto-logging (T key)
                    if auto_eval_active and sample["ratio"] is not None:
                        target_lbl = AUTO_TARGETS[auto_stage]
                        rule_dir = gaze.update(sample["ratio"])
                        ml_dir = ml_logger.predict(sample, profile)
                        direction = ml_dir if (use_ml_model and ml_dir is not None) else rule_dir

                        if (now - auto_stage_start) >= 0.70 and not blink.eyes_closed:
                            logged = ml_logger.log_frame(
                                sample, target_lbl, rule_dir, frame_start, profile
                            )
                            if logged is not False:
                                auto_frames_done += 1

                        auto_eval_info = (target_lbl, auto_frames_done, FRAMES_PER_TARGET)

                        if auto_frames_done >= FRAMES_PER_TARGET:
                            auto_stage += 1
                            auto_frames_done = 0
                            auto_stage_start = now

                            if auto_stage >= len(AUTO_TARGETS):
                                auto_eval_active = False
                                auto_eval_info = None
                                nav.reset()
                                gaze.reset()
                                notice = f"Done! 90 frames logged for {PARTICIPANT_ID}."
                            else:
                                notice = f"Now look at {AUTO_TARGETS[auto_stage]}..."

                    # Optional manual research mode (R key)
                    elif research_mode:
                        if blink.eyes_closed or event:
                            nav.reset()
                            gaze.reset()
                            direction = "BLINK" if blink.eyes_closed else "CENTER"
                        elif sample["ratio"] is None:
                            gaze.reset()
                            nav.reset()
                            direction = "GAZE LOST"
                        else:
                            direction = gaze.update(sample["ratio"])
                            rule_direction_for_log = direction
                            research_valid_gaze_frame = direction in ("LEFT", "CENTER", "RIGHT")

                    # Normal multi-page patient communication board
                    elif blink.eyes_closed:
                        # Pause scanning/scrolling immediately while eyes are closing to click
                        nav.reset()
                        gaze.reset()
                        direction = "BLINK"

                    elif event:
                        nav.reset()
                        gaze.reset()
                        direction = "CENTER"
                        last_scan_step = now

                        if now - last_select >= 0.70:
                            selected_item = get_selectable_items()[selected]

                            if selected_item["action"] == "previous_page":
                                emergency_confirmation = None
                                if change_board_page(-1, speech):
                                    notice = f"Opened page: {BOARD_PAGES[CURRENT_PAGE_INDEX]['title']}"
                                    selected = 0
                                nav.reset()
                                gaze.reset()
                                direction = "CENTER"

                            elif selected_item["action"] == "next_page":
                                emergency_confirmation = None
                                if change_board_page(1, speech):
                                    notice = f"Opened page: {BOARD_PAGES[CURRENT_PAGE_INDEX]['title']}"
                                    selected = 0
                                nav.reset()
                                gaze.reset()
                                direction = "CENTER"

                            else:
                                item = selected_item
                                word = item["label"]

                                if item["action"] == "clear":
                                    tokens.clear()
                                    emergency_confirmation = None
                                    notice = "Message cleared."
                                else:
                                    phrase = item["spoken_phrase"]
                                    is_emergency = (
                                        word == "HELP"
                                        or item.get("category", "").strip().lower() == "emergency"
                                    )

                                    if is_emergency:
                                        if (
                                            emergency_confirmation
                                            and emergency_confirmation["label"] == word
                                            and now <= emergency_confirmation_deadline
                                        ):
                                            tokens.append(word)
                                            queued = speech.speak(phrase)
                                            try:
                                                log_patient_event(
                                                    label=word,
                                                    spoken_phrase=phrase,
                                                    emergency=True,
                                                )
                                                notice = f"CONFIRMED: emergency alert sent for {word}."
                                            except Exception as exc:
                                                notice = f"Emergency logging failed: {exc}"
                                                print(notice)
                                            if not queued:
                                                notice += " Speech unavailable."
                                            emergency_confirmation = None
                                        else:
                                            emergency_confirmation = {
                                                "label": word,
                                                "spoken_phrase": phrase,
                                            }
                                            emergency_confirmation_deadline = (
                                                now + emergency_confirmation_seconds
                                            )
                                            notice = (
                                                f"Confirm {word}: blink again within "
                                                f"{int(emergency_confirmation_seconds)} seconds to alert caregiver."
                                            )
                                    else:
                                        emergency_confirmation = None
                                        tokens.append(word)
                                        queued = speech.speak(phrase)
                                        try:
                                            log_patient_event(
                                                label=word,
                                                spoken_phrase=phrase,
                                                emergency=False,
                                            )
                                        except Exception as exc:
                                            print(f"Caregiver event logging failed: {exc}")

                                        if queued:
                                            notice = f"Selected; speaking: {word}"
                                        else:
                                            notice = (
                                                "Speech failed: "
                                                + (speech.error or "speech engine is not ready")
                                            )
                                            print(notice)

                            last_select = now

                    elif auto_scan:
                        # Hands-free Auto-Scan: eyes rest at CENTER; highlight steps automatically
                        direction = "AUTO-SCAN"
                        elapsed_scan = now - last_scan_step
                        scan_progress = elapsed_scan / AUTO_SCAN_INTERVAL_SECONDS
                        if elapsed_scan >= AUTO_SCAN_INTERVAL_SECONDS:
                            selected = (selected + 1) % len(WORDS)
                            last_scan_step = now
                            scan_progress = 0.0
                            notice = f"Auto-Scan: {WORDS[selected]} (blink to select)"

                    elif sample["ratio"] is None:
                        gaze.reset()
                        nav.reset()
                        direction = "GAZE LOST"

                    else:
                        rule_dir = gaze.update(sample["ratio"])
                        ml_dir = ml_logger.predict(sample, profile)
                        direction = ml_dir if (use_ml_model and ml_dir is not None) else rule_dir

                        step = nav.update(direction, now)

                        if step:
                            selected = (selected + step) % len(WORDS)
                            notice = f"Highlighted: {WORDS[selected]}"

            # Manual research-mode frame logging (when R mode is active)
            if (
                research_mode
                and research_target is not None
                and research_valid_gaze_frame
                and now >= research_settle_until
                and now - last_research_log_at >= RESEARCH_LOG_INTERVAL_SECONDS
            ):
                try:
                    logged = ml_logger.log_frame(
                        sample=sample,
                        target_direction=research_target,
                        rule_direction=rule_direction_for_log,
                        frame_start=frame_start,
                        profile=profile,
                    )
                    if logged is not False:
                        last_research_log_at = now
                except Exception as exc:
                    notice = f"Research logging stopped: {exc}"
                    print(notice)
                    research_mode = False
                    research_target = None

            # ===================================
            # DRAW USER INTERFACE
            # ===================================

            screen = draw_screen(
                state, frame, sample, calibrator,
                selected, tokens, direction,
                notice, caregiver, emergency_confirmation,
                caregiver_update_banner,
                research_mode=research_mode,
                research_target=research_target,
                research_capturing=(research_target is not None and now >= research_settle_until),
                auto_eval_info=auto_eval_info,
                auto_calib=auto_calib,
                auto_scan=auto_scan,
                scan_progress=scan_progress,
            )

            cv2.imshow(WINDOW, screen)

            key = read_key()

            if key in (ord("q"), 27):
                break

            if key == ord("m"):
                caregiver = not caregiver

            elif key == ord("a") and state == "COMM_BOARD" and not auto_eval_active and not research_mode:
                auto_scan = not auto_scan
                last_scan_step = now
                nav.reset()
                gaze.reset()
                notice = (
                    "Auto-Scan ON: relax eyes at CENTER and blink when your word highlights."
                    if auto_scan
                    else "Auto-Scan OFF: ergonomic gaze navigation restored."
                )

            elif key == ord("r") and state == "COMM_BOARD" and not auto_eval_active:
                auto_scan = False
                if research_mode:
                    research_mode = False
                    research_target = None
                    notice = "Research mode OFF. Patient communication restored."
                else:
                    research_mode = True
                    research_target = None
                    notice = (
                        f"Research mode ON ({PARTICIPANT_ID}). "
                        "Press 1 LEFT, 2 CENTER, 3 RIGHT; 0 pauses target."
                    )

            elif key == ord("k"):
                research_mode = False
                research_target = None
                auto_eval_active = False
                auto_calib = False
                auto_scan = False
                state = "CALIBRATING"
                calibrator = Calibrator()

                blink = None
                gaze = None

                nav.reset()
                selected = 0

                notice = "Press SPACE once to auto-calibrate CENTER -> LEFT -> RIGHT."

            elif state == "CALIBRATING":
                if key == ord(" "):
                    auto_calib = True
                    auto_calib_wait_start = now - 1.20
                    notice = "Auto-Calibrating CENTER -> LEFT -> RIGHT..."
                else:
                    calibrator.begin(key, now, sample)

            elif state == "COMM_BOARD":

                if research_mode:
                    if key == ord("1"):
                        research_target = "LEFT"
                        research_settle_until = now + RESEARCH_SETTLE_SECONDS
                        notice = "Research target LEFT. Participant: look at the left circle."
                    elif key == ord("2"):
                        research_target = "CENTER"
                        research_settle_until = now + RESEARCH_SETTLE_SECONDS
                        notice = "Research target CENTER. Participant: look at the centre circle."
                    elif key == ord("3"):
                        research_target = "RIGHT"
                        research_settle_until = now + RESEARCH_SETTLE_SECONDS
                        notice = "Research target RIGHT. Participant: look at the right circle."
                    elif key == ord("0"):
                        research_target = None
                        notice = "Research target paused. No samples are being recorded."

                elif key == ord("t") and not auto_eval_active:
                    auto_scan = False
                    auto_eval_active = True
                    auto_stage = 0
                    auto_frames_done = 0
                    auto_stage_start = now
                    notice = "Auto-Test started! Follow the RED dot: LEFT -> CENTER -> RIGHT"

                elif key == ord("u") and tokens:
                    tokens.pop()
                    emergency_confirmation = None
                    notice = "Last word removed."

                elif key == ord("x"):
                    tokens.clear()
                    emergency_confirmation = None
                    notice = "Message cleared."

                elif key == ord("s"):
                    selected_phrases = [
                        item["spoken_phrase"]
                        for token in tokens
                        for item in BOARD_ITEMS
                        if item["label"] == token and item["action"] == "speak"
                    ]
                    message = " ".join(selected_phrases).strip()
                    if message:
                        if speech.speak(message):
                            notice = "Complete message queued for speech."
                        else:
                            notice = (
                                "Speech failed: "
                                + (speech.error or "speech engine is not ready")
                            )
                            print(notice)
                    else:
                        notice = "No message to speak."

                    blink.reset()
                    gaze.reset()
                    nav.reset()

                elif key == ord("g"):
                    if ml_logger.model is not None:
                        use_ml_model = not use_ml_model
                        notice = f"Switched to {'ML RandomForest' if use_ml_model else 'Rule GazeFilter'}"
                    else:
                        notice = "Train models/als_gaze_rf.joblib first."

    finally:
        speech.close()
        ml_logger.close()
        cap.release()
        mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app(show_caregiver=True)