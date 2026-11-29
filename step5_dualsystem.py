
"""EyeComm main app: calibration, blink verification and communication board."""
import os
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

from step2_blinkdetector import BlinkDetector
from step3_calibratedgaze import (
    Calibrator, GazeFilter, Navigator, load_profile,
    make_mesh, open_camera, read_frame, read_key,
)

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

# Research-mode metadata is supplied through PowerShell environment variables.
# Use pseudonymous participant IDs; do not enter patient names or other direct identifiers.
RESEARCH_PARTICIPANT_ID = os.getenv("EYECOMM_PARTICIPANT_ID", "").strip()
RESEARCH_COHORT = os.getenv("EYECOMM_COHORT", "ALS_PATIENT").strip().upper()
RESEARCH_GLASSES = os.getenv("EYECOMM_GLASSES", "unknown").strip()
RESEARCH_LIGHTING = os.getenv("EYECOMM_LIGHTING", "unknown").strip()
RESEARCH_LOG_INTERVAL_SECONDS = 0.10  # maximum 10 labelled samples per second
RESEARCH_SETTLE_SECONDS = 1.0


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
        "AUTO ACCURACY TEST - Look at the RED dot (keep eyes open)",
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

    put(
        screen,
        f"Recording {target_label}: {frames_done} / {frames_total} frames (~1 sec)",
        42, 495, 0.85, GREEN, 2
    )


def draw_board(screen, selected, tokens):
    cv2.rectangle(screen, (32, 92), (1248, 173), (45, 42, 37), -1)
    put(screen, "MESSAGE", 52, 120, 0.56, (155, 185, 202), 1)
    message = " ".join(tokens) if tokens else "No message yet"
    put(screen, fit_text(message, 1160, 0.95), 52, 156, 0.95)

    page = BOARD_PAGES[CURRENT_PAGE_INDEX]
    put(
        screen,
        f"{page['title'].upper()}  |  PAGE {CURRENT_PAGE_INDEX + 1} OF {len(BOARD_PAGES)}",
        42, 198, 0.58, (155, 185, 202), 1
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
            fill = (115, 85, 15)
        elif is_navigation:
            fill = (48, 66, 82)
        elif is_clear:
            fill = (75, 48, 48)
        else:
            fill = (57, 52, 46)

        border_color = CYAN if active else (
            (100, 145, 175) if is_navigation else (95, 90, 80)
        )
        cv2.rectangle(screen, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(screen, (x1, y1), (x2, y2), border_color, 3)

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
    """Display controlled LEFT/CENTER/RIGHT targets during data collection."""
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
    caregiver_update, research_mode=False, research_target=None, research_capturing=False
    tokens, direction, notice, caregiver,
    auto_eval_info=None, auto_calib=False
):
    screen = np.zeros((720, 1280, 3), dtype=np.uint8)
    screen[:] = BG

    put(screen, "EYECOMM", 32, 54, 1.1, CYAN, 3)
    put(screen, state.replace("_", " "), 270, 54, 0.75)

    put(
        screen, "Q: Quit   K: Calibrate   M: Caregiver   R: Research",
        715, 52, 0.55, (190, 190, 190), 1
        screen, "Q: Quit   K: Calibrate   T: Auto-Test (4.5s)   M: Caregiver",
        560, 52, 0.55, (190, 190, 190), 1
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

    elif state == "COMM_BOARD" and research_mode:
        draw_research_board(screen, research_target, research_capturing)
    elif auto_eval_info is not None:
        draw_auto_eval(screen, *auto_eval_info)

    else:
        draw_board(screen, selected, tokens)

    cv2.line(
        screen, (32, 560), (1248, 560),
        (70, 70, 70), 2
    )

    status = (
        f"Face: {'DETECTED' if sample else 'LOST'}  |  "
        f"Gaze: {direction}  |  "
        f"EAR: {sample['ear_left']:.2f}/{sample['ear_right']:.2f}"
        if sample
        else "TRACKING LOST - navigation and selection disabled"
    )

    put(
        screen,
        fit_text(status, 1130, 0.64),
        38, 605, 0.64,
        GREEN if sample else (50, 110, 245)
    )

    put(
        screen,
        fit_text(notice, 1160, 0.63),
        38, 645, 0.63,
        (255, 220, 125)
    )

    # Separate patient-facing banner for caregiver responses.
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

    put(
        screen,
        "Center to re-arm | Look LEFT/RIGHT to move | Hold blink to select | T: Auto-Log 90 frames",
        38, 687, 0.55,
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

    gaze = GazeFilter(profile) if profile else None
    nav = Navigator()

    selected = 0
    tokens = []
    direction = "CENTER"
    caregiver = show_caregiver

    # Research mode is OFF by default and never changes the normal patient workflow.
    research_mode = False
    research_target = None
    research_settle_until = 0.0
    last_research_log_at = 0.0
    research_logger = None

    notice = (
        "Saved profile loaded: verify deliberate blink."
        if profile
        else "No valid profile: press SPACE to auto-calibrate."
    )

    last_select = float("-inf")
    emergency_confirmation = None
    emergency_confirmation_deadline = 0.0
    emergency_confirmation_seconds = 8.0
    try:
        board_mtime = CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        board_mtime = None

    # Phase 1: initialise one background speech service.
    # Speech runs outside the camera loop so eye tracking stays responsive.
    speech = SpeechService()

    ml_logger = EyeCommMLLogger(
        participant_id=PARTICIPANT_ID,
        cohort=COHORT,
        glasses=GLASSES,
        lighting=LIGHTING,
    )
    use_ml_model = ml_logger.model is not None

    # One-button auto-calibration state
    auto_calib = False
    auto_calib_wait_start = 0.0

    # One-button automatic evaluation state (LEFT -> CENTER -> RIGHT, 30 frames each)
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

    # Poll the shared database for caregiver status changes.
    last_caregiver_update_poll = 0.0
    caregiver_update_banner = None
    caregiver_update_banner_deadline = 0.0
    caregiver_update_poll_seconds = 0.5

    cap = open_camera()
    mesh = make_mesh()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    try:
        while True:
            frame_start = time.perf_counter()
            frame, sample = read_frame(cap, mesh)

            if frame is None:
                notice = "Camera read failed."
                print(notice)
                break

            now = time.monotonic()
            rule_direction_for_log = None
            research_valid_gaze_frame = False

            # Notify the patient when the caregiver acknowledges or resolves an alert.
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

                        # Attempt one voice announcement for this status change.
                        if not speech.speak(patient_message):
                            print(
                                "Caregiver response voice notification unavailable: "
                                + (speech.error or "speech service is not ready")
                            )

                        # Store delivery marker so this update is not repeated on every poll.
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
            # Reload caregiver-edited communication words without restarting.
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

            auto_eval_info = None

            # ===================================
            # STATE 1: CALIBRATION (1-BUTTON AUTO)
            # ===================================

            if state == "CALIBRATING":
                if auto_calib and sample is not None:
                    if calibrator.started is None:
                        if (now - auto_calib_wait_start) >= 1.20:
                            cmd_char = calibrator.TARGETS[calibrator.index][1]
                            calibrator.begin(ord(cmd_char), now, sample)
                            auto_calib_wait_start = now
                    else:
                        auto_calib_wait_start = now

                completed = calibrator.update(sample, now)

                if completed is not None:
                    profile = completed
                    gaze = GazeFilter(profile)
                    auto_calib = False

                    blink = BlinkDetector(
                        profile["open_ear_left"],
                        profile["open_ear_right"]
                    )

                    nav.reset()
                    state = "BLINK_TEST"

                    notice = (
                        "Calibration saved! "
                        "Close both eyes ~1s to verify blink."
                    )

            # ===================================
            # TRACKING LOST
            # ===================================

            elif sample is None:
                blink.reset()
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

                        nav.reset()
                        gaze.reset()

                        notice = (
                            "Blink verified! Press T once for 4.5s auto-test, "
                            "or look left/right to use board."
                        )

                # ===================================
                # STATE 3: COMMUNICATION BOARD
                # ===================================

                elif state == "COMM_BOARD":

                    if research_mode:
                        # Research mode records gaze only. It deliberately disables
                        # patient word selection/page navigation while a trial is active.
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
                    # Guided 1-button auto logging sequence
                    if auto_eval_active and sample["ratio"] is not None:
                        target_lbl = AUTO_TARGETS[auto_stage]
                        rule_dir = gaze.update(sample["ratio"])
                        ml_dir = ml_logger.predict(sample, profile)
                        direction = ml_dir if (use_ml_model and ml_dir is not None) else rule_dir

                        # Give user 0.6s eye-shift buffer before logging 30 frames
                        if (now - auto_stage_start) >= 0.60 and not blink.eyes_closed:
                            ml_logger.log_frame(sample, target_lbl, rule_dir, frame_start, profile)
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

                    elif blink.eyes_closed:
                        nav.reset()
                        gaze.reset()
                        direction = "BLINK"

                    elif event:
                        nav.reset()
                        gaze.reset()
                        direction = "CENTER"

                        if now - last_select >= 0.70:
                            item = BOARD_ITEMS[selected]
                            word = item["label"]

                    else:
                        if blink.eyes_closed:
                            nav.reset()
                            gaze.reset()
                            direction = "BLINK"

                        elif event:
                            nav.reset()
                            gaze.reset()
                            direction = "CENTER"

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

                                queued = speech.speak(item["spoken_phrase"])
                                if queued:
                                    notice = f"Selected; speaking: {word}"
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
                                            # Require a second deliberate selection of the same
                                            # emergency button before sending the caregiver alert.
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

                        elif sample["ratio"] is None:
                            gaze.reset()
                            nav.reset()
                            direction = "GAZE LOST"

                        else:
                            direction = gaze.update(sample["ratio"])
                            step = nav.update(direction, now)

                            if step:
                                selected = max(
                                    0,
                                    min(
                                        len(WORDS) - 1,
                                        selected + step
                                    )
                    else:
                        rule_dir = gaze.update(sample["ratio"])
                        ml_dir = ml_logger.predict(sample, profile)
                        direction = ml_dir if (use_ml_model and ml_dir is not None) else rule_dir

                        step = nav.update(direction, now)

                        if step:
                            selected = max(
                                0,
                                min(
                                    len(WORDS) - 1,
                                    selected + step
                                )

                                notice = f"Highlighted: {WORDS[selected]}"

            # Log only labelled, valid gaze frames during an explicitly enabled research trial.
            # The target label is selected by the researcher, not inferred from the classifier.
            if (
                research_mode
                and research_logger is not None
                and research_target is not None
                and research_valid_gaze_frame
                and now >= research_settle_until
                and now - last_research_log_at >= RESEARCH_LOG_INTERVAL_SECONDS
            ):
                try:
                    logged = research_logger.log_frame(
                        sample=sample,
                        target_direction=research_target,
                        rule_direction=rule_direction_for_log,
                        frame_start=frame_start,
                        profile=profile,
                    )
                    if logged:
                        last_research_log_at = now
                except Exception as exc:
                    notice = f"Research logging stopped: {exc}"
                    print(notice)
                    research_logger.close()
                    research_logger = None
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
                research_capturing=(research_target is not None and now >= research_settle_until)
                notice, caregiver, auto_eval_info, auto_calib
            )

            cv2.imshow(WINDOW, screen)

            key = read_key()

            if key in (ord("q"), 27):
                break

            if key == ord("m"):
                caregiver = not caregiver

            # Toggle controlled research data-collection mode (communication selection pauses).
            elif key == ord("r") and state == "COMM_BOARD":
                if research_mode:
                    research_mode = False
                    research_target = None
                    if research_logger is not None:
                        research_logger.close()
                        research_logger = None
                    notice = "Research mode OFF. Patient communication restored."
                else:
                    try:
                        if not RESEARCH_PARTICIPANT_ID:
                            raise ValueError(
                                "Set EYECOMM_PARTICIPANT_ID before enabling research mode. "
                                "Use a pseudonymous participant ID."
                            )
                        from gaze_logger import EyeCommMLLogger

                        research_logger = EyeCommMLLogger(
                            participant_id=RESEARCH_PARTICIPANT_ID,
                            cohort=RESEARCH_COHORT,
                            glasses=RESEARCH_GLASSES,
                            lighting=RESEARCH_LIGHTING,
                        )
                        research_mode = True
                        research_target = None
                        if research_logger.model_warning:
                            print("[EyeComm ML] " + research_logger.model_warning)
                        notice = (
                            f"Research mode ON ({RESEARCH_COHORT}). "
                            "Press 1 LEFT, 2 CENTER, 3 RIGHT; 0 pauses target."
                        )
                    except Exception as exc:
                        research_mode = False
                        research_target = None
                        research_logger = None
                        notice = f"Could not start research mode: {exc}"
                        print(notice)

            # Recalibrate
            elif key == ord("k"):
                if research_logger is not None:
                    research_logger.close()
                    research_logger = None
                research_mode = False
                research_target = None
                state = "CALIBRATING"
                calibrator = Calibrator()
                auto_calib = False
                auto_eval_active = False

                blink = None
                gaze = None

                nav.reset()
                selected = 0

                notice = "Press SPACE once to auto-calibrate LEFT -> CENTER -> RIGHT."

            elif state == "CALIBRATING":
                if key == ord(" "):
                    auto_calib = True
                    auto_calib_wait_start = now - 1.20
                    notice = "Auto-Calibrating LEFT -> CENTER -> RIGHT..."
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

                else:
                    if key == ord("u") and tokens:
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
                if key == ord("t") and not auto_eval_active:
                    auto_eval_active = True
                    auto_stage = 0
                    auto_frames_done = 0
                    auto_stage_start = now
                    notice = "Auto-Test started! Follow the RED dot: LEFT -> CENTER -> RIGHT"

                elif key == ord("u") and tokens:
                    tokens.pop()
                    notice = "Last word removed."

                elif key == ord("x"):
                    tokens.clear()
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
                            notice = "No message to speak."

                        # Reset tracking state after speech.
                        blink.reset()
                        gaze.reset()
                        nav.reset()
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
        # Close the optional research CSV writer and speech worker cleanly.
        if research_logger is not None:
            research_logger.close()
        speech.close()
        ml_logger.close()
        cap.release()
        mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app(show_caregiver=True)