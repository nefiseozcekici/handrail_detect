"""
pipeline.py
-----------
Tum bilesenleri (kamera -> tespit -> karar -> gorsellestirme -> log)
tek bir akista birbirine baglayan orkestrasyon katmani.

Bu sinif "ince" tutulmustur (thin orchestrator): is mantiginin
kendisi burada YAZILMAZ, sadece dogru siraylayla ilgili modullere
delege edilir. Bu, her bilesenin bagimsiz test edilebilmesini ve
ileride (ornegin coklu kamera icin) pipeline'in kolayca coklanabilmesini
saglar.
"""

import time
from typing import Optional

import cv2

from src.core.video_stream import VideoStream
from src.detection.hand_refiner import HandRefiner
from src.detection.pose_detector import PoseDetector
from src.detection.railing_detector import RailingDetector
from src.logic.grip_analyzer import GripAnalyzer
from src.logic.state_tracker import GripStateTracker
from src.logic.lean_analyzer import LeanAnalyzer
from src.logic.duration_tracker import DurationTracker
from src.utils.config_loader import ConfigLoader
from src.utils.logger import ViolationLogger, setup_logger
from src.visualization import overlay


class StairSafetyPipeline:
    """Tek bir kamera kaynagi icin uctan uca isleme hatti."""

    def __init__(self, config: ConfigLoader):
        self._config = config
        self._logger = setup_logger("stair_safety", config.get("logging", "log_dir", default="data/logs"))

        self._camera_id = config.get("camera", "camera_id", default="cam_01")

        self._railing_detector = RailingDetector(
            model_path=config.get("models", "railing_model_path"),
            confidence_threshold=config.get("models", "railing_conf_threshold", default=0.45),
        )
        self._pose_detector = PoseDetector(
            model_path=config.get("models", "pose_model_path"),
            confidence_threshold=config.get("models", "pose_conf_threshold", default=0.5),
            tracker_config=config.get("tracking", "tracker", default="bytetrack.yaml"),
            min_body_scale_px=config.get("grip_logic", "min_body_scale_px", default=30.0),
        )

        refiner_enabled = config.get("hand_refinement", "enabled", default=True)
        hand_refiner = (
            HandRefiner(roi_margin_px=config.get("hand_refinement", "roi_margin_px", default=60))
            if refiner_enabled
            else None
        )

        self._grip_analyzer = GripAnalyzer(
            base_distance_threshold_ratio=config.get("grip_logic", "base_distance_threshold_ratio", default=0.6),
            ambiguous_zone_ratio_low=config.get("hand_refinement", "ambiguous_zone_ratio_low", default=0.8),
            ambiguous_zone_ratio_high=config.get("hand_refinement", "ambiguous_zone_ratio_high", default=1.3),
            hand_refiner=hand_refiner,
            refiner_enabled=refiner_enabled,
            railing_grip_zone_top_ratio=config.get("grip_logic", "railing_grip_zone_top_ratio", default=1.0),
        )

        self._state_tracker = GripStateTracker(
            confirm_frames_to_grip=config.get("grip_logic", "confirm_frames_to_grip", default=4),
            confirm_frames_to_release=config.get("grip_logic", "confirm_frames_to_release", default=6),
            track_timeout_seconds=config.get("grip_logic", "track_timeout_seconds", default=3.0),
        )

        self._lean_analyzer = LeanAnalyzer(
            distance_threshold_ratio=config.get("lean_logic", "distance_threshold_ratio", default=0.5),
        )
        self._lean_warning_duration = config.get("lean_logic", "warning_duration_seconds", default=3.0)
        self._lean_duration_tracker = DurationTracker(
            warning_duration_seconds=self._lean_warning_duration,
            track_timeout_seconds=config.get("lean_logic", "track_timeout_seconds", default=3.0),
            grace_period_seconds=config.get("lean_logic", "grace_period_seconds", default=0.6),
        )

        self._violation_logger: Optional[ViolationLogger] = None
        if config.get("logging", "log_violations", default=True):
            self._violation_logger = ViolationLogger(
                config.get("logging", "violation_log_file", default="data/logs/violations.csv")
            )
        self._min_violation_duration = config.get("logging", "min_violation_duration_seconds", default=1.5)
        self._logged_violation_tracks = set()  # ayni ihlali tekrar tekrar loglamamak icin

        self._draw_skeleton = config.get("visualization", "draw_skeleton", default=True)
        self._draw_railing_box = config.get("visualization", "draw_railing_box", default=True)
        self._show_fps = config.get("visualization", "show_fps", default=True)
        self._window_name = config.get("visualization", "window_name", default="Merdiven Guvenligi")
        self._grip_zone_top_ratio = config.get("grip_logic", "railing_grip_zone_top_ratio", default=1.0)

    def run(self) -> None:
        cam_cfg = self._config.get("camera")
        self._logger.info(f"Kamera baslatiliyor: {cam_cfg}")

        with VideoStream(
            source=cam_cfg["source"], width=cam_cfg["width"], height=cam_cfg["height"],
            fps_target=cam_cfg.get("fps_target", 30),
        ) as stream:
            prev_time = time.time()
            try:
                while True:
                    frame = stream.read()
                    if frame is None:
                        continue

                    self._process_frame(frame)

                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    if self._show_fps:
                        overlay.draw_fps(frame, fps)

                    cv2.imshow(self._window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._logger.info("Kullanici cikis istedi ('q').")
                        break
            finally:
                cv2.destroyAllWindows()

    def _process_frame(self, frame) -> None:
        railings = self._railing_detector.detect(frame)
        people = self._pose_detector.detect_and_track(frame)

        if self._draw_railing_box:
            overlay.draw_railings(frame, railings, self._grip_zone_top_ratio)

        raw_results = self._grip_analyzer.analyze_frame(people, railings, frame)

        statuses = []
        for raw in raw_results:
            stable = self._state_tracker.update(raw.track_id, raw.is_gripping_raw)
            statuses.append(stable)
            self._maybe_log_violation(stable)

        self._state_tracker.cleanup_stale_tracks()

        # Yaslanma degerlendirmesi: her kisi icin, tirabzan bulundugu
        # surece (grip'ten bagimsiz olarak, railings bossa da bu kisim
        # calisir cunku govde tirabzana yakinlik yalnizca railings varsa
        # anlamli oldugundan LeanAnalyzer zaten bossa False doner).
        lean_statuses = []
        for person in people:
            is_leaning = self._lean_analyzer.is_leaning(person, railings)
            lean_status = self._lean_duration_tracker.update(person.track_id, is_leaning)
            lean_statuses.append(lean_status)
            if lean_status.warning_triggered:
                self._logger.warning(
                    f"YASLANMA UYARISI | kamera={self._camera_id} | track_id={person.track_id} | "
                    f"sure={lean_status.continuous_duration_seconds:.1f}s"
                )
        self._lean_duration_tracker.cleanup_stale_tracks()

        if self._draw_skeleton:
            people_by_id = {p.track_id: p for p in people}
            overlay.draw_people_status(frame, people_by_id, statuses)
            overlay.draw_lean_warnings(frame, people_by_id, lean_statuses, self._lean_warning_duration)

    def _maybe_log_violation(self, status) -> None:
        if self._violation_logger is None:
            return

        if not status.is_gripping and status.violation_duration_seconds >= self._min_violation_duration:
            # Ayni surmekte olan ihlali defalarca loglamamak icin,
            # her ihlal "olayi" icin sadece bir kez kayit atiyoruz.
            key = status.track_id
            if key not in self._logged_violation_tracks:
                self._violation_logger.log_violation(
                    self._camera_id, status.track_id, status.violation_duration_seconds
                )
                self._logged_violation_tracks.add(key)
        elif status.is_gripping:
            self._logged_violation_tracks.discard(status.track_id)
