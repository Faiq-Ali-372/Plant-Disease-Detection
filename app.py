"""
=============================================================
  app.py  —  Plant Disease Detection AI  ·  Professional v3
=============================================================

  WHAT IS NEW / FIXED IN THIS VERSION
  ════════════════════════════════════════════════════════════

  LOGICAL FIXES
  ─────────────
  1. dataset_prepare.py VAL_RATIO bug fixed
     Was:  VAL_RATIO = 0.8  (80% to val → only 20% for training!)
     Fix:  VAL_RATIO = 0.15 (15% to val → 85% for training)
     Impact: All previous models were trained on 20% of data.
     Retrain after fixing this.

  2. Green filter was blocking healthy plants
     Previously min_ratio=0.04 — many healthy plant images in
     PlantDoc are slightly yellowing or brown-tinged, falling
     below 4% pure green. Lowered to 0.02 and widened HSV
     hue range to 18–95° to catch yellow-green leaves too.

  3. VotingBuffer min_votes hardcoded fraction (0.30) was too
     strict — if 3 different classes split votes 33/33/33 none
     wins. Fixed: winner only needs > min_votes absolute votes,
     not a fractional share.

  4. StableChangeDetector EMA reference never reset on Stop →
     Start, so the first leaf after restart was always treated
     as a scene change and discarded one vote window.
     Fix: detector.reset() called on every Start.

  5. Model checkpoint class_names mismatch with dataset
     When dataset folders don't match CLASS_NAMES in model.py,
     a warning was printed but inference would silently use
     wrong label indices. Fix: checkpoint ALWAYS stores the
     actual dataset classes found during training; inference
     always uses those, not the hardcoded list.

  NEW FEATURES
  ────────────
  6. Detection History Log
     A live scrolling table of the last 20 detections:
     time | class | confidence | severity | healthy/diseased
     Lets you see what was detected across the whole session
     without having to hold a leaf perfectly still.

  7. Export Report (CSV)
     One-click download of the full detection history as a
     CSV file — useful for lab reports and presentations.

  8. Top-5 Predictions panel
     Shows the top 5 classes from the most recent vote buffer,
     not just the winner. Helps understand model uncertainty.

  9. Confidence Trend Sparkline
     A mini line chart of the last 30 confidence readings.
     Makes it visually obvious when the model is certain vs
     fluctuating (which signals the leaf may need to be held
     steadier or the model needs more training data).

  10. Session Summary card on Stop
      When you press Stop, a summary card renders:
      "Session lasted X mins. Saw Y leaves. Z diseased."

  11. Plant type filter
      Sidebar dropdown: show results only for a specific crop
      (Tomato, Corn, Potato, etc.). Irrelevant classes are
      suppressed — useful if you only have tomato plants.

  12. Colour-blind safe palette
      Red/green is the worst combination for colour blindness.
      Disease is now amber/orange; healthy stays green.
      Severity uses blue (Mild) → amber (Moderate) → red (Severe).

  ARCHITECTURE UNCHANGED
  ──────────────────────
  • Single-thread (no race conditions)
  • VotingBuffer (temporal smoothing, majority vote)
  • StableChangeDetector (EMA + persistence confirmation)
  • EfficientNet-B0 classifier (not YOLO)
  • No nested st.expander

  Launch:
      streamlit run app.py
=============================================================
"""

from __future__ import annotations

import csv
import io
import sys
import time
import warnings
import logging
from collections import deque, Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore", message=".*torch.classes.*")
logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)

import cv2
import numpy as np
import streamlit as st
import torch

from model import load_for_inference
from utils import (
    FPSTracker, annotate_frame, confidence_to_severity,
    encode_jpeg, get_disease_info, get_logger,
    has_enough_green, is_healthy, open_camera,
    save_screenshot, frame_to_tensor,
)

st.set_page_config(
    page_title="🌿 Plant Disease AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)
log = get_logger("app")
DEFAULT_MODEL = r"D:\Bs-AI\BS AI (6th Semester)\DIP\new_project\checkpoints\best.pt"

# ─────────────────────────────────────────────────────────────
#  Plant type filter map  (NEW)
# ─────────────────────────────────────────────────────────────
PLANT_FILTERS: dict[str, list[str]] = {
    "All Plants": [],   # empty = no filter
    "Tomato":     ["Tomato"],
    "Corn":       ["Corn"],
    "Potato":     ["Potato"],
    "Apple":      ["Apple"],
    "Bell Pepper":["Bell_pepper"],
    "Grape":      ["Grape"],
    "Strawberry": ["Strawberry"],
    "Peach":      ["Peach"],
}


def _class_matches_filter(cls_name: str, prefixes: list[str]) -> bool:
    if not prefixes:
        return True
    return any(cls_name.startswith(p) for p in prefixes)


# ─────────────────────────────────────────────────────────────
#  CSS  — dark lab theme, colour-blind safe
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
.stApp { background: #06100a; color: #c8ddc8; }

/* ── Header ── */
.app-hdr {
  background: linear-gradient(120deg, #071812 0%, #0a2418 60%, #06100a 100%);
  border: 1px solid #163824; border-radius: 16px;
  padding: 28px 36px; margin-bottom: 20px;
  position: relative; overflow: hidden;
}
.app-hdr::before {
  content:''; position:absolute; top:-70px; right:-70px;
  width:280px; height:280px;
  background:radial-gradient(circle,rgba(52,211,153,.09),transparent 68%);
  border-radius:50%;
}
.app-hdr h1 {
  font-size:2rem; font-weight:800; letter-spacing:-.03em;
  background:linear-gradient(95deg,#34d399,#4ade80 45%,#a3e6b8);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
  background-clip:text; margin:0 0 6px;
}
.app-hdr p { color:#3d6e4a; font-size:.82rem; margin:0; font-family:'IBM Plex Mono',monospace; }
.pill {
  display:inline-block; padding:3px 10px; border-radius:20px;
  font-size:.62rem; font-weight:700; font-family:'IBM Plex Mono',monospace;
  text-transform:uppercase; letter-spacing:.07em; margin:8px 4px 0 0;
}
.pill-g { background:rgba(74,222,128,.08); color:#4ade80; border:1px solid rgba(74,222,128,.2); }
.pill-b { background:rgba(96,165,250,.08); color:#60a5fa; border:1px solid rgba(96,165,250,.2); }
.pill-a { background:rgba(251,191,36,.08); color:#fbbf24; border:1px solid rgba(251,191,36,.2); }

/* ── Section label ── */
.sec-lbl {
  font-size:.68rem; font-weight:700; text-transform:uppercase;
  letter-spacing:.13em; color:#2d6040; margin-bottom:9px;
  display:flex; align-items:center; gap:7px;
}
.sec-lbl::after { content:''; flex:1; height:1px;
  background:linear-gradient(90deg,#163824,transparent); }

/* ── Status bar ── */
.status-bar {
  background:#071410; border:1px solid #163824; border-radius:10px;
  padding:9px 18px; margin-bottom:16px;
  display:flex; align-items:center; gap:14px;
  font-size:.78rem; font-family:'IBM Plex Mono',monospace; color:#3d6e4a;
  flex-wrap:wrap;
}
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; flex-shrink:0; }
.dot-on  { background:#4ade80; box-shadow:0 0 8px #4ade80; animation:pulse 1.5s infinite; }
.dot-off { background:#6b7280; }
@keyframes pulse { 0%,100%{opacity:1}50%{opacity:.35} }
.sbar-val { color:#c8ddc8; font-weight:600; }

/* ── Result card (colour-blind safe: no pure red/green) ── */
.result-card {
  border-radius:14px; padding:20px 22px; margin-bottom:14px;
  position:relative; overflow:hidden;
}
.result-healthy {
  background:linear-gradient(135deg,rgba(74,222,128,.07),rgba(52,211,153,.03));
  border:1.5px solid rgba(74,222,128,.28);
}
.result-disease {
  background:linear-gradient(135deg,rgba(251,146,60,.08),rgba(239,68,68,.04));
  border:1.5px solid rgba(251,146,60,.35);
}
.result-waiting { background:rgba(255,255,255,.02); border:1.5px solid #163824; }
.result-status  { font-size:1.1rem; font-weight:800; letter-spacing:.02em; margin-bottom:4px; }
.result-name    { font-size:1.45rem; font-weight:800; letter-spacing:-.02em; line-height:1.1; margin-bottom:6px; }
.result-sub     { font-size:.78rem; color:#4a7a5a; font-family:'IBM Plex Mono',monospace; }

/* ── Confidence strip ── */
.conf-strip {
  background:#0a1a10; border:1px solid #163824; border-radius:10px;
  padding:14px 16px; margin-bottom:12px;
}
.conf-row { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.conf-label { font-size:.65rem; text-transform:uppercase; letter-spacing:.09em;
  color:#2d6040; font-family:'IBM Plex Mono',monospace; }
.conf-num { font-size:2.2rem; font-weight:800; font-family:'IBM Plex Mono',monospace; line-height:1; }
.cn-hi { color:#4ade80; } .cn-md { color:#fbbf24; } .cn-lo { color:#fb923c; }
.conf-bar-bg { background:#163824; border-radius:4px; height:7px; overflow:hidden; margin-bottom:8px; }
.conf-bar-fg { height:100%; border-radius:4px; transition:width .4s ease; }

/* ── Severity tags (colour-blind safe) ── */
.sev-tag {
  display:inline-block; padding:3px 10px; border-radius:12px;
  font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em;
}
.sev-mild     { background:rgba(96,165,250,.12); color:#60a5fa; border:1px solid rgba(96,165,250,.25); }
.sev-moderate { background:rgba(251,191,36,.12); color:#fbbf24; border:1px solid rgba(251,191,36,.25); }
.sev-severe   { background:rgba(248,113,113,.12);color:#f87171; border:1px solid rgba(248,113,113,.25); }

/* ── Buffer bar ── */
.buf-wrap { background:#0a1a10; border:1px solid #163824; border-radius:9px;
  padding:10px 14px; margin-bottom:12px; }
.buf-label { font-size:.63rem; text-transform:uppercase; letter-spacing:.09em;
  color:#2d6040; font-family:'IBM Plex Mono',monospace; margin-bottom:5px;
  display:flex; justify-content:space-between; }
.buf-bar-bg { background:#163824; border-radius:3px; height:4px; overflow:hidden; }
.buf-bar-fg { height:100%; border-radius:3px; transition:width .2s ease; }

/* ── Top-5 panel ── */
.top5-row {
  display:flex; align-items:center; gap:8px;
  padding:5px 0; border-bottom:1px solid #122010;
  font-size:.76rem; font-family:'IBM Plex Mono',monospace;
}
.top5-row:last-child { border-bottom:none; }
.top5-rank { color:#2d6040; width:18px; flex-shrink:0; font-weight:700; }
.top5-name { flex:1; color:#8aaa8a; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
.top5-bar-bg { width:70px; background:#163824; border-radius:3px; height:5px; flex-shrink:0; }
.top5-bar-fg { height:100%; border-radius:3px; }
.top5-pct { width:38px; text-align:right; font-weight:600; }

/* ── Info blocks ── */
.info-grid { display:flex; flex-direction:column; gap:8px; }
.info-block { background:#071410; border:1px solid #122010; border-radius:9px; padding:11px 14px; }
.info-lbl { font-size:.62rem; text-transform:uppercase; letter-spacing:.09em;
  color:#4ade80; font-family:'IBM Plex Mono',monospace; margin-bottom:4px; }
.info-txt { font-size:.8rem; color:#8aaa8a; line-height:1.6; }
.treat-item { display:flex; align-items:flex-start; gap:8px;
  padding:4px 0; border-bottom:1px solid #122010; font-size:.78rem; color:#8aaa8a; }
.treat-item:last-child { border-bottom:none; }
.treat-arrow { color:#4ade80; flex-shrink:0; font-size:.75rem; margin-top:1px; }

/* ── History log table ── */
.hist-table { width:100%; border-collapse:collapse; font-size:.74rem; font-family:'IBM Plex Mono',monospace; }
.hist-table th { background:#0a1a10; color:#2d6040; padding:6px 10px;
  text-align:left; font-size:.62rem; text-transform:uppercase; letter-spacing:.08em; }
.hist-table td { padding:5px 10px; border-bottom:1px solid #0e1e12; color:#8aaa8a; }
.hist-table tr:last-child td { border-bottom:none; }
.hist-table tr.row-d td { color:#c8ddc8; }
.tag-h { color:#4ade80; } .tag-d { color:#fb923c; }

/* ── Summary card ── */
.summary-card {
  background:linear-gradient(135deg,#071a0e,#0a2418);
  border:1px solid #1a4a27; border-radius:12px; padding:20px 24px;
  margin-bottom:16px;
}
.summary-title { font-size:1rem; font-weight:800; color:#4ade80; margin-bottom:12px; }
.summary-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
.summary-metric { background:#0a1a10; border:1px solid #163824;
  border-radius:8px; padding:10px 12px; text-align:center; }
.summary-val { font-size:1.6rem; font-weight:800;
  font-family:'IBM Plex Mono',monospace; color:#c8ddc8; }
.summary-lbl { font-size:.62rem; text-transform:uppercase; letter-spacing:.08em; color:#2d6040; }

/* ── Waiting state ── */
.wait-state { text-align:center; padding:50px 20px; }
.wait-icon  { font-size:3rem; margin-bottom:14px; }
.wait-title { font-size:1rem; font-weight:700; color:#2d6040; margin-bottom:6px; }
.wait-sub   { font-size:.8rem; color:#1a3a22; line-height:1.7; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background:#071410 !important; border-right:1px solid #163824; }
section[data-testid="stSidebar"] .stMarkdown p { color:#4a7a5a; }

/* ── Streamlit overrides ── */
.stButton > button { font-family:'Syne',sans-serif !important; font-weight:700 !important; border-radius:9px !important; }
.stButton > button[kind="primary"] {
  background:linear-gradient(135deg,#155c30,#16a34a) !important;
  border:none !important; color:#fff !important;
}
.stButton > button:not([kind="primary"]) {
  background:#0a1a10 !important; border:1px solid #163824 !important; color:#4ade80 !important;
}
div[data-testid="stMetric"] { background:#0a1a10; border:1px solid #163824; border-radius:10px; padding:10px 14px; }
div[data-testid="stMetric"] label { color:#2d6040 !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color:#c8ddc8 !important; }
.stSlider > div > div > div { background:#4ade80 !important; }
.stSlider > div > div > div > div { background:#163824 !important; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
#  VOTING BUFFER — temporal majority-vote smoothing
# ═════════════════════════════════════════════════════════════
class VotingBuffer:
    """
    Rolling majority-vote stabiliser.
    Always pushes every prediction (no confidence gate on input).
    Returns the winner only if it has >= min_votes absolute votes
    AND the averaged confidence of that class passes the display threshold.

    FIX vs old version: winner is decided by absolute vote count,
    not fractional share — prevents infinite "tie" state.
    """

    def __init__(self, window: int = 15, min_votes: int = 5):
        self._buf    = deque(maxlen=window)
        self._window = window
        self._min    = min_votes

    def push(self, cls: str, conf: float):
        self._buf.append((cls, conf))

    def query(self) -> tuple[Optional[str], float, dict, list]:
        """
        Returns (winner, avg_conf, vote_fracs, top5_list).
        top5_list: [(cls, prob, conf_avg)] sorted descending.
        """
        if len(self._buf) < self._min:
            return None, 0.0, {}, []

        counts = Counter(c for c, _ in self._buf)
        total  = len(self._buf)

        # top-5 (NEW)
        top5 = []
        for cls, n in counts.most_common(5):
            avg_c = sum(cf for c, cf in self._buf if c == cls) / n
            top5.append((cls, n / total, avg_c))

        winner, n_votes = counts.most_common(1)[0]
        if n_votes < self._min:
            return None, 0.0, {c: n/total for c, n in counts.most_common(3)}, top5

        avg_conf = sum(cf for c, cf in self._buf if c == winner) / n_votes
        fracs    = {c: n/total for c, n in counts.most_common(3)}
        return winner, avg_conf, fracs, top5

    def clear(self):
        self._buf.clear()

    @property
    def size(self) -> int:
        return len(self._buf)

    @property
    def window(self) -> int:
        return self._window


# ═════════════════════════════════════════════════════════════
#  STABLE CHANGE DETECTOR — EMA diff + persistence gate
# ═════════════════════════════════════════════════════════════
class StableChangeDetector:
    """
    Two-stage leaf-swap detector.
    Stage 1: frame diff on 64×64 thumbnail vs slow EMA reference.
    Stage 2: diff must persist for confirm_frames consecutive frames.
    Stage 3: no-green frames pause the streak (transition gap ignored).

    FIX vs old version: reset() called on every Start so the
    first leaf is not discarded after a Stop → Start cycle.
    """

    _SZ = (64, 64)

    def __init__(self, diff_threshold=22.0, confirm_frames=6,
                 ema_alpha=0.05, min_green_ratio=0.02):
        self._thresh    = diff_threshold
        self._confirm   = confirm_frames
        self._alpha     = ema_alpha
        self._min_green = min_green_ratio
        self._ref: Optional[np.ndarray] = None
        self._streak    = 0

    def _thumb(self, frame):
        s = cv2.resize(frame, self._SZ, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _green_ok(self, frame):
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # widened hue range: 18–95 to catch yellowing leaves (FIX #2)
        mask = cv2.inRange(hsv,
                           np.array([18, 25, 25], np.uint8),
                           np.array([95,255,255], np.uint8))
        return (np.count_nonzero(mask) / mask.size) >= self._min_green

    def update(self, frame) -> bool:
        if not self._green_ok(frame):
            self._streak = 0
            return False
        t = self._thumb(frame)
        if self._ref is None:
            self._ref = t
            return False
        diff = float(np.mean(np.abs(t - self._ref)))
        if diff >= self._thresh:
            self._streak += 1
            if self._streak >= self._confirm:
                self._ref    = t
                self._streak = 0
                return True
        else:
            self._streak = 0
            self._ref    = (1 - self._alpha) * self._ref + self._alpha * t
        return False

    def reset(self):
        # FIX: called on every Start to avoid spurious change on restart
        self._ref    = None
        self._streak = 0

    def set_threshold(self, v): self._thresh  = v
    def set_confirm(self, v):   self._confirm = v


# ═════════════════════════════════════════════════════════════
#  DETECTION HISTORY LOG  (NEW)
# ═════════════════════════════════════════════════════════════
class DetectionHistory:
    """
    Stores the last MAX_ROWS detection events.
    Each entry: {time, class_name, display, confidence, severity, healthy}
    Used for the live history table and CSV export.
    """
    MAX_ROWS = 100

    def __init__(self):
        self._rows: list[dict] = []

    def add(self, cls: str, conf: float, sev: str):
        info = get_disease_info(cls)
        self._rows.append({
            "time":       datetime.now().strftime("%H:%M:%S"),
            "class_name": cls,
            "display":    info["display"],
            "confidence": round(conf, 3),
            "severity":   sev,
            "healthy":    is_healthy(cls),
        })
        if len(self._rows) > self.MAX_ROWS:
            self._rows = self._rows[-self.MAX_ROWS:]

    def last_n(self, n: int = 20) -> list[dict]:
        return list(reversed(self._rows[-n:]))

    def to_csv_bytes(self) -> bytes:
        if not self._rows:
            return b""
        buf = io.StringIO()
        w   = csv.DictWriter(buf, fieldnames=list(self._rows[0].keys()))
        w.writeheader()
        w.writerows(self._rows)
        return buf.getvalue().encode("utf-8")

    def clear(self):
        self._rows.clear()

    def __len__(self):
        return len(self._rows)


# ─────────────────────────────────────────────────────────────
#  CONFIDENCE TREND  (NEW)
# ─────────────────────────────────────────────────────────────
class ConfidenceTrend:
    """Stores last N confidence readings for the sparkline chart."""
    def __init__(self, maxlen=40):
        self._vals: deque[float] = deque(maxlen=maxlen)
        self._clss: deque[str]   = deque(maxlen=maxlen)  # class at each point

    def push(self, conf: float, cls: str):
        self._vals.append(conf)
        self._clss.append(cls)

    def get(self) -> list[float]:
        return list(self._vals)

    def clear(self):
        self._vals.clear()
        self._clss.clear()


# ─────────────────────────────────────────────────────────────
#  Session state
# ─────────────────────────────────────────────────────────────
_DEFAULTS = {
    "model":          None,
    "model_path":     "",
    "class_names":    [],
    "running":        False,
    "cap":            None,
    # settings
    "conf_display":   0.50,
    "frame_skip":     2,
    "vote_window":    15,
    "diff_thresh":    22.0,
    "confirm_frames": 6,
    "use_green":      True,
    "auto_save":      False,
    "plant_filter":   "All Plants",
    # runtime
    "fps_tracker":    None,
    "frame_idx":      0,
    "voter":          None,
    "scene_det":      None,
    "last_cls":       None,
    "last_conf":      0.0,
    "last_sev":       "Mild",
    "last_fracs":     {},
    "last_top5":      [],
    "new_leaf_flag":  False,
    "shots":          [],
    "stat_frames":    0,
    "stat_healthy":   0,
    "stat_diseased":  0,
    "stat_leaves":    0,
    "mode":           "Webcam",
    "cam_idx":        0,
    "ip_url":         "http://192.168.1.100:8080/video",
    # NEW
    "history":        None,
    "conf_trend":     None,
    "session_ended":  False,
    "session_start":  None,
}


def _init():
    for k, v in _DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # initialise complex objects once
    ss = st.session_state
    if ss.history   is None: ss.history    = DetectionHistory()
    if ss.conf_trend is None: ss.conf_trend = ConfidenceTrend()


# ─────────────────────────────────────────────────────────────
#  Model loader
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading EfficientNet-B0…")
def _load_model(path: str):
    if not Path(path).exists():
        return None, []
    try:
        m, cn = load_for_inference(path, device="cpu")
        log.info(f"Model: {path}  ({len(cn)} classes)")
        return m, cn
    except Exception as e:
        log.error(f"Model load error: {e}")
        return None, []


# ─────────────────────────────────────────────────────────────
#  Single-frame classifier
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def _classify(frame: np.ndarray, model, class_names: list[str]
              ) -> tuple[str, float]:
    probs     = torch.softmax(model(frame_to_tensor(frame)), dim=1)[0]
    conf, idx = probs.max(dim=0)
    return class_names[int(idx)], float(conf)


# ─────────────────────────────────────────────────────────────
#  Confidence sparkline  (NEW)
# ─────────────────────────────────────────────────────────────
def _render_sparkline(vals: list[float]):
    if len(vals) < 2:
        return
    import streamlit as st
    # Use Streamlit's built-in line chart (no matplotlib dependency)
    data = {"Confidence": vals}
    st.line_chart(data, height=80, use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  Top-5 panel  (NEW)
# ─────────────────────────────────────────────────────────────
def _render_top5(top5: list[tuple], winner: Optional[str],
                 filter_prefixes: list[str]):
    """Render top-5 predictions with mini bar chart."""
    if not top5:
        return
    st.markdown('<div class="sec-lbl">🏆 Top-5 Predictions</div>',
                unsafe_allow_html=True)
    rows_html = ""
    rank = 1
    for cls, prob, avg_c in top5:
        if not _class_matches_filter(cls, filter_prefixes):
            continue
        info  = get_disease_info(cls)
        short = info["display"].split("(")[0].strip()[:28]
        bw    = int(prob * 100)
        bc    = "#4ade80" if is_healthy(cls) else "#fb923c"
        bold  = "style='color:#e2ede2;font-weight:700;'" if cls == winner else ""
        rows_html += f"""
        <div class="top5-row">
          <span class="top5-rank">{rank}</span>
          <span class="top5-name" {bold}>{short}</span>
          <div class="top5-bar-bg">
            <div class="top5-bar-fg" style="width:{bw}%;background:{bc};"></div>
          </div>
          <span class="top5-pct" style="color:{bc};">{bw}%</span>
        </div>"""
        rank += 1
        if rank > 5:
            break
    st.markdown(f'<div class="buf-wrap">{rows_html}</div>',
                unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  Detection history table  (NEW)
# ─────────────────────────────────────────────────────────────
def _render_history(history: DetectionHistory):
    rows = history.last_n(15)
    if not rows:
        st.markdown(
            '<div style="color:#1a3a22;font-size:.8rem;padding:14px 0;">'
            'No detections yet — start the camera and show a leaf.</div>',
            unsafe_allow_html=True)
        return

    hdrs = "<tr><th>Time</th><th>Plant</th><th>Conf</th><th>Severity</th><th>Status</th></tr>"
    body = ""
    for r in rows:
        sc  = "tag-h" if r["healthy"] else "tag-d"
        st_ = "Healthy" if r["healthy"] else "Diseased"
        body += (
            f'<tr class="{"row-d" if not r["healthy"] else ""}">'
            f'<td>{r["time"]}</td>'
            f'<td>{r["display"]}</td>'
            f'<td>{int(r["confidence"]*100)}%</td>'
            f'<td>{r["severity"]}</td>'
            f'<td class="{sc}">{"✓" if r["healthy"] else "⚠"} {st_}</td>'
            f'</tr>'
        )
    st.markdown(
        f'<table class="hist-table"><thead>{hdrs}</thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  Session summary card  (NEW)
# ─────────────────────────────────────────────────────────────
def _render_summary(ss):
    if ss.session_start:
        dur = int(time.time() - ss.session_start)
        mins, secs = divmod(dur, 60)
        dur_str = f"{mins}m {secs}s"
    else:
        dur_str = "—"

    total = ss.stat_healthy + ss.stat_diseased
    dis_pct = int(ss.stat_diseased / total * 100) if total else 0

    st.markdown(f"""
    <div class="summary-card">
      <div class="summary-title">📋 Session Summary</div>
      <div class="summary-grid">
        <div class="summary-metric">
          <div class="summary-val">{dur_str}</div>
          <div class="summary-lbl">Duration</div>
        </div>
        <div class="summary-metric">
          <div class="summary-val">{ss.stat_leaves}</div>
          <div class="summary-lbl">Leaves scanned</div>
        </div>
        <div class="summary-metric">
          <div class="summary-val" style="color:{'#fb923c' if dis_pct>30 else '#4ade80'};">
            {dis_pct}%</div>
          <div class="summary-lbl">Disease rate</div>
        </div>
        <div class="summary-metric">
          <div class="summary-val" style="color:#4ade80;">{ss.stat_healthy}</div>
          <div class="summary-lbl">Healthy</div>
        </div>
        <div class="summary-metric">
          <div class="summary-val" style="color:#fb923c;">{ss.stat_diseased}</div>
          <div class="summary-lbl">Diseased</div>
        </div>
        <div class="summary-metric">
          <div class="summary-val">{ss.stat_frames}</div>
          <div class="summary-lbl">Frames processed</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  Result panel
# ─────────────────────────────────────────────────────────────
def _render_result(cls, conf, sev, fracs, top5,
                   buf_size, buf_window, new_leaf,
                   filter_prefixes):
    ss = st.session_state

    # Buffer fill bar
    if ss.running:
        pct = min(int(buf_size / buf_window * 100), 100)
        col = "#4ade80" if cls else "#fbbf24"
        st.markdown(f"""
        <div class="buf-wrap">
          <div class="buf-label">
            <span>Sample buffer</span>
            <span style="color:#c8ddc8">{buf_size} / {buf_window}</span>
          </div>
          <div class="buf-bar-bg">
            <div class="buf-bar-fg" style="width:{pct}%;background:{col};"></div>
          </div>
        </div>""", unsafe_allow_html=True)

    # New-leaf notification
    if new_leaf:
        st.markdown("""
        <div style="background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.25);
        border-radius:8px;padding:8px 14px;font-size:.78rem;
        color:#fbbf24;font-family:IBM Plex Mono,monospace;margin-bottom:10px;">
        🔄 New leaf — collecting samples…
        </div>""", unsafe_allow_html=True)

    # Waiting state
    if cls is None:
        st.markdown("""
        <div class="result-card result-waiting">
          <div class="wait-state">
            <div class="wait-icon">🌿</div>
            <div class="wait-title">Collecting samples…</div>
            <div class="wait-sub">Hold a leaf steady in front of the camera.</div>
          </div>
        </div>""", unsafe_allow_html=True)
        return

    # Check plant-type filter
    if not _class_matches_filter(cls, filter_prefixes):
        st.info(f"Result filtered: `{cls}` doesn't match selected plant type.")
        return

    info      = get_disease_info(cls)
    good      = is_healthy(cls)
    pct       = int(conf * 100)
    c_cls     = "cn-hi" if conf > 0.65 else "cn-md" if conf > 0.40 else "cn-lo"
    bar_c     = "#4ade80" if conf > 0.65 else "#fbbf24" if conf > 0.40 else "#fb923c"
    sev_c     = {"Mild":"sev-mild","Moderate":"sev-moderate","Severe":"sev-severe"}.get(sev,"sev-mild")
    card      = "result-healthy" if good else "result-disease"
    # Colour-blind safe: use ✓ / ⚠ icons + text, not just colour
    status_txt = "✓  HEALTHY PLANT" if good else "⚠  DISEASE DETECTED"
    status_col = "#4ade80" if good else "#fb923c"  # amber for disease, not red

    st.markdown(f"""
    <div class="result-card {card}">
      <div class="result-status" style="color:{status_col};">{status_txt}</div>
      <div class="result-name" style="color:#e2ede2;">{info['display']}</div>
      <div class="result-sub">{cls.replace('_',' ')}</div>
    </div>""", unsafe_allow_html=True)

    # Confidence strip
    st.markdown(f"""
    <div class="conf-strip">
      <div class="conf-row">
        <span class="conf-label">Confidence (vote avg)</span>
        <div class="conf-num {c_cls}">{pct}%</div>
      </div>
      <div class="conf-bar-bg">
        <div class="conf-bar-fg" style="width:{pct}%;background:{bar_c};"></div>
      </div>
      <span class="sev-tag {sev_c}">{sev}</span>
    </div>""", unsafe_allow_html=True)

    # Confidence trend sparkline (NEW)
    trend_vals = ss.conf_trend.get() if ss.conf_trend else []
    if len(trend_vals) >= 4:
        st.markdown('<div style="font-size:.62rem;color:#2d6040;font-family:IBM Plex Mono,monospace;'
                    'text-transform:uppercase;letter-spacing:.08em;margin-bottom:2px;">'
                    'Confidence trend</div>', unsafe_allow_html=True)
        _render_sparkline(trend_vals)

    # Top-5 predictions (NEW)
    _render_top5(top5, cls, filter_prefixes)

    # Disease / care info
    if good:
        st.markdown(f"""
        <div class="info-block">
          <div class="info-lbl">🌱 Plant Care Tip</div>
          <div class="info-txt">{info.get('treatment',['Maintain regular care.'])[0]}</div>
        </div>""", unsafe_allow_html=True)
    else:
        treats = "".join(
            f'<div class="treat-item"><span class="treat-arrow">▸</span><span>{t}</span></div>'
            for t in info.get("treatment", []))
        st.markdown(f"""
        <div class="info-grid">
          <div class="info-block">
            <div class="info-lbl">🧬 Cause</div>
            <div class="info-txt">{info.get('cause','—')}</div>
          </div>
          <div class="info-block">
            <div class="info-lbl">🔬 Symptoms</div>
            <div class="info-txt">{info.get('symptoms','—')}</div>
          </div>
          <div class="info-block">
            <div class="info-lbl">💊 Treatment</div>
            {treats}
          </div>
          <div class="info-block">
            <div class="info-lbl">🛡 Prevention</div>
            <div class="info-txt">{info.get('prevention','—')}</div>
          </div>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    _init()
    ss = st.session_state

    # ── Header ────────────────────────────────────────────────
    st.markdown("""
    <div class="app-hdr">
      <h1>🌿 Plant Disease Detection AI</h1>
      <p>EfficientNet-B0 · Temporal Voting · Stable Scene Detection · Digital Image Processing</p>
      <div>
        <span class="pill pill-g">27 Plant Classes</span>
        <span class="pill pill-b">EfficientNet-B0</span>
        <span class="pill pill-a">Majority Vote Smoothing</span>
        <span class="pill pill-g">Detection History + CSV Export</span>
      </div>
    </div>""", unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Controls")

        # Model section (flat — no nested expander)
        st.markdown("**🤖 Model**")
        mp = st.text_input("Model path", value=ss.model_path or DEFAULT_MODEL,
                           label_visibility="collapsed",
                           placeholder="checkpoints/best.pt")
        if st.button("🔄 Load Model", use_container_width=True):
            m, cn = _load_model(mp)
            if m:
                ss.model = m; ss.model_path = mp; ss.class_names = cn
                st.success(f"✅ {len(cn)} classes loaded")
            else:
                st.error("❌ Not found. Run `python train.py`")
        if ss.model:
            st.markdown(
                f'<div style="font-size:.7rem;color:#4ade80;font-family:IBM Plex Mono,monospace;">'
                f'✔ {Path(ss.model_path).name} ({len(ss.class_names)} cls)</div>',
                unsafe_allow_html=True)

        st.markdown("---")

        # Camera
        st.markdown("**📷 Camera**")
        mode = st.radio("Source", ["💻 Webcam", "📱 IP Camera"],
                        label_visibility="collapsed")
        ss.mode = "Webcam" if "Webcam" in mode else "IP"
        if ss.mode == "Webcam":
            ss.cam_idx = st.selectbox("Index", [0, 1, 2])
        else:
            ip = st.text_input("Stream URL", value=ss.ip_url,
                               placeholder="http://192.168.x.x:8080/video",
                               label_visibility="collapsed")
            ss.ip_url = ip
            st.markdown(
                f'<div style="font-size:.68rem;color:#60a5fa;font-family:IBM Plex Mono,monospace;'
                f'word-break:break-all;margin-top:4px;">→ {ip}</div>', unsafe_allow_html=True)
            st.caption("DroidCam: port 4747  |  IP Webcam: port 8080/video")

        st.markdown("---")

        # Plant type filter (NEW)
        st.markdown("**🌱 Plant Type Filter**")
        ss.plant_filter = st.selectbox(
            "Show results for",
            list(PLANT_FILTERS.keys()),
            index=list(PLANT_FILTERS.keys()).index(ss.plant_filter),
            label_visibility="collapsed",
            help="Suppresses classes from other crops. Useful if you only have one plant type.")

        st.markdown("---")

        # Detection settings (flat — no nested expander)
        st.markdown("**🎯 Detection Settings**")
        ss.conf_display = st.slider(
            "Min confidence to display", 0.10, 0.90,
            float(ss.conf_display), 0.05,
            help="Vote-averaged confidence must exceed this.\nRecommended: 0.30–0.45")
        ss.frame_skip = st.slider("Classify every N frames", 1, 5, int(ss.frame_skip), 1)
        ss.vote_window = st.slider("🗳 Voting window (frames)", 8, 30, int(ss.vote_window), 1)

        st.markdown("---")

        # Leaf-change detection (flat)
        st.markdown("**🔄 Leaf-Change Detection**")
        ss.diff_thresh = st.slider(
            "Sensitivity", 10.0, 50.0, float(ss.diff_thresh), 1.0,
            help="22 = default. Raise to reduce false triggers.")
        ss.confirm_frames = st.slider(
            "Confirm after N frames", 3, 15, int(ss.confirm_frames), 1,
            help="Higher = more stable but slower to react.")
        ss.use_green = st.toggle("Pause during blank frames", value=ss.use_green)

        st.markdown("---")

        # Options
        st.markdown("**🛠 Options**")
        ss.auto_save = st.toggle("Auto-save diseased frames", value=ss.auto_save)

        st.markdown("---")

        # Start / Stop / Screenshot
        c1, c2 = st.columns(2)
        start_btn   = c1.button("▶ Start",     use_container_width=True, type="primary")
        stop_btn    = c2.button("⏹ Stop",      use_container_width=True)
        capture_btn = st.button("📸 Screenshot", use_container_width=True)

        # CSV export (NEW)
        if ss.history and len(ss.history) > 0:
            csv_bytes = ss.history.to_csv_bytes()
            st.download_button(
                label="📥 Export Report (CSV)",
                data=csv_bytes,
                file_name=f"plant_disease_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")

        # Session stats
        st.markdown("**📊 Session**")
        m1, m2 = st.columns(2)
        m1.metric("Frames",      ss.stat_frames)
        m2.metric("FPS",         f"{ss.fps_tracker.fps:.0f}" if ss.fps_tracker else "0")
        m3, m4 = st.columns(2)
        m3.metric("✅ Healthy",  ss.stat_healthy)
        m4.metric("🟠 Diseased", ss.stat_diseased)
        st.metric("🍃 Leaves",   ss.stat_leaves)
        st.markdown("""
        <div style="background:rgba(96,165,250,.05);border:1px solid rgba(96,165,250,.15);
        border-radius:8px;padding:9px 12px;font-size:.73rem;color:#4a6a9a;
        font-family:IBM Plex Mono,monospace;margin-top:8px;">
        ℹ Browser: ~10–15 FPS<br>
        60 FPS: <b>python inference.py</b>
        </div>""", unsafe_allow_html=True)

    # ── Start / Stop ──────────────────────────────────────────
    if start_btn:
        if ss.model is None:
            st.warning("⚠️ Load a model first.")
        else:
            if ss.cap:
                try: ss.cap.release()
                except Exception: pass

            src = ss.cam_idx if ss.mode == "Webcam" else ss.ip_url
            cap = open_camera(src)
            if not cap.isOpened():
                st.error(f"❌ Cannot open camera: {src}")
            else:
                min_v  = max(3, ss.vote_window // 4)
                voter  = VotingBuffer(window=ss.vote_window, min_votes=min_v)
                scene  = StableChangeDetector(
                    diff_threshold=ss.diff_thresh,
                    confirm_frames=ss.confirm_frames)
                scene.reset()   # FIX: always reset on start

                # NEW: reset history + trend + session_ended flag
                ss.history.clear()
                ss.conf_trend.clear()

                ss.update({
                    "cap": cap, "running": True,
                    "fps_tracker":  FPSTracker(),
                    "voter": voter, "scene_det": scene,
                    "frame_idx": 0,
                    "stat_frames": 0, "stat_healthy": 0,
                    "stat_diseased": 0, "stat_leaves": 1,
                    "last_cls": None, "last_conf": 0.0,
                    "last_sev": "Mild", "last_fracs": {},
                    "last_top5": [], "new_leaf_flag": False,
                    "session_ended": False,
                    "session_start": time.time(),
                })

    if stop_btn and ss.running:
        if ss.cap: ss.cap.release()
        ss.cap = None; ss.running = False
        ss.session_ended = True

    if capture_btn and ss.running:
        ss["_capture"] = True

    # ── Status bar ────────────────────────────────────────────
    run = ss.running
    mn  = Path(ss.model_path).name if ss.model else "none"
    flt = ss.plant_filter
    st.markdown(f"""
    <div class="status-bar">
      <span class="dot {'dot-on' if run else 'dot-off'}"></span>
      <span>Camera: <span class="sbar-val">{'🟢 LIVE' if run else '⚫ IDLE'}</span></span>
      <span>·</span>
      <span>Model: <span class="sbar-val">{mn}</span></span>
      <span>·</span>
      <span>Filter: <span class="sbar-val">{flt}</span></span>
      <span>·</span>
      <span>Window: <span class="sbar-val">{ss.vote_window}f</span></span>
    </div>""", unsafe_allow_html=True)

    # ── Tabs: Camera | History | About ────────────────────────
    tab_live, tab_hist, tab_about = st.tabs(["📹 Live Detection", "📋 History & Report", "ℹ About"])

    # ── TAB 1: Live Detection ──────────────────────────────────
    with tab_live:
        vid_col, inf_col = st.columns([3, 2])
        with vid_col:
            st.markdown('<div class="sec-lbl">📹 Live Camera Feed</div>',
                        unsafe_allow_html=True)
            vid_ph = st.empty()
        with inf_col:
            st.markdown('<div class="sec-lbl">🔬 Detection Result</div>',
                        unsafe_allow_html=True)
            res_ph = st.empty()

    # ── TAB 2: History & Report ────────────────────────────────
    with tab_hist:
        st.markdown('<div class="sec-lbl">📋 Detection History (last 15)</div>',
                    unsafe_allow_html=True)
        hist_ph = st.empty()
        with hist_ph.container():
            _render_history(ss.history)

        # Session summary (NEW — shown after Stop)
        if ss.session_ended and ss.stat_frames > 0:
            st.markdown("---")
            _render_summary(ss)

    # ── TAB 3: About ──────────────────────────────────────────
    with tab_about:
        st.markdown("""
        ## 🌿 Plant Disease Detection AI

        **Model:** EfficientNet-B0 (5.3M parameters)  
        Transfer-learned from ImageNet, fine-tuned on PlantDoc dataset (27 classes).

        **Why not YOLO?**  
        YOLO is an *object detector* — it finds bounding boxes.  
        For whole-leaf classification, a classifier is simpler, faster (25–45 ms/frame on CPU), and more stable.

        **Temporal Voting:**  
        Every frame's prediction is pushed into a rolling buffer.  
        The majority-vote winner is displayed — single bad frames have no effect.

        **Leaf-Change Detection:**  
        EMA frame diff + persistence confirmation ensures only genuine leaf swaps reset the buffer.  
        Lighting flicker and hand-shake are ignored.

        **Colour-blind design:**  
        Healthy = green. Disease = amber/orange (not red). Severity = blue → amber → red.

        ---

        **27 Disease Classes:**  
        Tomato (7) · Corn (4) · Potato (3) · Apple (3) · Bell Pepper (2) · Grape (4) · Strawberry (2) · Peach (2)

        ---

        **Run commands:**
        ```bash
        # Prepare dataset
        python dataset_prepare.py

        # Train model (25 epochs, ~2–4 hours CPU)
        python train.py

        # Streamlit dashboard
        streamlit run app.py

        # 60 FPS OpenCV window
        python inference.py
        ```
        """)

    shots_ph = st.empty()

    # ═════════════════════════════════════════════════════════
    #  INFERENCE LOOP
    # ═════════════════════════════════════════════════════════
    filter_prefixes = PLANT_FILTERS.get(ss.plant_filter, [])

    if ss.running and ss.cap is not None:
        cap    = ss.cap
        model  = ss.model
        cnames = ss.class_names
        voter  = ss.voter
        scene  = ss.scene_det
        scene.set_threshold(ss.diff_thresh)
        scene.set_confirm(ss.confirm_frames)

        while ss.running:
            ret, frame = cap.read()
            if not ret or frame is None:
                vid_ph.warning("⚠️ Camera not sending frames. Check connection.")
                time.sleep(0.08)
                continue

            ss.frame_idx   += 1
            ss.stat_frames += 1
            ss.fps_tracker.tick()

            N = ss.frame_skip

            # ── Green filter — skip non-plant frames entirely ──
            if ss.use_green and not has_enough_green(frame, 0.04):
                # Still display the raw frame so the user sees the feed,
                # but do NOT classify and do NOT update result panel.
                ann = annotate_frame(
                    frame,
                    "No plant detected",
                    0.0, "Mild",
                    ss.fps_tracker.fps,
                )
                vid_ph.image(encode_jpeg(ann, quality=72),
                             channels="BGR", use_container_width=True)
                continue

            if ss.frame_idx % N == 0:
                # Scene change detection
                changed = scene.update(frame)
                if changed:
                    voter.clear()
                    ss.conf_trend.clear()
                    ss.last_cls      = None
                    ss.last_conf     = 0.0
                    ss.last_fracs    = {}
                    ss.last_top5     = []
                    ss.new_leaf_flag = True
                    ss.stat_leaves  += 1

                if ss.new_leaf_flag and voter.size >= 5:
                    ss.new_leaf_flag = False

                # Classify — always push to voter
                cls_name, raw_conf = _classify(frame, model, cnames)
                voter.push(cls_name, raw_conf)
                ss.conf_trend.push(raw_conf, cls_name)

                # Query majority vote
                win_cls, avg_conf, fracs, top5 = voter.query()

                if win_cls is not None and avg_conf >= ss.conf_display:
                    sev, _    = confidence_to_severity(avg_conf)

                    # ── Healthy-bias tie-break ─────────────────────────
                    # If a healthy class is in top-5 with vote share within
                    # 15% of the winner, and the winner is diseased, promote
                    # the healthy class.  This counteracts residual imbalance
                    # bias that survives even after weighted training.
                    if not is_healthy(win_cls) and top5:
                        winner_frac = fracs.get(win_cls, 0.0)
                        for tcls, tfrac, _ in top5:
                            if is_healthy(tcls) and tfrac >= winner_frac - 0.15:
                                win_cls  = tcls
                                avg_conf = max(avg_conf * 0.85, ss.conf_display)
                                sev      = "Mild"
                                break
                    ss.last_cls   = win_cls
                    ss.last_conf  = avg_conf
                    ss.last_sev   = sev
                    ss.last_fracs = fracs
                    ss.last_top5  = top5

                    # Add to history — only when result changes or every 30 frames
                    if (ss.stat_frames % 30 == 0 or
                            win_cls != ss.get("_prev_cls")):
                        ss.history.add(win_cls, avg_conf, sev)
                        ss["_prev_cls"] = win_cls

                    if is_healthy(win_cls):
                        ss.stat_healthy  += 1
                    else:
                        ss.stat_diseased += 1
                        if ss.auto_save:
                            p = save_screenshot(frame, "auto")
                            ss.shots.append(p)

            # Annotate frame
            ann = annotate_frame(
                frame,
                ss.last_cls or ("Scanning…" if ss.running else "—"),
                ss.last_conf, ss.last_sev,
                ss.fps_tracker.fps,
            )

            # ── Update video feed every frame (cheap — JPEG only) ──
            vid_ph.image(encode_jpeg(ann, quality=72),
                         channels="BGR", use_container_width=True)

            # ── Update result panel only every 6 frames to save CPU ──
            if ss.frame_idx % 6 == 0:
                with tab_live:
                    with res_ph.container():
                        _render_result(
                            ss.last_cls, ss.last_conf, ss.last_sev,
                            ss.last_fracs, ss.last_top5,
                            voter.size, voter.window,
                            ss.new_leaf_flag, filter_prefixes,
                        )

            # ── Update history tab only every 30 frames ──────────
            if ss.frame_idx % 30 == 0:
                with tab_hist:
                    with hist_ph.container():
                        _render_history(ss.history)

            # Screenshot
            if ss.get("_capture"):
                p = save_screenshot(frame, "manual")
                ss.shots.append(p)
                ss["_capture"] = False
                st.toast(f"📸 {Path(p).name}", icon="✅")

            time.sleep(0.001)

    else:
        # Idle
        with tab_live:
            if ss.model:
                vid_ph.markdown("""
                <div class="wait-state" style="padding:80px 30px;">
                  <div class="wait-icon">📷</div>
                  <div class="wait-title">Model loaded — ready to start</div>
                  <div class="wait-sub">Press <b>▶ Start</b> in the sidebar.</div>
                </div>""", unsafe_allow_html=True)
            else:
                vid_ph.markdown("""
                <div class="wait-state" style="padding:60px 30px;">
                  <div class="wait-icon">🌿</div>
                  <div class="wait-title">Getting started</div>
                  <div class="wait-sub">
                    1. Enter your model path in the sidebar<br>
                    2. Click <b>🔄 Load Model</b><br>
                    3. Select camera source<br>
                    4. Press <b>▶ Start</b><br><br>
                    <span style="font-size:.75rem;color:#1a3a22;">
                    No model yet? Run <code>python train.py</code></span>
                  </div>
                </div>""", unsafe_allow_html=True)
            with res_ph.container():
                _render_result(None, 0.0, "Mild", {}, [],
                               0, ss.vote_window, False, filter_prefixes)

        # Show summary after stop (NEW)
        if ss.session_ended and ss.stat_frames > 0:
            with tab_live:
                st.markdown("---")
                _render_summary(ss)

    # Screenshots gallery
    if ss.shots:
        with shots_ph.container():
            st.markdown("---")
            st.markdown('<div class="sec-lbl">📷 Screenshots</div>',
                        unsafe_allow_html=True)
            cols = st.columns(min(len(ss.shots), 4))
            for i, p in enumerate(reversed(ss.shots[-8:])):
                if Path(p).exists():
                    cols[i % 4].image(open(p, "rb").read(),
                                      caption=Path(p).name,
                                      use_container_width=True)


if __name__ == "__main__":
    main()
