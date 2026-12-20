from __future__ import annotations

"""MiniMax H3 Music Clip Creator.

A MiniMax-native music-video helper for FrameVision / standalone PySide6 use.

Design rules:
- Ref2VA is the generation path because it can condition on the song audio slice.
- The master song timeline is authoritative; MiniMax frame counts are generation constraints.
- MiniMax native frame counts are selected from the 17-frame grid (73 + n*17).
- Generated clips may include a small head/tail margin and are trimmed during assembly.
- Lyric songs prefer Whisper phrase boundaries; instrumental songs use evenly distributed,
  beat-aware cuts without treating tiny timing mismatches as fatal.
- A visual change may be directed *inside* one MiniMax generation when a lyric/section
  boundary does not fit a useful physical clip boundary.
- The original full song is muxed back at final assembly; generated clip audio is not used
  as the final soundtrack.

This standalone helper keeps each real job as a persistent reopenable project and calls the
existing helpers/generate_ref.py backend.
"""

import json
import hashlib
import concurrent.futures
import math
import os
import re
import random
import shutil
import struct
import subprocess
import threading
import sys
import tempfile
import urllib.request
import zipfile
import time
import uuid
import wave
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from PySide6.QtCore import QThread, Qt, Signal, QUrl, QTimer
    from PySide6.QtGui import QDesktopServices, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QSlider,
        QScrollArea,
        QFrame,
        QSizePolicy,
        QSpinBox,
        QDoubleSpinBox,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
        QAbstractItemView,
    )
except Exception as exc:  # pragma: no cover - useful error when launched from wrong env
    raise RuntimeError("MiniMax Music Clip Creator requires PySide6.") from exc


def _detect_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "environments").is_dir() and (candidate / "helpers").is_dir():
            return candidate
    return here.parent


ROOT = _detect_project_root()
HELPERS_DIR = ROOT / "helpers"
OUTPUT_ROOT = ROOT / "output" / "minimax_music_clips"
SETTINGS_PATH = ROOT / "presets" / "minimax_music_clip_settings.json"
MAIN_GUI_SETTINGS_PATH = ROOT / "presets" / "setsave" / "minimax_h3_gui_last.json"
AUTOSAVE_PATH = ROOT / "presets" / "setsave" / "minimax_music_clip.json"
FILE_DIALOG_HISTORY = ROOT / "presets" / "setsave" / "minimax_file_dialog_history.json"


def _dialog_start_dir(key: str, preferred: str | Path | None = None, fallback: str | Path | None = None) -> str:
    for candidate in (preferred,):
        if candidate:
            try:
                q = Path(str(candidate)).expanduser()
                if q.is_file():
                    q = q.parent
                if q.is_dir():
                    return str(q)
            except Exception:
                pass
    try:
        if FILE_DIALOG_HISTORY.is_file():
            data = json.loads(_read_text_tolerant(FILE_DIALOG_HISTORY))
            folders = data.get("folders", {}) if isinstance(data, dict) else {}
            for candidate in (folders.get(key), data.get("last_folder")):
                if candidate and Path(candidate).is_dir():
                    return str(Path(candidate))
    except Exception:
        pass
    try:
        q = Path(str(fallback or ROOT)).expanduser()
        if q.is_file():
            q = q.parent
        if q.is_dir():
            return str(q)
    except Exception:
        pass
    return str(ROOT)


def _remember_dialog_folder(key: str, selected: str | Path) -> None:
    if not selected:
        return
    try:
        q = Path(str(selected)).expanduser()
        folder = q if q.is_dir() else q.parent
        if not folder.is_dir():
            return
        data = {}
        if FILE_DIALOG_HISTORY.is_file():
            try:
                data = json.loads(_read_text_tolerant(FILE_DIALOG_HISTORY))
            except Exception:
                data = {}
        if not isinstance(data, dict):
            data = {}
        folders = data.get("folders")
        if not isinstance(folders, dict):
            folders = {}
        folders[key] = str(folder)
        data["folders"] = folders
        data["last_folder"] = str(folder)
        FILE_DIALOG_HISTORY.parent.mkdir(parents=True, exist_ok=True)
        tmp = FILE_DIALOG_HISTORY.with_suffix(FILE_DIALOG_HISTORY.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(FILE_DIALOG_HISTORY)
    except Exception:
        pass
PROJECT_MANIFEST_NAME = "minimax_music_project.json"
PROJECT_MARKER_NAME = ".minimax_music_project.json"
PROJECT_ASSETS_DIRNAME = "project_assets"
_PROJECT_MANIFEST_LOCK = threading.Lock()
WHISPER_DIR = ROOT / "presets" / "bin" / "whisper"
_SHARED_WHISPER_MEDIUM = ROOT / 'models' / 'whisper' / 'ggml-medium.bin'
WHISPER_MODEL = _SHARED_WHISPER_MEDIUM if _SHARED_WHISPER_MEDIUM.is_file() else WHISPER_DIR / "ggml-small.bin"
WHISPER_RUNTIME_ZIP = WHISPER_DIR / "_whisper_runtime.zip"
WHISPER_RUNTIME_URL = "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-bin-x64.zip"
WHISPER_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin?download=true"
MINIMAX_ENV = ROOT / "environments" / ".minimax_h3_int4"
MINIMAX_PY = MINIMAX_ENV / "python.exe"
if not MINIMAX_PY.is_file():
    MINIMAX_PY = MINIMAX_ENV / "Scripts" / "python.exe"
GENERATE_REF = HELPERS_DIR / "generate_ref.py"

NORMAL_FRAME_MAX = 719
MUSIC_FRAME_MIN = 73
MUSIC_FRAME_DEFAULT_MAX = 396
MUSIC_FRAME_GRID = tuple(range(MUSIC_FRAME_MIN, MUSIC_FRAME_DEFAULT_MAX + 1, 17))
FPS = 24.0


def _music_project_identity(title: str, audio_path: str) -> str:
    """Stable identity: same project title + same master track means same project folder."""
    title_key = re.sub(r"\s+", " ", (title or "").strip()).casefold()
    audio_key = ""
    if audio_path:
        try:
            audio_key = str(Path(audio_path).expanduser().resolve()).casefold()
        except Exception:
            audio_key = str(audio_path).strip().casefold()
    if not title_key and not audio_key:
        return ""
    return hashlib.sha1((title_key + "\n" + audio_key).encode("utf-8", "ignore")).hexdigest()



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_asset_name(index: int, path: str) -> str:
    src = Path(path)
    stem = _safe_stem(src.stem) or f"asset_{index:03d}"
    suffix = src.suffix.lower() or ".bin"
    return f"{index:03d}_{stem}{suffix}"


def _copy_project_asset(source: str | Path, destination: Path) -> str:
    """Keep a project-local snapshot without changing the live source path."""
    try:
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            return ""
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src == destination.resolve():
                return str(destination)
        except Exception:
            pass
        need_copy = not destination.is_file()
        if not need_copy:
            try:
                ss, ds = src.stat(), destination.stat()
                need_copy = ss.st_size != ds.st_size or ss.st_mtime_ns > ds.st_mtime_ns
            except Exception:
                need_copy = False
        if need_copy:
            shutil.copy2(src, destination)
        return str(destination)
    except Exception:
        return ""


def _project_manifest_path(project: "MusicProject") -> Optional[Path]:
    try:
        out_dir = Path(str(project.output_dir or "")).expanduser()
        if not project.output_identity or not str(out_dir) or out_dir.resolve() == OUTPUT_ROOT.resolve():
            return None
        return out_dir.resolve() / PROJECT_MANIFEST_NAME
    except Exception:
        return None


def _persist_project_manifest(project: "MusicProject", snapshot_assets: bool = True) -> Optional[Path]:
    """Atomically persist the complete reopenable job state inside the job folder."""
    manifest = _project_manifest_path(project)
    if manifest is None:
        return None
    try:
        out_dir = manifest.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if not project.project_id:
            project.project_id = uuid.uuid4().hex
        if not project.created_at:
            project.created_at = _utc_now_iso()
        project.updated_at = _utc_now_iso()

        assets = {"master_audio": {}, "references": [], "audio_chunks_dir": "audio_chunks", "prompt_files": {}}
        assets_root = out_dir / PROJECT_ASSETS_DIRNAME
        if snapshot_assets:
            audio_src = str(project.audio_path or "")
            if audio_src and Path(audio_src).is_file():
                suffix = Path(audio_src).suffix.lower() or ".audio"
                local_audio = assets_root / f"master_track{suffix}"
                copied = _copy_project_asset(audio_src, local_audio)
                assets["master_audio"] = {
                    "source": audio_src,
                    "snapshot": str(local_audio.relative_to(out_dir)) if copied else "",
                }
            refs_dir = assets_root / "references"
            for idx, ref in enumerate(project.references, start=1):
                src = str(ref.path or "")
                local = refs_dir / _safe_asset_name(idx, src or ref.name)
                copied = _copy_project_asset(src, local) if src else ""
                assets["references"].append({
                    "name": ref.name,
                    "source": src,
                    "snapshot": str(local.relative_to(out_dir)) if copied else "",
                })
        else:
            try:
                if manifest.is_file():
                    old = json.loads(_read_text_tolerant(manifest))
                    if isinstance(old.get("assets"), dict):
                        assets = old["assets"]
            except Exception:
                pass

        raw_dir = out_dir / "raw_clips"
        if raw_dir.is_dir():
            for shot in project.shots:
                prompt_file = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
                if prompt_file.is_file():
                    assets.setdefault("prompt_files", {})[str(shot.index)] = str(prompt_file.relative_to(out_dir))
                    if not getattr(shot, "generation_prompt", ""):
                        try:
                            shot.generation_prompt = _read_text_tolerant(prompt_file)
                        except Exception:
                            pass

        payload = {
            "manifest_version": 1,
            "project_id": project.project_id,
            "identity": project.output_identity,
            "created_at": project.created_at,
            "updated_at": project.updated_at,
            "project": asdict(project),
            "assets": assets,
        }
        with _PROJECT_MANIFEST_LOCK:
            tmp = manifest.with_suffix(manifest.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(manifest))
            marker = out_dir / PROJECT_MARKER_NAME
            marker.write_text(json.dumps({
                "identity": project.output_identity,
                "project_id": project.project_id,
                "title": project.title,
                "audio_path": project.audio_path,
                "manifest": PROJECT_MANIFEST_NAME,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest
    except Exception:
        return None


def _latest_shot_output(raw_dir: Path, shot_index: int, current_path: str = "") -> Optional[Path]:
    """Return the active rendered clip for a shot.

    A successful recreation is intentionally written to shot_###_retry_TIMESTAMP.mp4 so
    the original can stay open in a media player.  The newest retry is therefore the
    authoritative output whenever one exists.  The stable shot_###.mp4 is only the
    fallback for shots that have never been recreated.
    """
    if not raw_dir.is_dir():
        return None

    retries = []
    try:
        retries = [
            path for path in raw_dir.glob(f"shot_{int(shot_index):03d}_retry_*.mp4")
            if path.is_file() and path.stat().st_size > 0
        ]
    except Exception:
        retries = []

    if retries:
        # Filename timestamps are sortable, and mtime is a useful tie breaker for the
        # rare case where more than one retry was created in the same second.
        retries.sort(key=lambda path: (path.name.lower(), path.stat().st_mtime_ns), reverse=True)
        return retries[0].resolve()

    current = Path(current_path) if current_path else None
    if current is not None:
        try:
            if current.is_file() and current.stat().st_size > 0:
                return current.resolve()
        except Exception:
            pass

    base = raw_dir / f"shot_{int(shot_index):03d}.mp4"
    try:
        if base.is_file() and base.stat().st_size > 0:
            return base.resolve()
    except Exception:
        pass
    return None


def _load_project_manifest(job_dir: Path) -> tuple["MusicProject", Path]:
    """Load a persistent job folder and repair moved asset/output paths."""
    job_dir = job_dir.expanduser().resolve()
    manifest = job_dir / PROJECT_MANIFEST_NAME
    if not manifest.is_file():
        parent_candidate = job_dir.parent / PROJECT_MANIFEST_NAME
        if parent_candidate.is_file():
            job_dir, manifest = job_dir.parent, parent_candidate
    if not manifest.is_file():
        legacy = job_dir / PROJECT_MARKER_NAME
        if legacy.is_file():
            raise RuntimeError(
                "This is a legacy MiniMax music job. It only has the old identity marker and no full project snapshot. "
                "New jobs created with this version are reopenable automatically."
            )
        raise RuntimeError(f"No {PROJECT_MANIFEST_NAME} was found in the selected job folder.")

    data = json.loads(_read_text_tolerant(manifest))
    project_data = data.get("project") if isinstance(data.get("project"), dict) else data
    project = MiniMaxMusicClipWidget._project_from_dict(project_data)
    project.project_id = str(data.get("project_id") or project.project_id or uuid.uuid4().hex)
    project.created_at = str(data.get("created_at") or project.created_at or "")
    project.updated_at = str(data.get("updated_at") or project.updated_at or "")
    project.output_dir = str(job_dir)

    assets = data.get("assets") if isinstance(data.get("assets"), dict) else {}
    master = assets.get("master_audio") if isinstance(assets.get("master_audio"), dict) else {}
    if not Path(str(project.audio_path or "")).is_file():
        rel = str(master.get("snapshot") or "")
        local = job_dir / rel if rel else None
        if local is not None and local.is_file():
            project.audio_path = str(local.resolve())

    ref_meta = assets.get("references") if isinstance(assets.get("references"), list) else []
    by_name = {str(x.get("name") or ""): x for x in ref_meta if isinstance(x, dict)}
    for ref in project.references:
        if Path(str(ref.path or "")).is_file():
            continue
        meta = by_name.get(ref.name, {})
        rel = str(meta.get("snapshot") or "") if isinstance(meta, dict) else ""
        local = job_dir / rel if rel else None
        if local is not None and local.is_file():
            ref.path = str(local.resolve())

    raw_dir = job_dir / "raw_clips"
    if raw_dir.is_dir():
        for shot in project.shots:
            active = _latest_shot_output(raw_dir, shot.index, shot.output_path)
            if active is not None:
                shot.output_path = str(active)
                shot.status = "Generated"
            elif shot.status == "Generated":
                shot.output_path = ""
                shot.status = "Planned"
            prompt_file = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
            if prompt_file.is_file() and not getattr(shot, "generation_prompt", ""):
                try:
                    shot.generation_prompt = _read_text_tolerant(prompt_file)
                except Exception:
                    pass
    return project, manifest


def _cleanup_music_clip_temp_artifacts() -> None:
    """Remove stale scratch data without touching rendered raw clips or final videos."""
    now = time.time()
    # Analysis scratch dirs are normally deleted in a finally block, but crashes can leave them behind.
    try:
        temp_root = Path(tempfile.gettempdir())
        for child in temp_root.glob("fv_minimax_music_an_*"):
            try:
                if child.is_dir() and now - child.stat().st_mtime > 3600:
                    shutil.rmtree(child, ignore_errors=True)
            except Exception:
                pass
    except Exception:
        pass

    # Global Whisper scratch and thumbnail cache.
    for folder, max_age in ((OUTPUT_ROOT / "_temp", 3600), (OUTPUT_ROOT / "_preview_cache", 7 * 86400)):
        try:
            if not folder.is_dir():
                continue
            for child in folder.iterdir():
                try:
                    if now - child.stat().st_mtime > max_age:
                        if child.is_dir(): shutil.rmtree(child, ignore_errors=True)
                        else: child.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                if not any(folder.iterdir()): folder.rmdir()
            except Exception:
                pass
        except Exception:
            pass

    # Old assembly scratch directories can be large; only remove stale ones.
    try:
        if OUTPUT_ROOT.is_dir():
            for folder in OUTPUT_ROOT.rglob("_assembly"):
                try:
                    if folder.is_dir() and now - folder.stat().st_mtime > 6 * 3600:
                        shutil.rmtree(folder, ignore_errors=True)
                except Exception:
                    pass
    except Exception:
        pass

RESOLUTION_PRESETS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "576 × 320": {"16:9": (576, 320), "9:16": (320, 576), "1:1": (320, 320)},
    "736 × 384": {"16:9": (736, 384), "9:16": (384, 736), "1:1": (384, 384)},
    "832 × 480": {"16:9": (832, 480), "9:16": (480, 832), "1:1": (480, 480)},
    "960 × 544": {"16:9": (960, 544), "9:16": (544, 960), "1:1": (544, 544)},
    "1024 × 576": {"16:9": (1024, 576), "9:16": (576, 1024), "1:1": (576, 576)},
    "1280 × 720": {"16:9": (1280, 704), "9:16": (704, 1280), "1:1": (704, 704)},
    "1344 × 768": {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (768, 768)},
    "1600 × 896": {"16:9": (1600, 896), "9:16": (896, 1600), "1:1": (896, 896)},
    "1920 × 1088": {"16:9": (1920, 1088), "9:16": (1088, 1920), "1:1": (1088, 1088)},
}

REFERENCE_TYPES = ("Character", "Background / Location", "Object / Prop", "Style / Mood", "Picture / Composition anchor", "Other")
REFERENCE_TYPE_ALIASES = {
    "Location": "Background / Location",
    "Object": "Object / Prop",
    "Style": "Style / Mood",
}

def _normalise_reference_kind(kind: str) -> str:
    k = (kind or "").strip()
    k = REFERENCE_TYPE_ALIASES.get(k, k)
    return k if k in REFERENCE_TYPES else "Other"


def _safe_stem(value: str) -> str:
    stem = Path(value or "music_video").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem[:80] or "music_video"


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    minutes = int(seconds // 60)
    sec = seconds - minutes * 60
    return f"{minutes:02d}:{sec:05.2f}"




def _read_text_tolerant(path) -> str:
    """Read text files without failing on legacy or malformed byte sequences."""
    p = Path(path)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def _subprocess_text_kwargs() -> dict:
    """Capture subprocess text without crashing on odd console glyphs."""
    return {"text": True, "encoding": "utf-8", "errors": "replace"}

def _existing_executable(candidates: Iterable[Path | str]) -> str:
    for candidate in candidates:
        text = str(candidate)
        if not text:
            continue
        p = Path(text)
        if p.is_file():
            return str(p)
        found = shutil.which(text)
        if found:
            return found
    return ""


def ffmpeg_path() -> str:
    return _existing_executable(
        [
            ROOT / "presets" / "bin" / "ffmpeg.exe",
            ROOT / "presets" / "bin" / "ffmpeg",
            "ffmpeg.exe",
            "ffmpeg",
        ]
    )


def ffprobe_path() -> str:
    return _existing_executable(
        [
            ROOT / "presets" / "bin" / "ffprobe.exe",
            ROOT / "presets" / "bin" / "ffprobe",
            "ffprobe.exe",
            "ffprobe",
        ]
    )


def probe_duration(path: str) -> float:
    probe = ffprobe_path()
    if not probe:
        return 0.0
    cp = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        return max(0.0, float((cp.stdout or "").strip()))
    except Exception:
        return 0.0


def minimax_frame_grid(max_frames: int) -> List[int]:
    max_frames = max(MUSIC_FRAME_MIN, min(NORMAL_FRAME_MAX, int(max_frames)))
    values = list(range(MUSIC_FRAME_MIN, max_frames + 1, 17))
    # 480 is supported by the existing MiniMax GUI/backend even though it is off-grid.
    if MUSIC_FRAME_MIN <= 480 <= max_frames:
        values.append(480)
    return sorted(set(values))


def nearest_generation_frames(required_seconds: float, max_frames: int, prefer_longer: bool = True) -> int:
    """Choose a valid MiniMax frame count for a required amount of source time.

    Prefer a duration that is at least as long as requested. If the request exceeds
    the user's max, return the maximum and let the planner split the edit interval.
    """
    grid = minimax_frame_grid(max_frames)
    if not grid:
        return MUSIC_FRAME_MIN
    wanted = max(0.0, float(required_seconds)) * FPS
    if prefer_longer:
        for frames in grid:
            if frames + 1e-9 >= wanted:
                return frames
    return min(grid, key=lambda f: abs(float(f) - wanted))


def _clean_minimax_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_DEFAULT_ENV",
        "CONDA_PROMPT_MODIFIER",
        "_CE_CONDA",
        "_CE_M",
    ):
        env.pop(key, None)
    if MINIMAX_PY.is_file():
        prefix = MINIMAX_PY.parents[1]
        env["CONDA_PREFIX"] = str(prefix)
        preferred = [prefix, prefix / "Scripts", prefix / "Library" / "bin"]
        old_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        cleaned: List[str] = []
        for part in old_parts:
            low = os.path.normcase(os.path.abspath(part))
            if os.path.normcase(str(ROOT / "environments")) in low and os.path.normcase(str(prefix)) not in low:
                continue
            cleaned.append(part)
        env["PATH"] = os.pathsep.join([str(p) for p in preferred] + cleaned)
    env["PYTHONNOUSERSITE"] = "1"
    return env


@dataclass
class Beat:
    time: float
    strength: float
    kind: str


@dataclass
class Section:
    start: float
    end: float
    kind: str


@dataclass
class AnalysisResult:
    duration: float = 0.0
    beats: List[Beat] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)


@dataclass
class LyricSegment:
    start: float
    end: float
    text: str


@dataclass
class ReferenceAsset:
    name: str
    kind: str
    path: str
    description: str = ""
    enabled: bool = True


@dataclass
class MusicShot:
    index: int
    edit_start: float
    edit_end: float
    frames: int
    generation_start: float
    generation_end: float
    trim_in: float
    lyrics: str = ""
    section: str = ""
    prompt: str = ""
    generation_prompt: str = ""  # exact prompt handed to MiniMax for latest generation
    reference_names: List[str] = field(default_factory=list)
    internal_cuts: List[float] = field(default_factory=list)  # song-absolute seconds
    output_path: str = ""
    status: str = "Planned"
    seed: int = -1

    @property
    def edit_duration(self) -> float:
        return max(0.0, self.edit_end - self.edit_start)

    @property
    def generation_duration(self) -> float:
        return self.frames / FPS


@dataclass
class MusicProject:
    version: int = 2
    use_tela: bool = False
    tela_root: str = ""
    project_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    audio_path: str = ""
    output_dir: str = ""
    output_identity: str = ""
    title: str = ""
    main_idea: str = ""
    style_theme: str = ""
    characters_subjects: str = ""
    locations_world: str = ""
    camera_choreography: str = ""
    resolution: str = "832 × 480"
    aspect: str = "16:9"
    max_frames: int = MUSIC_FRAME_DEFAULT_MAX
    head_padding: float = 0.35
    tail_padding: float = 0.45
    phrase_snap_tolerance: float = 1.25
    beat_sensitivity: int = 10
    dance_timing: bool = False
    whisper_timing_enabled: bool = True
    visible_lyric_subtitles: bool = False
    job_seed: int = -1
    random_seed_per_clip: bool = False
    subject_descriptions: Dict[str, str] = field(default_factory=dict)
    generation_reference_disabled: Dict[str, List[str]] = field(default_factory=dict)
    generation_reference_removed: Dict[str, List[str]] = field(default_factory=dict)
    use_generation_refpacks: bool = False
    use_generation_refmods: bool = False
    steps: int = 15
    cfg: float = 1.0
    shift: float = 12.0
    audio_shift: float = 3.0
    ref_image_size: str = "match"
    sage_attention: bool = False
    spectrum: bool = False
    use_hybrid_model: bool = False
    hybrid_model_path: str = ""
    vram_manager_enabled: bool = True
    vram_auto_bypass: bool = True
    # Keep the MiniMax GUI fresh-install VRAM defaults here so Music Clip Creator
    # launches Ref2VA with the same protection policy instead of only passing the
    # abbreviated --vram-manager-auto flag.
    vram_residency_engine: str = "static"
    vram_runtime_free_gb: float = 0.50
    vram_text_headroom_gb: float = 1.0
    vram_diffusion_headroom_gb: float = 1.0
    vram_offload_chunk_mb: int = 512
    vram_max_resident_weights_gb: float = 0.0
    vram_block_check_interval: int = 1
    vram_async_streams: int = 2
    vram_video_vae_reserve_gb: float = 2.0
    vram_audio_vae_reserve_gb: float = 1.0
    vram_residency_fill: bool = False
    vram_residency_target_free_gb: float = 0.50
    vram_residency_warmup_blocks: int = 2
    vram_residency_refill_interval: int = 1
    turbo_lora_path: str = ""
    turbo_lora_strength: float = 1.0
    randomize_reference_characters: bool = False
    fixed_cast_prompt_mode: bool = False
    help_avoid_duplicates: bool = False
    unlimited_random_references: bool = False
    single_character_reference_per_clip: bool = False
    reference_random_seed: int = -1
    # Snapshot of the authoritative main MiniMax GUI generation settings used for
    # this project/job. The Music Clip Creator no longer owns a second copy of
    # model/runtime controls; this is persisted only for review/reproducibility.
    generation_settings_snapshot: Dict[str, Any] = field(default_factory=dict)
    references: List[ReferenceAsset] = field(default_factory=list)
    lyrics: List[LyricSegment] = field(default_factory=list)
    analysis: AnalysisResult = field(default_factory=AnalysisResult)
    shots: List[MusicShot] = field(default_factory=list)


# ------------------------- lightweight music analysis -------------------------


def analyze_music(audio_path: str, sensitivity: int = 10) -> AnalysisResult:
    """Port of the useful lightweight RMS beat/energy analysis from Music Clip Creator."""
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found in presets/bin or PATH.")
    tmpdir = Path(tempfile.mkdtemp(prefix="fv_minimax_music_an_"))
    wav_path = tmpdir / "mono.wav"
    try:
        cp = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path, "-vn", "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le", str(wav_path)],
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("Failed to convert audio for analysis:\n" + (cp.stderr or cp.stdout or ""))

        with wave.open(str(wav_path), "rb") as wf:
            fr = wf.getframerate()
            total_frames = wf.getnframes()
            duration = total_frames / float(fr) if fr else 0.0
            win_size = max(1, int(fr * 0.05))
            values: List[float] = []
            times: List[float] = []
            read = 0
            while read < total_frames:
                n = min(win_size, total_frames - read)
                raw = wf.readframes(n)
                read += n
                if not raw:
                    break
                count = len(raw) // 2
                if not count:
                    rms = 0.0
                else:
                    samples = struct.unpack("<" + "h" * count, raw)
                    acc = sum((s / 32768.0) ** 2 for s in samples)
                    rms = math.sqrt(acc / count)
                values.append(rms)
                times.append(read / float(fr))

        if not values:
            raise RuntimeError("Audio analysis produced no samples.")
        max_v = max(values) or 1.0
        norm = [v / max_v for v in values]
        mean = sum(norm) / len(norm)
        std = math.sqrt(sum((v - mean) ** 2 for v in norm) / len(norm))
        sens = max(0.0, min(20.0, float(sensitivity)))
        if sens <= 10.0:
            frac = (10.0 - sens) / 10.0
            scale = 1.0 + (frac ** 1.75) * 2.60
        else:
            frac = (sens - 10.0) / 10.0
            scale = 1.0 - (frac ** 1.20) * 0.42
        scale = max(0.55, min(3.60, scale))
        beat_thr = mean + std * 0.7 * scale
        major_thr = mean + std * 1.4 * scale

        beats: List[Beat] = []
        last_peak = -9999
        min_dist = max(1, int(0.15 / 0.05))
        for i in range(1, len(norm) - 1):
            v = norm[i]
            if v < beat_thr or not (v >= norm[i - 1] and v >= norm[i + 1]):
                continue
            if i - last_peak < min_dist:
                if beats and v > beats[-1].strength:
                    beats[-1] = Beat(times[i], v, "major" if v >= major_thr else "minor")
                    last_peak = i
                continue
            beats.append(Beat(times[i], v, "major" if v >= major_thr else "minor"))
            last_peak = i
        beats.sort(key=lambda b: b.time)

        win1 = max(1, int(1.0 / 0.05))
        e_vals: List[float] = []
        e_times: List[float] = []
        for i in range(0, len(norm), win1):
            chunk = norm[i : i + win1]
            if chunk:
                e_vals.append(sum(chunk) / len(chunk))
                e_times.append(i * 0.05)
        if not e_vals:
            e_vals, e_times = [mean], [0.0]
        e_mean = sum(e_vals) / len(e_vals)
        e_std = math.sqrt(sum((v - e_mean) ** 2 for v in e_vals) / len(e_vals))
        low_thr, high_thr = e_mean - 0.4 * e_std, e_mean + 0.4 * e_std
        raw_sections: List[Section] = []
        cur_kind: Optional[str] = None
        cur_start = 0.0
        for t, value in zip(e_times, e_vals):
            kind = "intro_or_break" if value < low_thr else ("chorus_or_drop" if value > high_thr else "verse_or_mid")
            if cur_kind is None:
                cur_kind, cur_start = kind, t
            elif kind != cur_kind:
                raw_sections.append(Section(cur_start, t, cur_kind))
                cur_kind, cur_start = kind, t
        if cur_kind is not None:
            raw_sections.append(Section(cur_start, duration, cur_kind))
        labelled: List[Section] = []
        chorus_seen = False
        for idx, section in enumerate(raw_sections):
            if idx == 0:
                kind = "intro"
            elif section.kind == "chorus_or_drop":
                kind = "chorus" if not chorus_seen else "drop"
                chorus_seen = True
            elif section.kind == "intro_or_break":
                kind = "break"
            else:
                kind = "verse"
            labelled.append(Section(section.start, section.end, kind))
        if labelled:
            labelled[-1] = Section(labelled[-1].start, labelled[-1].end, "outro")
        return AnalysisResult(duration=duration, beats=beats, sections=labelled)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------ shot planning -------------------------------


def _section_at(t: float, sections: Sequence[Section]) -> str:
    for section in sections:
        if section.start - 1e-6 <= t < section.end + 1e-6:
            return section.kind
    return "unknown"


def _lyrics_overlapping(start: float, end: float, lyrics: Sequence[LyricSegment]) -> str:
    parts: List[str] = []
    for seg in lyrics:
        if max(start, seg.start) < min(end, seg.end):
            text = re.sub(r"\s+", " ", seg.text or "").strip()
            if text:
                parts.append(text)
    return " ".join(parts).strip()


def _nearest_beat(target: float, beats: Sequence[Beat], tolerance: float = 0.75) -> float:
    candidates = [b.time for b in beats if abs(b.time - target) <= tolerance]
    if not candidates:
        return target
    return min(candidates, key=lambda x: abs(x - target))


def _choose_next_instrumental_boundary(
    cursor: float,
    hard_limit: float,
    sections: Sequence[Section],
    beats: Sequence[Beat],
    project: MusicProject,
    max_frames: int,
) -> float:
    """Choose an instrumental edit from the detected musical grid.

    Instrumental planning must not be duration packing.  The detector's beat grid
    is the timing skeleton: low-energy passages span more beats, high-energy
    passages span fewer, and strong/major accents plus analysed section boundaries
    are preferred as the actual cut.  Only *after* this returns does the normal
    MiniMax frame-grid code choose enough generation frames to cover the edit.
    """
    valid_lengths = _valid_edit_lengths(cursor, project, max_frames)
    if not valid_lengths:
        return hard_limit

    min_edit = max(1.5, valid_lengths[0][0])
    max_edit = max(min_edit, min(hard_limit - cursor, valid_lengths[-1][0]))
    if max_edit <= min_edit + 0.05:
        return min(hard_limit, cursor + max_edit)

    ordered = sorted(
        [b for b in beats if math.isfinite(float(getattr(b, "time", 0.0) or 0.0))],
        key=lambda b: float(getattr(b, "time", 0.0) or 0.0),
    )
    usable_beats = [b for b in ordered if cursor + 0.02 < float(b.time) <= hard_limit + 1e-6]

    # Weak/no beat detection: use a real analysed section boundary if available,
    # otherwise fall back to a medium clip rather than the previous maximum pack.
    if len(ordered) < 2 or not usable_beats:
        structural = sorted({
            float(t)
            for sec in sections
            for t in (sec.start, sec.end)
            if cursor + min_edit <= float(t) <= hard_limit + 1e-6
        })
        if structural:
            return structural[0]
        return min(hard_limit, cursor + min(max_edit, max(min_edit, 6.5)))

    # Estimate the useful musical pulse from detected beat spacing.  Ignore very
    # tiny duplicate peaks and huge gaps so a breakdown does not corrupt the BPM.
    intervals = []
    for a, b in zip(ordered, ordered[1:]):
        dt = float(b.time) - float(a.time)
        if 0.22 <= dt <= 1.50:
            intervals.append(dt)
    if intervals:
        intervals.sort()
        beat_interval = intervals[len(intervals) // 2]
    else:
        beat_interval = 0.50

    # Local energy comes from the strength of the *actual forthcoming beats*, not
    # from a fixed shot-duration ratio.  This makes a rise/drop shorten the next
    # shot while quieter stretches naturally breathe longer.
    strengths_all = [max(0.0, float(getattr(b, "strength", 0.0) or 0.0)) for b in ordered]
    peak_strength = max(strengths_all) if strengths_all else 1.0
    peak_strength = peak_strength or 1.0
    local = [
        max(0.0, float(getattr(b, "strength", 0.0) or 0.0)) / peak_strength
        for b in usable_beats
        if float(b.time) <= min(hard_limit, cursor + 8.0)
    ]
    local_energy = (sum(local) / len(local)) if local else 0.5

    section = _section_at(cursor + 0.05, sections)
    # Beat counts are deliberately different by musical role. At ~120 BPM these
    # correspond roughly to 5-10 second edits, comfortably inside H3's limits.
    base_beats = {
        "intro": 18,
        "break": 18,
        "verse": 15,
        "chorus": 12,
        "drop": 10,
        "outro": 17,
    }.get(section, 15)
    if local_energy >= 0.76:
        base_beats -= 2
    elif local_energy >= 0.62:
        base_beats -= 1
    elif local_energy <= 0.36:
        base_beats += 3
    elif local_energy <= 0.48:
        base_beats += 1
    target_beats = max(8, min(22, int(base_beats)))

    # Important section entries are first-class cuts.  Prefer one when it lands in
    # the useful musical window instead of marching through a fixed beat count.
    min_end = cursor + min_edit
    structural = []
    for sec in sections:
        for t in (sec.start, sec.end):
            t = float(t)
            if min_end <= t <= hard_limit + 1e-6:
                structural.append(t)
    structural = sorted(set(structural))

    # Enumerate actual beat candidates and count beats from this shot's start.
    candidates = []
    count = 0
    prev_strength = None
    for beat in usable_beats:
        t = float(beat.time)
        if t < min_end - 1e-6:
            continue
        count += 1
        duration = t - cursor
        if duration > max_edit + 0.05:
            break
        strength = max(0.0, float(getattr(beat, "strength", 0.0) or 0.0)) / peak_strength
        kind = str(getattr(beat, "kind", "") or "").lower()
        novelty = abs(strength - prev_strength) if prev_strength is not None else 0.0
        prev_strength = strength

        # Prefer the musically appropriate beat count, but allow a nearby strong
        # accent to win. This is what creates genuine variable shot lengths.
        beat_error = abs(count - target_beats)
        score = beat_error * 0.19
        score -= strength * 0.85
        score -= novelty * 0.45
        if kind == "major":
            score -= 1.15
        # Do not drift to the hard maximum just because it exists.
        if t >= hard_limit - 0.18:
            score += 1.10
        candidates.append((score, t, count, strength, kind))

    if structural:
        # Section boundaries get a large priority bonus, but only when the shot is
        # not absurdly short. This preserves drops/breaks even if they interrupt a
        # normal 12/16-beat grouping.
        for t in structural:
            duration = t - cursor
            approx_beats = max(1, int(round(duration / max(0.001, beat_interval))))
            if duration < min_edit - 1e-6 or duration > max_edit + 0.05:
                continue
            beat_error = abs(approx_beats - target_beats)
            candidates.append((beat_error * 0.13 - 1.65, t, approx_beats, 1.0, "section"))

    if candidates:
        return min(candidates, key=lambda item: (item[0], item[1]))[1]

    # Last resort: stay on a detected beat near a section/energy-derived beat count.
    wanted = cursor + target_beats * beat_interval
    in_range = [b for b in usable_beats if min_end <= float(b.time) <= hard_limit + 1e-6]
    if in_range:
        return min(in_range, key=lambda b: abs(float(b.time) - wanted)).time
    return min(hard_limit, cursor + min(max_edit, max(min_edit, 6.5)))

def _dance_grid(beats: Sequence[Beat]) -> Tuple[float, float]:
    """Estimate a steady dance pulse and phase from RMS peaks, not peak count."""
    peaks = sorted((float(b.time), max(0.01, float(b.strength))) for b in beats
                   if math.isfinite(float(b.time)))
    if len(peaks) < 4:
        return 0.0, 0.0
    # Search 85–180 BPM; tolerate missed kicks and offbeat peaks. Prefer the
    # stronger events and a typical dance tempo only as a weak tie-breaker.
    peaks = peaks[:2400]
    total = sum(w for _, w in peaks)
    best = None
    for bpm in range(850, 1801):
        period = 600.0 / bpm
        x = sum(w * math.cos(2 * math.pi * t / period) for t, w in peaks)
        y = sum(w * math.sin(2 * math.pi * t / period) for t, w in peaks)
        coherence = math.hypot(x, y) / total
        score = coherence - 0.035 * abs(bpm / 10 - 125) / 55
        if best is None or score > best[0]:
            best = (score, period, math.atan2(y, x) * period / (2 * math.pi), coherence)
    if best is None or best[3] < 0.20:
        return 0.0, 0.0
    return best[1], best[2] % best[1]


def _choose_next_dance_boundary(cursor: float, hard_limit: float,
                                project: MusicProject, grid: Tuple[float, float],
                                lyric_bounds: Sequence[float],
                                recent_frames: Sequence[int] = ()) -> float:
    period, phase = grid
    if period <= 0:
        return _choose_next_instrumental_boundary(cursor, hard_limit,
            project.analysis.sections, project.analysis.beats, project, project.max_frames)
    if hard_limit >= project.analysis.duration - 0.001 and project.analysis.duration > 0:
        if hard_limit - cursor <= 4 * period:
            return hard_limit
    # Keep a single track-wide pulse phase; do not restart the beat count after
    # each clip. The initial partial beat is aligned to the inferred pulse.
    start_tick = round((cursor - phase) / period)
    section = _section_at(cursor + 0.05, project.analysis.sections)
    preferred = {"intro": 16, "break": 16, "verse": 8, "chorus": 8,
                 "drop": 8, "outro": 16}.get(section, 8)
    bounds = [float(t) for sec in project.analysis.sections for t in (sec.start, sec.end)]
    padding = min(cursor, project.head_padding) + project.tail_padding
    choices = []
    # Powers of two are preferences, not exclusive choices. Six, ten and
    # twelve beats are useful when a full phrase cannot fit the frame budget.
    counts = range(2, max(2, int((hard_limit - cursor) / period) + 2) + 1, 2)
    peak = max((float(b.strength) for b in project.analysis.beats), default=1.0) or 1.0
    local = [float(b.strength) / peak for b in project.analysis.beats
             if cursor <= b.time <= cursor + 4 * period]
    energy = sum(local) / len(local) if local else 0.5
    preferred = preferred * (0.78 if energy >= 0.76 else 1.15 if energy <= 0.36 else 1.0)
    # Fit the preference to the available budget without forcing the maximum.
    preferred = min(preferred, max(2.0, (hard_limit - cursor) / period * 0.82))
    for count in counts:
        end = phase + (start_tick + count) * period
        if not cursor + 1.25 < end <= hard_limit + 1e-7:
            continue
        frames = nearest_generation_frames(end - cursor + padding, project.max_frames)
        score = abs(math.log2(count / preferred))
        if count not in (2, 4, 8, 16, 32):
            score += 0.24
        # Favor musically meaningful alternatives over repetitive shot lengths.
        score += sum(0.48 if f == frames else 0.0 for f in recent_frames[-3:])
        if any(abs(end - t) <= period * 0.5 for t in bounds):
            score -= 0.65
        if project.whisper_timing_enabled and any(abs(end - t) <= period * 0.5 for t in lyric_bounds):
            score -= 0.35
        choices.append((score, end))
    if choices:
        return min(choices)[1]
    # If even a two-beat grouping cannot fit, use the last usable beat.
    tick = math.floor((hard_limit - phase) / period + 1e-8)
    end = phase + tick * period
    return end if end > cursor + 1.25 else hard_limit


def _candidate_lyric_boundaries(lyrics: Sequence[LyricSegment], duration: float) -> List[float]:
    """Cut after a completed lyric clause, not at arbitrary Whisper segment ends.

    Whisper's raw segment timestamps are transcription packaging, not punctuation.
    A segment ending with a comma, full stop, question mark or exclamation mark
    is a candidate. With no punctuation, only a clear vocal gap can qualify.
    The clip-duration safety fallback is handled by _choose_next_lyric_boundary.
    """
    vals = {max(0.0, duration)}
    clean = [(seg, _clean_whisper_lyric_text(seg.text)) for seg in lyrics]
    clean = [(seg, txt) for seg, txt in clean if txt]
    for i, (seg, text) in enumerate(clean):
        if not 0 < seg.end < duration:
            continue
        punctuated = bool(re.search(r"[,;.!?][\"'’)]*$", text.strip()))
        next_start = clean[i + 1][0].start if i + 1 < len(clean) else duration
        meaningful_pause = next_start - seg.end >= 0.48
        if punctuated or meaningful_pause:
            vals.add(round(seg.end, 3))
    return sorted(vals)


def _candidate_lyric_starts(lyrics: Sequence[LyricSegment], duration: float) -> List[float]:
    vals = set()
    for seg in lyrics:
        if 0.0 < seg.start < duration:
            vals.add(round(seg.start, 3))
    return sorted(vals)


def _valid_edit_lengths(cursor: float, project: MusicProject, max_frames: int) -> List[Tuple[float, int]]:
    """Map valid H3 frame counts to the edit length they can safely cover here."""
    generation_start = max(0.0, cursor - project.head_padding)
    trim_in = cursor - generation_start
    out: List[Tuple[float, int]] = []
    for frames in minimax_frame_grid(max_frames):
        edit_len = frames / FPS - trim_in - project.tail_padding
        if edit_len > 1.20:
            out.append((edit_len, frames))
    return out


def _choose_next_lyric_boundary(
    cursor: float,
    hard_limit: float,
    lyric_ends: Sequence[float],
    lyric_starts: Sequence[float],
    section_bounds: Sequence[float],
    beats: Sequence[Beat],
    project: MusicProject,
    max_frames: int,
) -> float:
    """Choose a physical cut with lyric line endings as the timing skeleton.

    Priority is deliberately different from the old duration-packing planner:
      1. lyric line end that is already close to a valid MiniMax frame duration
      2. other lyric line ends that can be covered by a valid duration and trimmed
      3. section boundaries / lyric starts
      4. beats only as a small tie-breaker

    The song edit boundary remains authoritative; MiniMax may generate a little past
    it and final assembly trims the excess.
    """
    min_end = cursor + 1.25
    valid_lengths = _valid_edit_lengths(cursor, project, max_frames)
    if not valid_lengths:
        return hard_limit

    def frame_fit_error(end: float) -> Tuple[float, int]:
        wanted = end - cursor
        # Prefer a frame count that covers the boundary; trimming is allowed.
        covering = [(length - wanted, frames) for length, frames in valid_lengths if length + 1e-6 >= wanted]
        if not covering:
            return (999.0, max_frames)
        return min(covering, key=lambda x: x[0])

    def beat_distance(t: float) -> float:
        if not beats:
            return 9.0
        return min(abs(b.time - t) for b in beats)

    lyric_candidates = [v for v in lyric_ends if min_end < v <= hard_limit + 1e-6]
    if lyric_candidates:
        scored = []
        for value in lyric_candidates:
            excess, frames = frame_fit_error(value)
            if excess >= 998.0:
                continue
            # Near-grid lyric endings are the jackpot.  Otherwise still prefer a
            # lyric ending and trim the generation overrun rather than crossing it.
            near_grid = 0 if excess <= 0.35 else 1
            # Prefer useful clip lengths over tiny fragments, then smaller trim.
            short_penalty = max(0.0, 4.0 - (value - cursor))
            scored.append((short_penalty, near_grid, excess, beat_distance(value), -value, value, frames))
        if scored:
            return min(scored)[5]

    # No usable lyric ending before the current H3 limit. Use meaningful structural
    # boundaries before falling back to pure duration packing.
    structural = [v for v in section_bounds if min_end < v <= hard_limit + 1e-6]
    if structural:
        candidates = []
        for value in sorted(set(structural)):
            excess, _frames = frame_fit_error(value)
            if excess < 998.0:
                candidates.append((excess, beat_distance(value), -value, value))
        if candidates:
            return min(candidates)[3]

    return hard_limit


def _assign_random_clip_seeds(shots: Sequence[MusicShot]) -> None:
    """Assign distinct seeds to unset shots without changing saved/manual seeds."""
    used = {shot.seed for shot in shots if shot.seed >= 0}
    rng = random.SystemRandom()
    for shot in shots:
        if shot.seed >= 0:
            continue
        seed = rng.randint(1, 99_000_000)
        while seed in used:
            seed = rng.randint(1, 99_000_000)
        shot.seed = seed
        used.add(seed)


def build_shot_plan(project: MusicProject) -> List[MusicShot]:
    duration = float(project.analysis.duration or probe_duration(project.audio_path))
    if duration <= 0.05:
        raise RuntimeError("Could not determine song duration.")

    max_frames = max(MUSIC_FRAME_MIN, int(project.max_frames))
    max_gen_seconds = max_frames / FPS
    usable_edit_max = max(1.5, max_gen_seconds - project.head_padding - project.tail_padding)
    target_edit = usable_edit_max * 0.90
    lyrics = list(project.lyrics)
    use_lyric_timing = bool(project.whisper_timing_enabled and lyrics)
    lyric_bounds = _candidate_lyric_boundaries(lyrics, duration)
    lyric_starts = _candidate_lyric_starts(lyrics, duration)
    section_bounds = sorted({round(s.start, 3) for s in project.analysis.sections} | {round(s.end, 3) for s in project.analysis.sections})

    edit_ranges: List[Tuple[float, float]] = []
    cursor = 0.0
    dance_recent_frames: List[int] = []
    dance_grid = _dance_grid(project.analysis.beats) if project.dance_timing else (0.0, 0.0)
    while cursor < duration - 0.04:
        hard_limit = min(duration, cursor + usable_edit_max)
        target = min(duration, cursor + target_edit)
        if project.dance_timing and dance_grid[0] > 0:
            end = _choose_next_dance_boundary(cursor, hard_limit, project, dance_grid, lyric_bounds, dance_recent_frames)
            # Never extend a dance edit beyond its generation budget.
            end = min(hard_limit, end)
            if duration <= hard_limit + 1e-7 and duration - end < 1.25:
                end = duration
        elif use_lyric_timing:
            end = _choose_next_lyric_boundary(
                cursor, hard_limit, lyric_bounds, lyric_starts, section_bounds,
                project.analysis.beats, project, max_frames
            )
        else:
            # Instrumental/default mode: music chooses the physical cut first.
            # MiniMax frame fitting happens afterwards when the shot is constructed.
            end = _choose_next_instrumental_boundary(
                cursor, hard_limit, project.analysis.sections, project.analysis.beats,
                project, max_frames
            )
            if end <= cursor + 1.25 or end > hard_limit + 0.05:
                end = min(hard_limit, target)
        if duration - end < 1.0 and (not project.dance_timing or duration <= hard_limit + 1e-7):
            end = duration
        if end <= cursor + 0.20:
            end = min(duration, cursor + usable_edit_max)
        if project.dance_timing:
            dance_recent_frames.append(nearest_generation_frames(
                end - cursor + min(cursor, project.head_padding) + project.tail_padding, max_frames))
        edit_ranges.append((round(cursor, 3), round(end, 3)))
        cursor = end

    # Avoid a tiny final physical clip: fold it into the previous edit interval when
    # the previous generation can still cover it. Otherwise keep it; assembly is best effort.
    if len(edit_ranges) >= 2 and edit_ranges[-1][1] - edit_ranges[-1][0] < 1.25:
        prev = edit_ranges[-2]
        merged = (prev[0], edit_ranges[-1][1])
        needed = merged[1] - merged[0] + project.head_padding + project.tail_padding
        if needed <= max_gen_seconds + 0.05:
            edit_ranges[-2:] = [merged]

    shots: List[MusicShot] = []
    all_visual_boundaries = sorted(set(lyric_bounds + lyric_starts + section_bounds))
    for idx, (edit_start, edit_end) in enumerate(edit_ranges, start=1):
        generation_start = max(0.0, edit_start - project.head_padding)
        trim_in = edit_start - generation_start
        required = trim_in + (edit_end - edit_start) + project.tail_padding
        frames = nearest_generation_frames(required, max_frames, prefer_longer=True)
        generation_duration = frames / FPS
        generation_end = min(duration, generation_start + generation_duration)
        # If the requested range is too close to the song end, the audio slice may be
        # shorter than the MiniMax generation. This is allowed; final trim remains authoritative.
        internal = [
            b for b in all_visual_boundaries
            if frames >= 141 and edit_start + 0.30 < b < edit_end - 0.30
        ]
        lyric_text = _lyrics_overlapping(edit_start, edit_end, lyrics)
        section = _section_at((edit_start + edit_end) * 0.5, project.analysis.sections)
        shots.append(
            MusicShot(
                index=idx,
                edit_start=edit_start,
                edit_end=edit_end,
                frames=frames,
                generation_start=round(generation_start, 3),
                generation_end=round(generation_end, 3),
                trim_in=round(trim_in, 3),
                lyrics=lyric_text,
                section=section,
                internal_cuts=internal,
            )
        )
    if project.random_seed_per_clip:
        _assign_random_clip_seeds(shots)
    return shots


def _selected_refs_for_shot(project: MusicProject, shot: MusicShot) -> List[ReferenceAsset]:
    if _generation_reference_mode(project):
        return []
    by_name = {r.name: r for r in project.references if r.enabled and Path(r.path).is_file()}
    names = _limit_character_reference_names(project, [name for name in shot.reference_names if name in by_name], list(by_name.values()))
    return [by_name[name] for name in names if name in by_name][:9]


def _h3_picture_definition_line(ref: ReferenceAsset, picture_no: int) -> str:
    try:
        filename = Path(str(ref.path or "")).name.strip()
    except Exception:
        filename = ""
    if not filename:
        filename = (ref.name or f"reference {picture_no}").strip()
    return f"<Picture {picture_no}>: {filename}"


def _h3_ref_subject_definitions(project: MusicProject, refs: Sequence[ReferenceAsset], *, has_lyrics: bool = True) -> List[str]:
    picture_lines: List[str] = []
    subject_lines: List[str] = []
    subject_no = 0
    for picture_no, ref in enumerate(refs, 1):
        name = (ref.name or f"reference {picture_no}").strip()
        detail = re.sub(r"\s+", " ", (ref.description or "").strip())
        kind = _normalise_reference_kind(ref.kind)
        picture_lines.append(_h3_picture_definition_line(ref, picture_no))
        if kind == "Picture / Composition anchor":
            continue
        subject_no += 1
        if kind == "Character":
            purpose = "reusable character/person"
        elif kind == "Background / Location":
            purpose = "reusable background/location environment"
        elif kind == "Object / Prop":
            purpose = "reusable object/prop"
        elif kind == "Style / Mood":
            purpose = "reusable visual style/mood reference"
        else:
            purpose = "reusable referenced subject"
        text = f"<Subject {subject_no}> is {name}, the {purpose} defined by <Picture {picture_no}>."
        if detail:
            text += f" Purpose/details: {detail}."
        subject_lines.append(text)
    lines: List[str] = []
    lines.extend(picture_lines)
    if picture_lines and subject_lines:
        lines.append("")
    lines.extend(subject_lines)
    if project.characters_subjects.strip():
        lines.append(
            "Project reference-purpose details: "
            + re.sub(r"\s+", " ", project.characters_subjects.strip())
            + ". Apply these named roles, outfit/prop rules, environment rules and continuity details to the matching references above."
        )
    if has_lyrics:
        lines.append(
            "<Audio 1> is the supplied song segment for this shot. It is the authoritative music/performance source for vocals, lyrics, rhythm, beat, timing and continuity."
        )
    else:
        lines.append(
            "<Audio 1> is the supplied instrumental song segment for this shot. It is the authoritative audio source for rhythm, beat, timing, continuity and musical energy. It contains no requested vocal performance."
        )
    return lines


def _h3_reference_labels(refs: Sequence[ReferenceAsset]) -> Dict[str, List[Tuple[int, int, ReferenceAsset]]]:
    """Return H3 labels grouped by semantic role.

    Tuple format is ``(subject_no, picture_no, ref)``. Composition anchors have a
    subject number of 0 because they remain standalone <Picture N> references.
    """
    groups: Dict[str, List[Tuple[int, int, ReferenceAsset]]] = {
        "characters": [],
        "backgrounds": [],
        "objects": [],
        "styles": [],
        "others": [],
        "pictures": [],
    }
    subject_no = 0
    for picture_no, ref in enumerate(refs, 1):
        kind = _normalise_reference_kind(ref.kind)
        if kind == "Picture / Composition anchor":
            groups["pictures"].append((0, picture_no, ref))
            continue
        subject_no += 1
        item = (subject_no, picture_no, ref)
        if kind == "Character":
            groups["characters"].append(item)
        elif kind == "Background / Location":
            groups["backgrounds"].append(item)
        elif kind == "Object / Prop":
            groups["objects"].append(item)
        elif kind == "Style / Mood":
            groups["styles"].append(item)
        else:
            groups["others"].append(item)
    return groups


def _creative_pool_items(value: str, *, allow_commas: bool = False) -> List[str]:
    """Parse alternative creative options without merging a comma-separated pool.

    For location/camera fields, commas are separators, including when individual
    options contain words like "through", "from", or "to the".  A comma followed
    by a continuation clause ("then ...", "while ...", etc.) stays within one
    choreography instruction.  Newlines, semicolons and pipes always separate.
    """
    raw = str(value or "").strip()
    if not raw:
        return []

    segments = re.split(r"[\r\n;|]+", raw)
    parts: List[str] = []
    for segment in segments:
        segment = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", segment).strip()
        if not segment:
            continue
        if not allow_commas or "," not in segment:
            parts.append(segment)
            continue

        comma_parts = [part.strip() for part in segment.split(",") if part.strip()]
        # "Pan left, then tilt up" is a single sequential camera instruction.
        # Detect the continuation *after the comma*, not anywhere in the pool:
        # "a tunnel through the sea, a rooftop" denotes TWO locations.
        continuation = re.compile(r"^(?:and\s+then|then|while|before|after|followed\s+by)\b", re.I)
        for candidate in comma_parts:
            if parts and continuation.match(candidate):
                parts[-1] += ", " + candidate
            else:
                parts.append(candidate)

    out: List[str] = []
    seen = set()
    for part in parts:
        clean = re.sub(r"\s+", " ", part).strip(" .")
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def _creative_pool_choice(value: str, shot_index: int, *, allow_commas: bool = False) -> Tuple[str, int]:
    """Return this shot's option and the total pool size, rotating before reuse."""
    items = _creative_pool_items(value, allow_commas=allow_commas)
    if not items:
        return "", 0
    idx = max(0, int(shot_index or 1) - 1) % len(items)
    return items[idx], len(items)


def _shot_needs_dance_action(project: MusicProject, shot: MusicShot) -> bool:
    """An empty Whisper clip, or explicit instrumental mode, gets dance direction."""
    return not project.lyrics or not _clean_whisper_lyric_text(shot.lyrics or "").strip()


def _apply_instrumental_dance_action(project: MusicProject, shot: MusicShot, prompt: str) -> str:
    """Adjust the scene only; leave references, subject definitions and manual edits intact."""
    if not _shot_needs_dance_action(project, shot):
        return prompt
    lines = prompt.split("\n")
    in_scene = False
    scene_header = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "[SCENE DESCRIPTION]":
            in_scene = True
            scene_header = i
            continue
        if in_scene and stripped.startswith("[") and stripped.endswith("]") and not re.match(r"\[shot\s+\d+", stripped, re.IGNORECASE):
            break
        if in_scene and re.search(r"\bdance action\b", line, re.IGNORECASE):
            return prompt
        if in_scene and re.search(r"\bnatural action\b", line, re.IGNORECASE):
            lines[i] = re.sub(r"\bnatural action\b", "natural dance action", line, count=1, flags=re.IGNORECASE)
            return "\n".join(lines)
    if scene_header >= 0:
        lines.insert(scene_header + 1, "Create energetic, natural dance action driven by the music in the referenced environment.")
    return "\n".join(lines)


def _build_structured_music_prompt(project: MusicProject, shot: MusicShot, selected_refs: Sequence[ReferenceAsset]) -> str:
    """Structured MiniMax music prompt using the fixed six-block order only.
    Creative shot direction lives inside [SCENE DESCRIPTION].
    """
    refs = list(selected_refs)[:9]
    groups = _h3_reference_labels(refs)
    pictures = [_h3_picture_definition_line(ref, i) for i, ref in enumerate(refs, 1)]
    subjects = []
    for group_name, entries in groups.items():
        for no, picture_no, ref in entries:
            if no == 0:
                continue
            # A supplied description defines the subject's role/identity first.
            # File names belong only in [REFERENCE IMAGES], not in [SUBJECTS].
            detail = re.sub(r"\s+", " ", (ref.description or "").strip()).rstrip(" \t.,;:!?")
            if group_name == "characters":
                fallback = "The person"
                retention = "Preserve their exact face, hairstyle, outfit and proportions."
            elif group_name == "backgrounds":
                fallback = "The environment"
                retention = "Preserve its physical layout, lighting, furniture and architecture; it is the scene location."
            elif group_name == "objects":
                fallback = "The physical object"
                retention = "Preserve its recognizable appearance and physical characteristics."
            elif group_name == "styles":
                fallback = "The visual style"
                retention = "Preserve the reference's visual characteristics."
            else:
                fallback = "The reference"
                retention = "Preserve its recognizable visual characteristics."
            if detail:
                sentence = f"<Subject {no}>: {detail}, shown in <Picture {picture_no}>. {retention}"
            else:
                sentence = f"<Subject {no}>: {fallback} shown in <Picture {picture_no}>. {retention}"
            subjects.append((no, sentence))
    subjects.sort(key=lambda item: item[0])

    story, _ = _creative_pool_choice(project.main_idea, shot.index, allow_commas=False)
    location, _ = _creative_pool_choice(project.locations_world, shot.index, allow_commas=True)
    camera, _ = _creative_pool_choice(project.camera_choreography, shot.index, allow_commas=True)
    style = re.sub(r"\s+", " ", (project.style_theme or "").strip()).strip(" .")
    creative = re.sub(r"\s+", " ", (project.characters_subjects or "").strip()).strip(" .")
    char_nums = [n for n, _, _ in groups["characters"]]
    room_nums = [n for n, _, _ in groups["backgrounds"]]
    obj_nums = [n for n, _, _ in groups["objects"]]
    style_nums = [n for n, _, _ in groups["styles"]]
    anchors = [pic for _, pic, _ in groups["pictures"]]
    fmt = lambda ns: ", ".join(f"<Subject {n}>" for n in ns)

    out = [
        "[REFERENCE IMAGES]", *pictures,
        "", "[SUBJECTS]", *(line for _, line in subjects),
        "", "[SELECTED VISUAL STYLE LOCK]"
    ]
    if style:
        out.append(style + ".")
    else:
        out.append("Photorealistic live-action cinematic music video. Real human skin texture, natural facial motion, physically believable lighting, consistent reference identity and coherent camera perspective.")
    if creative:
        out.append("Creative direction: " + creative + ".")

    avoid_duplicates = bool(getattr(project, "help_avoid_duplicates", False))
    out += ["", "[SCENE DESCRIPTION]"]
    if room_nums and not avoid_duplicates:
        out.append(f"The entire sequence takes place in {fmt(room_nums)}. The referenced location supplies the real walls, floor, depth and environmental lighting in each camera view.")
    elif location:
        out.append("Location: " + location.strip().rstrip(".") + ".")
    else:
        if style:
            out.append("A coherent setting appropriate to the selected visual style and references.")
        else:
            out.append("A consistent, physically believable setting appropriate to the chosen visual references.")
    if char_nums and not avoid_duplicates:
        out.append(f"The referenced characters are {fmt(char_nums)}, retaining their own referenced appearances and positions.")
    if obj_nums and not avoid_duplicates:
        out.append(f"Use {fmt(obj_nums)} as referenced physical objects or props in the scene.")
    if style_nums and not avoid_duplicates:
        out.append(f"Use {fmt(style_nums)} as visual mood references.")
    if anchors and not avoid_duplicates:
        out.append("Use " + ", ".join(f"<Picture {n}>" for n in anchors) + " as framing/composition guidance.")
    if location and room_nums and not avoid_duplicates:
        out.append("Scene direction: " + location.strip().rstrip(".") + ".")
    if story:
        out.append(story.strip().rstrip(".") + ".")
    else:
        if style:
            out.append("Create energetic action driven by the music, consistent with the selected visual style.")
        else:
            out.append("Create energetic, natural action driven by the music in the referenced environment.")
    if camera:
        out.append("Camera choreography: " + camera.strip().rstrip(".") + ".")
    out.append("The recorded music in <Audio 1> is the sole authority for vocal syllables, pauses and timing. Visible mouth movements, when present, follow the actual audio rather than written lyrics. Keep movement and camera action active through the final frame.")

    out += [
        "", "[overall_soundscape:]",
        "Only natural incidental sounds appropriate to the physical scene, kept secondary to the music.",
        "", "[non_diegetic_music:]",
        "<Audio 1>: the original supplied music segment, preserved continuously at its exact timing."
    ]
    return _apply_instrumental_dance_action(project, shot, "\n".join(out))


def build_fixed_cast_prompt(project: MusicProject, shot: MusicShot, selected_refs: Sequence[ReferenceAsset]) -> str:
    return _build_structured_music_prompt(project, shot, selected_refs)


def build_h3_reference_prompt(project: MusicProject, shot: MusicShot, selected_refs: Sequence[ReferenceAsset]) -> str:
    return _build_structured_music_prompt(project, shot, selected_refs)


def _enforce_short_clip_continuity(shot: MusicShot, prompt: str) -> str:
    """Short generations must remain one continuous shot, including restored plans."""
    if shot.frames >= 141:
        return prompt
    shot.internal_cuts = []
    instruction = "One continuous camera shot throughout the entire clip. No hard cuts, shot changes or scene transitions."
    if instruction in prompt:
        return prompt
    header = re.search(r"(?im)^\[SCENE DESCRIPTION\][ \t]*$", prompt)
    if header:
        return prompt[:header.end()] + "\n" + instruction + prompt[header.end():]
    return prompt.rstrip() + "\n\n" + instruction


def build_default_prompt(project: MusicProject, shot: MusicShot) -> str:
    prompt = build_h3_reference_prompt(project, shot, _selected_refs_for_shot(project, shot))
    if _generation_reference_mode(project):
        try:
            mode, paths, _ = _selected_generation_assets(project, shot)
            prompt = _apply_generation_cast_direction(project, shot, prompt, mode, paths)
            prompt = _insert_generation_descriptions(project, mode, paths, prompt)
        except (ValueError, OSError, KeyError):
            # Queue validation reports missing or invalid selections explicitly.
            pass
    return _enforce_short_clip_continuity(shot, prompt)


def _migrate_saved_creative_pool_prompt(project: MusicProject, shot: MusicShot, saved_prompt: str) -> str:
    """Repair stale Director prompts that embedded whole location/camera option pools.

    Director edits remain authoritative.  We therefore do not rebuild a saved prompt.
    Instead, only the exact Creative-brief pool text is replaced when that complete
    pool is still present in the saved prompt.  A manually edited/simplified location
    or camera instruction is left untouched.
    """
    prompt = str(saved_prompt or "")
    if not prompt:
        return prompt

    location_items = _creative_pool_items(project.locations_world, allow_commas=True)
    if len(location_items) > 1:
        selected_location, _ = _creative_pool_choice(project.locations_world, shot.index, allow_commas=True)
        raw_location = re.sub(r"\s+", " ", str(project.locations_world or "").strip())
        # The old broken parser stripped terminal spaces/periods before the builder
        # re-added sentence punctuation, so accept both the raw form and that form.
        location_candidates = [raw_location, raw_location.strip(" .")]
        for candidate in sorted({x for x in location_candidates if x}, key=len, reverse=True):
            if candidate in prompt:
                prompt = prompt.replace(candidate, selected_location, 1)
                break

    camera_items = _creative_pool_items(project.camera_choreography, allow_commas=True)
    if len(camera_items) > 1:
        selected_camera, _ = _creative_pool_choice(project.camera_choreography, shot.index, allow_commas=True)
        raw_camera = re.sub(r"\s+", " ", str(project.camera_choreography or "").strip())
        camera_candidates = [raw_camera, raw_camera.strip(" .")]
        for candidate in sorted({x for x in camera_candidates if x}, key=len, reverse=True):
            if candidate in prompt:
                prompt = prompt.replace(candidate, selected_camera, 1)
                break

    return prompt


def _apply_duplicate_avoidance(project: MusicProject, prompt: str) -> str:
    """Keep references/subject definitions; omit subject callouts in scene/shots.

    Applies to saved Director prompts as well as newly built prompts. Preserve
    manually edited lines that do not contain reference subject markers.
    """
    if _generation_reference_mode(project) or not bool(getattr(project, "help_avoid_duplicates", False)):
        return prompt
    lines = prompt.split("\n")
    in_scene = False
    result = []
    for line in lines:
        stripped = line.strip()
        if stripped == "[SCENE DESCRIPTION]":
            in_scene = True
        elif stripped.startswith("[") and stripped.endswith("]") and stripped != "[SCENE DESCRIPTION]":
            # Shot directions may use [shot ...] inside the scene block.
            if not re.match(r"\[shot\s+\d+", stripped, re.IGNORECASE):
                in_scene = False
        if in_scene and (re.search(r"<Subject\s+\d+>", line, re.IGNORECASE) or
                         re.search(r"^Use\s+<Picture\s+\d+>.*as framing/composition guidance\.", stripped, re.IGNORECASE)):
            continue
        result.append(line)
    return "\n".join(result)


def build_generation_prompt(project: MusicProject, shot: MusicShot, selected_refs: List[ReferenceAsset]) -> str:
    """Return the exact Director prompt for generation when one exists.

    The Director prompt editor is authoritative.  Rebuilding the prompt here from the
    project Idea/Story box used to silently discard manual Director edits on retry and
    recreate, which could re-introduce story text the user had explicitly removed.
    Only legacy/restored shots with no saved Director prompt are rebuilt automatically.
    """
    saved_prompt = (shot.prompt or "").strip()
    if saved_prompt:
        migrated_prompt = _apply_instrumental_dance_action(project, shot, _apply_duplicate_avoidance(project, _migrate_saved_creative_pool_prompt(project, shot, saved_prompt)))
        migrated_prompt = _enforce_short_clip_continuity(shot, migrated_prompt)
        if migrated_prompt != saved_prompt:
            # Persist the repaired prompt so the Director view, retries, queue sidecar
            # and subsequent saves all agree on the exact prompt used for generation.
            shot.prompt = migrated_prompt
        return migrated_prompt
    prompt = _apply_instrumental_dance_action(project, shot, _apply_duplicate_avoidance(project, build_h3_reference_prompt(project, shot, selected_refs)))
    prompt = _enforce_short_clip_continuity(shot, prompt)
    shot.prompt = prompt
    return prompt



def _randomized_character_reference_names(project: MusicProject, shot: MusicShot, enabled: Sequence[ReferenceAsset]) -> List[str]:
    """Return a stable per-shot random Character subset.

    Normal random mode keeps the established one-or-two random picks. Unlimited
    random mode treats the full Character pool as a shuffled deck: references are
    consumed across clips without repetition until every item has been used, then a
    new deterministic shuffled round begins. The saved project seed makes rebuilds
    and retries reproduce the exact same assignment.
    """
    if not bool(getattr(project, "randomize_reference_characters", False)):
        return []
    chars = [r for r in enabled if _normalise_reference_kind(r.kind) == "Character" and r.name]
    if not chars:
        return []
    single_character = bool(getattr(project, "single_character_reference_per_clip", False))
    max_count = 1 if single_character else min(2, len(chars))
    try:
        base_seed = int(getattr(project, "reference_random_seed", -1))
    except Exception:
        base_seed = -1
    if base_seed < 0:
        base_seed = random.SystemRandom().randint(0, 2_147_483_647)
        try:
            project.reference_random_seed = int(base_seed)
        except Exception:
            pass

    try:
        shot_index = max(1, int(getattr(shot, "index", 1) or 1))
    except Exception:
        shot_index = 1

    # Existing random behavior for the normal <=9-reference mode.
    if not bool(getattr(project, "unlimited_random_references", False)):
        rng = random.Random(f"{base_seed}:{shot_index}:{len(chars)}")
        count = rng.randint(1, max_count)
        names = [r.name for r in chars]
        if count >= len(names):
            rng.shuffle(names)
            return names
        return list(rng.sample(names, count))

    names = [r.name for r in chars]

    # Determine how many cards all earlier clips consumed. Counts are generated from
    # per-shot deterministic RNGs so requesting shot N never depends on call order.
    def count_for(index: int) -> int:
        if single_character or len(names) <= 1:
            return 1
        return random.Random(f"{base_seed}:count:{index}:{len(names)}").randint(1, 2)

    offset = sum(count_for(i) for i in range(1, shot_index))
    count = count_for(shot_index)

    # Build only the rounds needed for this shot. Each round contains every ref once.
    needed = offset + count
    stream: List[str] = []
    round_no = 0
    while len(stream) < needed:
        deck = list(names)
        random.Random(f"{base_seed}:round:{round_no}:{len(names)}").shuffle(deck)
        stream.extend(deck)
        round_no += 1
    return stream[offset:offset + count]


def _limit_character_reference_names(project: MusicProject, names: Sequence[str], enabled: Sequence[ReferenceAsset]) -> List[str]:
    """Limit reference usage according to the per-clip cap mode.

    Legacy field name aside, the "Use only 1 ref per clip" toggle is intended to
    mean at most one reference per role/type in a single prompt: one Character,
    one Background / Location, one Object / Prop, one Style / Mood, one Picture /
    Composition anchor, and one Other.
    """
    ordered = list(names)
    if not (bool(getattr(project, "randomize_reference_characters", False)) and bool(getattr(project, "single_character_reference_per_clip", False))):
        # Normal mode keeps the existing project/router order, de-duplicated, up to
        # the MiniMax per-shot image ceiling.
        result: List[str] = []
        for name in ordered:
            if name not in result:
                result.append(name)
            if len(result) >= 9:
                break
        return result
    kind_by_name = {r.name: _normalise_reference_kind(r.kind) for r in enabled if r.name}
    result: List[str] = []
    used_kinds: set[str] = set()
    for name in ordered:
        kind = kind_by_name.get(name, "Other")
        if kind in used_kinds:
            continue
        if name not in result:
            result.append(name)
            used_kinds.add(kind)
        if len(result) >= 9:
            break
    return result


def _randomized_single_reference_per_kind_names(project: MusicProject, shot: MusicShot, names: Sequence[str], enabled: Sequence[ReferenceAsset]) -> List[str]:
    """Pick one rotating/random reference for each represented role/type.

    This is active only when both reference randomization and the one-ref-per-type
    cap are enabled.  Each role gets its own deterministic shuffled deck, so a
    Background / Location pool cycles through every candidate before repeating.
    The saved reference_random_seed keeps rebuilds/retries reproducible.
    """
    ordered = []
    for name in names:
        if name and name not in ordered:
            ordered.append(name)
    if not (bool(getattr(project, "randomize_reference_characters", False)) and bool(getattr(project, "single_character_reference_per_clip", False))):
        return ordered

    kind_by_name = {r.name: _normalise_reference_kind(r.kind) for r in enabled if r.name}
    try:
        base_seed = int(getattr(project, "reference_random_seed", -1))
    except Exception:
        base_seed = -1
    if base_seed < 0:
        base_seed = random.SystemRandom().randint(0, 2_147_483_647)
        try:
            project.reference_random_seed = int(base_seed)
        except Exception:
            pass
    try:
        shot_index = max(1, int(getattr(shot, "index", 1) or 1))
    except Exception:
        shot_index = 1

    by_kind: Dict[str, List[str]] = {}
    kind_order: List[str] = []
    for name in ordered:
        kind = kind_by_name.get(name, "Other")
        if kind not in by_kind:
            by_kind[kind] = []
            kind_order.append(kind)
        if name not in by_kind[kind]:
            by_kind[kind].append(name)

    result: List[str] = []
    offset = shot_index - 1
    for kind in kind_order:
        candidates = by_kind[kind]
        if not candidates:
            continue
        if len(candidates) == 1:
            result.append(candidates[0])
            continue
        round_no, position = divmod(offset, len(candidates))
        deck = list(candidates)
        random.Random(f"{base_seed}:role:{kind}:round:{round_no}:{len(candidates)}").shuffle(deck)
        result.append(deck[position])
    return result


def auto_assign_references(project: MusicProject, shot: MusicShot) -> List[str]:
    """Conservative router with optional random Character references.

    Unlimited random mode may contain any number of source Character refs, but an
    individual MiniMax Ref2VA shot still receives at most nine total references.
    """
    if _generation_reference_mode(project):
        return []
    unlimited_pool = bool(getattr(project, "randomize_reference_characters", False) and getattr(project, "unlimited_random_references", False))
    source_refs = project.references if unlimited_pool else project.references[:9]
    enabled = [r for r in source_refs if r.enabled and Path(r.path).is_file()]
    randomize_chars = bool(getattr(project, "randomize_reference_characters", False))
    if not randomize_chars:
        # Fixed-cast mode: retain every enabled character/prop/style/etc. up to
        # MiniMax's nine-image limit. Location refs are alternatives, not nine
        # environments to superimpose in a single shot. Rotate locations in the
        # order shown in the reference table, deterministically per shot index.
        backgrounds = [r for r in enabled if _normalise_reference_kind(r.kind) == "Background / Location"]
        others = [r.name for r in enabled if r.name and _normalise_reference_kind(r.kind) != "Background / Location"]
        try:
            index = max(1, int(getattr(shot, "index", 1) or 1))
        except (TypeError, ValueError):
            index = 1
        active_background = backgrounds[(index - 1) % len(backgrounds)].name if backgrounds else None
        # Reserve a slot for the selected scene if a background exists.
        slots_for_others = 8 if active_background else 9
        chosen_fixed = list(dict.fromkeys(others))[:slots_for_others]
        if active_background and active_background not in chosen_fixed:
            chosen_fixed.append(active_background)
        return chosen_fixed[:9]
    blob = " ".join((shot.prompt, shot.lyrics, project.characters_subjects, project.main_idea)).lower()
    chosen: List[str] = []
    for ref in enabled:
        if ref.name and ref.name.lower() in blob:
            kind = _normalise_reference_kind(ref.kind)
            if randomize_chars and kind == "Character":
                continue
            chosen.append(ref.name)
    for ref in enabled:
        kind = _normalise_reference_kind(ref.kind)
        if kind in ("Background / Location", "Style / Mood") and ref.name not in chosen:
            chosen.append(ref.name)
    if randomize_chars:
        for name in _randomized_character_reference_names(project, shot, enabled):
            if name not in chosen:
                chosen.append(name)
    elif not any(_normalise_reference_kind(r.kind) == "Character" and r.name in chosen for r in enabled):
        chars = [r.name for r in enabled if _normalise_reference_kind(r.kind) == "Character"]
        chosen.extend(x for x in chars[:2] if x not in chosen)
    chosen = _randomized_single_reference_per_kind_names(project, shot, chosen, enabled)
    return _limit_character_reference_names(project, chosen, enabled)


# ----------------------------- worker threads ------------------------------


class FunctionWorker(QThread):
    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            result = self.fn(self.progress.emit, *self.args, **self.kwargs)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


def _analysis_task(progress, audio_path: str, sensitivity: int) -> AnalysisResult:
    progress("Analyzing music energy and beat candidates...")
    result = analyze_music(audio_path, sensitivity)
    progress(f"Analysis complete: {len(result.beats)} beat candidates, {len(result.sections)} sections.")
    return result


def _whisper_cli_path() -> Optional[Path]:
    direct = WHISPER_DIR / "whisper-cli.exe"
    if direct.is_file():
        return direct
    if WHISPER_DIR.is_dir():
        for candidate in WHISPER_DIR.rglob("whisper-cli.exe"):
            if candidate.is_file():
                return candidate
    return None


def _whisper_cpp_ready() -> bool:
    return _whisper_cli_path() is not None and WHISPER_MODEL.is_file() and WHISPER_MODEL.stat().st_size > 100_000_000


def _download_with_resume(url: str, destination: Path, label: str, progress) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, 4):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "MiniMax-H3-Music-Clip-Creator/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as response:
                code = getattr(response, "status", 200)
                append = existing > 0 and code == 206
                if not append and existing:
                    existing = 0
                total_header = response.headers.get("Content-Length")
                total = (int(total_header) + existing) if total_header and append else (int(total_header) if total_header else 0)
                mode = "ab" if append else "wb"
                done = existing
                last_report = -1
                with open(part, mode) as f:
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = int(done * 100 / total)
                            if pct >= last_report + 5:
                                last_report = pct
                                progress(f"Downloading {label}: {pct}% ({done / (1024**2):.0f}/{total / (1024**2):.0f} MiB)")
                        elif done // (64 * 1024 * 1024) != (done - len(chunk)) // (64 * 1024 * 1024):
                            progress(f"Downloading {label}: {done / (1024**2):.0f} MiB")
            if not part.is_file() or part.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded {label} is empty.")
            os.replace(str(part), str(destination))
            return destination
        except Exception as exc:
            if attempt >= 3:
                raise RuntimeError(f"Could not download {label}: {exc}") from exc
            progress(f"{label} download retry {attempt}/3...")
            time.sleep(1.0 * attempt)
    return destination


def _install_whisper_runtime(runtime_zip: Path) -> None:
    extract_dir = WHISPER_DIR / "_runtime_extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(runtime_zip, "r") as zf:
        zf.extractall(extract_dir)
    exe = next((x for x in extract_dir.rglob("whisper-cli.exe") if x.is_file()), None)
    if exe is None:
        raise RuntimeError("Downloaded whisper.cpp runtime does not contain whisper-cli.exe")
    # Current Windows releases dynamically link the DLLs beside whisper-cli.exe.
    # Flatten that runtime directory into presets/bin/whisper so the folder is portable.
    for item in exe.parent.iterdir():
        if item.is_file():
            shutil.copy2(item, WHISPER_DIR / item.name)
    shutil.rmtree(extract_dir, ignore_errors=True)
    runtime_zip.unlink(missing_ok=True)


def _download_whisper_cpp_task(progress) -> str:
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    if _whisper_cpp_ready():
        return str(WHISPER_DIR)
    progress("Downloading standalone multilingual Whisper.cpp Small model and runtime...")
    # Runtime and model are independent, so download them simultaneously. The .part
    # files are retained on interruption and HTTP Range is used on the next attempt.
    jobs = []
    if _whisper_cli_path() is None:
        jobs.append((WHISPER_RUNTIME_URL, WHISPER_RUNTIME_ZIP, "Whisper.cpp runtime"))
    if not WHISPER_MODEL.is_file() or WHISPER_MODEL.stat().st_size < 100_000_000:
        jobs.append((WHISPER_MODEL_URL, WHISPER_MODEL, "Whisper Small multilingual model"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = [pool.submit(_download_with_resume, url, dest, label, progress) for url, dest, label in jobs]
        for future in futures:
            future.result()
    if WHISPER_RUNTIME_ZIP.is_file():
        progress("Installing Whisper.cpp runtime...")
        _install_whisper_runtime(WHISPER_RUNTIME_ZIP)
    if not _whisper_cpp_ready():
        raise RuntimeError("Whisper.cpp installation validation failed. whisper-cli.exe or ggml-small.bin is missing.")
    progress("Whisper.cpp Small multilingual is ready.")
    return str(WHISPER_DIR)


def _parse_whisper_json_segments(data: Dict[str, Any]) -> List[LyricSegment]:
    lyrics: List[LyricSegment] = []
    for seg in data.get("transcription", []) if isinstance(data, dict) else []:
        if not isinstance(seg, dict):
            continue
        text = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        offsets = seg.get("offsets") if isinstance(seg.get("offsets"), dict) else {}
        try:
            start = float(offsets.get("from", 0)) / 1000.0
            end = float(offsets.get("to", 0)) / 1000.0
        except Exception:
            continue
        if text and end > start:
            lyrics.append(LyricSegment(start, end, text))
    return lyrics


# Whisper Small is intentionally used to keep the portable standalone install light.
# Its transcription is good enough for lyric-aware planning, but its raw segment cuts
# can occur in the middle of a sentence/lyric phrase.  The planner only needs *safe*
# phrase ends, so clean the segmentation before exposing it as MusicProject.lyrics.
_WHISPER_CONTINUATION_WORDS = {
    "a", "an", "and", "as", "at", "because", "but", "by", "for", "from", "if",
    "in", "into", "is", "it", "of", "on", "or", "so", "than", "that", "the",
    "then", "through", "to", "when", "where", "while", "with", "without", "yet",
    "i", "i'm", "i've", "i'll", "you", "you're", "we", "we're", "they", "they're",
    "my", "your", "our", "their", "this", "these", "those", "one", "two", "every",
}


_WHISPER_NON_LYRIC_EVENTS = {
    "music", "instrumental", "instrumental music", "intro", "outro", "silence",
    "silent", "noise", "background music", "applause", "clapping", "cheering",
    "laughter", "laughing", "singing", "vocalizing", "humming", "hum",
    "upbeat music", "upbeat instrumental", "upbeat instrumental music", "rock music",
    "punk rock music", "background instrumental", "fast music", "energetic music",
}


def _clean_whisper_lyric_text(text: str) -> str:
    """Return actual lyric words only; Whisper event markers such as [Music] are not lyrics."""
    value = re.sub(r"\s+", " ", text or "").strip()
    if not value:
        return ""

    # Remove leading/trailing bracketed event tags only when the tag is a known
    # non-lexical audio event. Preserve ordinary brackets that are part of real text.
    event_pattern = re.compile(r"^\s*[\[(]([^\]\)]+)[\])]")
    while True:
        match = event_pattern.match(value)
        if not match:
            break
        event = re.sub(r"[^a-z ]+", " ", match.group(1).lower())
        event = re.sub(r"\s+", " ", event).strip()
        if event not in _WHISPER_NON_LYRIC_EVENTS:
            break
        value = value[match.end():].strip(" -–—:;,.\t")

    # Generic sound/music event notes are not sung words (including (upbeat music)).
    if re.fullmatch(r"[\[(]?\s*(?:[\w -]+\s+)?(?:music|instrumental|instrumental music|guitar solo|drum solo|applause|silence)\s*[\])]?!?", value, re.IGNORECASE):
        return ""
    # A segment consisting solely of a non-lyrical marker is intentionally empty.
    bare = re.sub(r"^[\[(]|[\])]$", "", value.strip()).strip().lower()
    bare = re.sub(r"[^a-z ]+", " ", bare)
    bare = re.sub(r"\s+", " ", bare).strip()
    if bare in _WHISPER_NON_LYRIC_EVENTS:
        return ""
    return value


def _whisper_phrase_cleanup(raw: Sequence[LyricSegment]) -> List[LyricSegment]:
    """Merge obviously broken Whisper.cpp Small segments into safer lyric phrases.

    This deliberately errs toward a slightly longer phrase: for music-video planning a
    late cut is preferable to a cut halfway through a sung phrase.  Strong punctuation
    or a real timestamp gap remains a boundary.  Very long merged phrases are capped so
    the director still receives useful edit anchors.
    """
    cleaned_raw: List[LyricSegment] = []
    for seg in raw:
        text = _clean_whisper_lyric_text(seg.text)
        if text:
            cleaned_raw.append(LyricSegment(float(seg.start), float(seg.end), text))
    if not cleaned_raw:
        return []

    result: List[LyricSegment] = []
    cur_start = float(cleaned_raw[0].start)
    cur_end = float(cleaned_raw[0].end)
    cur_text = cleaned_raw[0].text

    def last_word(text: str) -> str:
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", text.lower())
        return words[-1] if words else ""

    def strong_end(text: str) -> bool:
        return bool(re.search(r"[.!?][\"')\]]*$", text.strip()))

    for nxt in cleaned_raw[1:]:
        nxt_text = nxt.text
        if not nxt_text:
            continue
        gap = max(0.0, float(nxt.start) - cur_end)
        merged_duration = float(nxt.end) - cur_start
        current_duration = cur_end - cur_start
        tail = last_word(cur_text)

        # A noticeable pause or strong sentence punctuation is a trustworthy phrase end.
        boundary_is_safe = gap >= 0.48 or bool(re.search(r"[,;.!?][\"'’)]*$", cur_text.strip()))

        # Small's most damaging cuts are contiguous fragments such as "down the" /
        # "page ...".  Always join those.  Also join short contiguous fragments because
        # Whisper's segment boundary is not a lyric boundary in that case.
        clearly_continues = (
            gap <= 0.20 and (
                tail in _WHISPER_CONTINUATION_WORDS
                or current_duration < 3.0
                or len(cur_text.split()) < 7
            )
        )

        # When punctuation is absent (common on sung material), allow contiguous chunks
        # to grow to a normal lyric-phrase size, but do not merge half a verse forever.
        phrase_needs_more_context = (
            gap <= 0.12
            and not boundary_is_safe
            and current_duration < 5.2
            and merged_duration <= 8.5
        )

        should_merge = (clearly_continues or phrase_needs_more_context) and not boundary_is_safe
        if should_merge and merged_duration <= 9.5:
            cur_text = (cur_text + " " + nxt_text).strip()
            cur_end = float(nxt.end)
            continue

        result.append(LyricSegment(round(cur_start, 3), round(cur_end, 3), cur_text))
        cur_start = float(nxt.start)
        cur_end = float(nxt.end)
        cur_text = nxt_text

    if cur_text:
        result.append(LyricSegment(round(cur_start, 3), round(cur_end, 3), cur_text))
    return result


def _whisper_task(progress, audio_path: str) -> List[LyricSegment]:
    cli = _whisper_cli_path()
    if cli is None or not WHISPER_MODEL.is_file():
        raise RuntimeError("Standalone Whisper.cpp is not installed. Use 'Download Whisper.cpp Small' on the Song Analysis tab first.")
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found; it is required to prepare audio for Whisper.cpp.")
    progress("Preparing 16 kHz mono audio for Whisper.cpp...")
    payload_dir = OUTPUT_ROOT / "_temp"
    payload_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    wav_path = payload_dir / f"whisper_input_{stamp}.wav"
    result_prefix = payload_dir / f"whisper_result_{stamp}"
    result_json = result_prefix.with_suffix(".json")
    try:
        cp = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("Could not prepare audio for Whisper.cpp:\n" + (cp.stderr or cp.stdout or ""))
        threads = max(2, min(12, (os.cpu_count() or 8) // 2))
        progress(f"Transcribing with standalone Whisper.cpp Small multilingual ({threads} CPU threads, language auto-detect)...")
        cmd = [
            str(cli), "-m", str(WHISPER_MODEL), "-f", str(wav_path),
            "-l", "auto", "-t", str(threads), "-oj", "-of", str(result_prefix), "-np",
        ]
        cp = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(cli.parent), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0:
            raise RuntimeError("Whisper.cpp transcription failed:\n" + (cp.stderr or cp.stdout or ""))
        if not result_json.is_file():
            raise RuntimeError("Whisper.cpp completed but did not create its JSON result.")
        data = json.loads(result_json.read_text(encoding="utf-8-sig"))
        raw_lyrics = _parse_whisper_json_segments(data)
        lyrics = _whisper_phrase_cleanup(raw_lyrics)
        language = ""
        try:
            language = str(data.get("result", {}).get("language") or "")
        except Exception:
            pass
        suffix = f" ({language})" if language else ""
        if len(lyrics) != len(raw_lyrics):
            progress(f"Whisper.cpp complete: {len(raw_lyrics)} raw segments -> {len(lyrics)} cleaned lyric phrases{suffix}.")
        else:
            progress(f"Whisper.cpp complete: {len(lyrics)} cleaned lyric phrases{suffix}.")
        return lyrics
    finally:
        # whisper.cpp may create sidecar files next to the requested JSON prefix.
        for cleanup in [wav_path, *payload_dir.glob(result_prefix.name + "*")]:
            try:
                cleanup.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            if payload_dir.is_dir() and not any(payload_dir.iterdir()):
                payload_dir.rmdir()
        except Exception:
            pass

def _extract_audio_slice(audio: str, out_path: Path, start: float, duration: float) -> None:
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-ss", f"{max(0.0, start):.6f}", "-i", audio,
        "-t", f"{max(0.10, duration):.6f}", "-vn", "-ac", "2", "-ar", "32000",
        "-c:a", "pcm_s16le", str(out_path),
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if cp.returncode != 0 or not out_path.is_file():
        raise RuntimeError("Could not create Ref2VA audio slice:\n" + (cp.stderr or cp.stdout or ""))


_GENERATION_CANCEL = threading.Event()
_ACTIVE_GENERATION_PROCESS = None
_ACTIVE_GENERATION_LOCK = threading.Lock()


def _terminate_generation_process_tree() -> None:
    global _ACTIVE_GENERATION_PROCESS
    with _ACTIVE_GENERATION_LOCK:
        proc = _ACTIVE_GENERATION_PROCESS
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def _recreate_output_path(raw_dir: Path, shot_index: int) -> Tuple[Path, bool]:
    """Return an output path that cannot collide with a clip already being reviewed.

    First generation keeps the stable shot_###.mp4 name. Any recreation/retry of an
    existing shot ALWAYS gets a new versioned filename. Do not probe by unlinking the
    existing clip: on Windows a player/review widget can acquire or reacquire a handle
    during the several-minute render, creating a race that only fails at final mux.
    """
    preferred = raw_dir / f"shot_{shot_index:03d}.mp4"
    if not preferred.exists():
        return preferred, False

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = raw_dir / f"shot_{shot_index:03d}_retry_{stamp}.mp4"
    serial = 2
    while candidate.exists():
        candidate = raw_dir / f"shot_{shot_index:03d}_retry_{stamp}_{serial}.mp4"
        serial += 1
    return candidate, True


def _effective_generation_settings(project: MusicProject) -> Dict[str, Any]:
    """Return the main-GUI generation settings snapshot with legacy fallbacks.

    New standalone builds make the main MiniMax GUI the single source of truth.
    Legacy project fields are kept only so older saved projects remain runnable.
    """
    raw = getattr(project, "generation_settings_snapshot", {})
    cfg = dict(raw) if isinstance(raw, dict) else {}
    cfg.setdefault("steps", int(getattr(project, "steps", 15)))
    cfg.setdefault("cfg", float(getattr(project, "cfg", 1.0)))
    cfg.setdefault("shift", float(getattr(project, "shift", 12.0)))
    cfg.setdefault("audio_shift", float(getattr(project, "audio_shift", 3.0)))
    cfg.setdefault("sampler", "euler")
    cfg.setdefault("scheduler", "beta")
    cfg.setdefault("ref_size", str(getattr(project, "ref_image_size", "match") or "match"))
    cfg.setdefault("vram_manager_enabled", bool(getattr(project, "vram_manager_enabled", True)))
    cfg.setdefault("vram_manager_auto_bypass", bool(getattr(project, "vram_auto_bypass", True)))
    cfg.setdefault("vram_residency_engine", str(getattr(project, "vram_residency_engine", "static") or "static"))
    cfg.setdefault("vram_runtime_free_gb", float(getattr(project, "vram_runtime_free_gb", 0.5)))
    cfg.setdefault("vram_text_headroom_gb", float(getattr(project, "vram_text_headroom_gb", 1.0)))
    cfg.setdefault("vram_diffusion_headroom_gb", float(getattr(project, "vram_diffusion_headroom_gb", 1.0)))
    cfg.setdefault("vram_offload_chunk_mb", int(getattr(project, "vram_offload_chunk_mb", 512)))
    cfg.setdefault("vram_max_resident_weights_gb", float(getattr(project, "vram_max_resident_weights_gb", 0.0)))
    cfg.setdefault("vram_block_check_interval", int(getattr(project, "vram_block_check_interval", 1)))
    cfg.setdefault("vram_async_streams", int(getattr(project, "vram_async_streams", 2)))
    cfg.setdefault("vram_video_vae_reserve_gb", float(getattr(project, "vram_video_vae_reserve_gb", 2.0)))
    cfg.setdefault("vram_audio_vae_reserve_gb", float(getattr(project, "vram_audio_vae_reserve_gb", 1.0)))
    cfg.setdefault("vram_residency_fill", bool(getattr(project, "vram_residency_fill", False)))
    cfg.setdefault("vram_residency_target_free_gb", float(getattr(project, "vram_residency_target_free_gb", 0.5)))
    cfg.setdefault("vram_residency_warmup_blocks", int(getattr(project, "vram_residency_warmup_blocks", 2)))
    cfg.setdefault("vram_residency_refill_interval", int(getattr(project, "vram_residency_refill_interval", 1)))
    cfg.setdefault("sage_attention_enabled", bool(getattr(project, "sage_attention", False)))
    cfg.setdefault("spectrum_enabled", bool(getattr(project, "spectrum", False)))
    cfg.setdefault("sol_attention_enabled", False)
    cfg.setdefault("sla_attention_enabled", False)
    cfg.setdefault("use_hybrid_model", bool(getattr(project, "use_hybrid_model", False)))
    cfg.setdefault("hybrid_model", str(getattr(project, "hybrid_model_path", "") or ""))
    legacy_lora = str(getattr(project, "turbo_lora_path", "") or "").strip()
    if "loras" not in cfg:
        cfg["loras"] = ([{"path": legacy_lora, "strength": float(getattr(project, "turbo_lora_strength", 1.0))}] if legacy_lora else [])
    return cfg


def _subject_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _read_saved_subject_description(path):
    """None means no valid saved description; an empty string is a saved clear."""
    try:
        data = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        if data.get("subject_description_asset", Path(path).name) != Path(path).name:
            return None
        value = data.get("subject_description")
        return value if isinstance(value, str) else None
    except (OSError, ValueError, AttributeError):
        return None


def _read_subject_description(path):
    return _read_saved_subject_description(path) or ""


def _save_subject_description(path, description):
    sidecar = Path(path).with_suffix(".json")
    data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Existing JSON is not an object; cannot safely update it.")
    owner = data.get("subject_description_asset")
    if owner and owner != Path(path).name:
        raise ValueError(f"This JSON description already belongs to {owner}.")
    data["subject_description_asset"] = Path(path).name
    data["subject_description"] = description
    tmp = sidecar.with_name(sidecar.name + ".subject.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, sidecar)


def _generation_subject_rows(project, mode, paths):
    if mode == "refpacks":
        try:
            from helpers.refpacks import expand, header
        except ModuleNotFoundError:
            from refpacks import expand, header
        return [(str(p), header(p)[0]["role"]) for p in expand(paths)]
    rows = []
    for path in paths:
        p = Path(path)
        with p.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 16 * 1024 * 1024:
                raise ValueError(f"Invalid RefMod header: {path}")
            meta = json.loads(f.read(size)).get("__metadata__", {})
        raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
        info = json.loads(raw) if raw else json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        rows.append((str(p), "Audio" if info.get("kind") == "audio" else "Character"))
    return rows


def _generation_description_lines(project, mode, paths):
    lines = []
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        mapping, _, _ = plan(paths, "", False, False, 0, 0, 1)
        rows = [(str(path), f"<{label}>" if label.startswith("Subject ") else ", ".join(markers))
                for path, meta, entries, label, markers in mapping]
    else:
        counts = {"Subject": 0, "Audio": 0}
        rows = []
        for path, role in _generation_subject_rows(project, mode, paths):
            alias = "Subject" if role == "Character" else "Audio"
            counts[alias] += 1
            rows.append((path, f"<{alias} {counts[alias]}>"))
    for path, label in rows:
        desc = project.subject_descriptions.get(_subject_key(path), _read_subject_description(path))
        desc = re.sub(r"\s+", " ", desc).strip()
        if desc:
            lines.append(f"{label}: {desc}")
    return lines


def _insert_generation_descriptions(project, mode, paths, prompt):
    # Separate managed section so manual Director subject definitions remain untouched.
    prompt = re.sub(r"(?im)^\[SUBJECT DESCRIPTIONS\][ \t]*\n[\s\S]*?(?=^\[[^\n]+\][ \t]*$|\Z)", "", prompt)
    lines = _generation_description_lines(project, mode, paths)
    if not lines:
        return prompt
    return "[SUBJECT DESCRIPTIONS]\n" + "\n".join(lines) + "\n\n" + prompt


def _generation_reference_mode(project: MusicProject) -> str:
    if getattr(project, "use_generation_refpacks", False):
        return "refpacks"
    if getattr(project, "use_generation_refmods", False):
        return "refmods"
    return ""


def _generation_asset_paths(project, mode, paths):
    # Expand bundles before applying project-local selection so individual members
    # can be disabled or removed without changing the original bundle.
    if mode == "refpacks" and paths:
        try:
            from helpers.refpacks import expand
        except ModuleNotFoundError:
            from refpacks import expand
        paths = [str(p) for p in expand(paths)]
    excluded = set(project.generation_reference_disabled.get(mode, [])) | set(project.generation_reference_removed.get(mode, []))
    return [str(p) for p in paths if _subject_key(p) not in excluded]


def _randomized_generation_paths(project, shot, mode, paths):
    """Resolve a repeatable shuffled turn-taking deck per role, before slot numbering."""
    if not getattr(project, "randomize_reference_characters", False):
        return paths
    seed = int(getattr(project, "reference_random_seed", -1))
    if seed < 0:
        seed = random.SystemRandom().randint(0, 2_147_483_647)
        project.reference_random_seed = seed
    index = max(1, int(getattr(shot, "index", 1)))
    single = bool(getattr(project, "single_character_reference_per_clip", False))
    groups = {}
    for path, role in _generation_subject_rows(project, mode, paths):
        groups.setdefault(role, []).append(path)
    chosen = set()
    for role, pool in groups.items():
        # Without the per-role cap, keep supporting locations, props, outfits and audio.
        if role != "Character" and not single:
            chosen.update(_subject_key(p) for p in pool)
            continue
        deck, round_no, picked = [], 0, []
        for number in range(1, index + 1):
            count = 1 if single or len(pool) == 1 else random.Random(f"{seed}:{mode}:{role}:count:{number}").randint(1, 2)
            picked = []
            while len(picked) < count:
                if not deck:
                    deck = list(pool)
                    random.Random(f"{seed}:{mode}:{role}:round:{round_no}").shuffle(deck)
                    round_no += 1
                # At a round boundary do not select the same asset twice in one shot.
                position = next(i for i, path in enumerate(deck) if path not in picked)
                picked.append(deck.pop(position))
        chosen.update(_subject_key(p) for p in picked)
    # Preserve the pool's submission order. The compiler rebuilds local Subject/Picture/Audio IDs.
    return [p for p in paths if _subject_key(p) in chosen]


def _selected_generation_assets(project: MusicProject, shot=None):
    mode = _generation_reference_mode(project)
    cfg = _effective_generation_settings(project)
    if not mode:
        return mode, [], 0
    paths = [str(p) for p in (cfg.get(mode) or []) if str(p).strip()]
    if not paths:
        raise ValueError(f"Create/select {'RefPacks' if mode == 'refpacks' else 'RefMods'} in the main GrizzlyMax Generation tab first.")
    paths = _generation_asset_paths(project, mode, paths)
    if not paths:
        raise ValueError("No enabled references in Music Clip Creator. Restore or enable references, or turn off the reference mode.")
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"Selected reference is missing: {path}")
    paths = _randomized_generation_paths(project, shot, mode, paths)
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        _, _, counts = plan(paths, "", bool(cfg.get("refpack_auto_outfit", True)), False, 0, 0, 1)
        return mode, paths, counts["audio"]
    if len(paths) > 8:
        raise ValueError("Select no more than 8 RefMods.")
    voice_count = 0
    for path in paths:
        p = Path(path)
        if p.suffix.lower() != ".safetensors":
            raise ValueError(f"Invalid RefMod: {path}")
        with p.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 16 * 1024 * 1024:
                raise ValueError(f"Invalid RefMod header: {path}")
            meta = json.loads(f.read(size)).get("__metadata__", {})
        raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
        if raw:
            info = json.loads(raw)
        elif p.with_suffix(".json").is_file():
            info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Missing RefMod metadata: {path}")
        if info.get("kind") not in ("image", "video", "audio"):
            raise ValueError(f"Unsupported RefMod kind: {path}")
        voice_count += int(info.get("kind") == "audio")
    if voice_count + 1 > 3:
        raise ValueError("At most two audio RefMods can accompany the locked song.")
    return mode, paths, voice_count


def _apply_generation_cast_direction(project, shot, prompt, mode, paths):
    """Bind this shot's selected cast to scene action using job-local subject IDs."""
    subjects, extras = [], []
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        mapping, _, _ = plan(paths, "", False, False, 0, 0, 1)
        for path, meta, entries, label, markers in mapping:
            role = meta["role"]
            if role == "Character":
                subjects.append(f"<{label}>")
            elif role == "Location":
                extras.append(f"Stage the scene inside {label}; preserve its environment and layout.")
            elif role == "Motion":
                extras.append(f"Use {label} for the requested movement, not its original identity or background.")
            elif role == "Item":
                extras.append(f"Integrate {label} as a physical object when appropriate to the scene.")
    elif mode == "refmods":
        for path in paths:
            p = Path(path)
            with p.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                meta = json.loads(f.read(size)).get("__metadata__", {})
            raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
            info = json.loads(raw) if raw else json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            if info.get("kind") in ("image", "video"):
                # The worker numbers visual mods independently of audio mods.
                name = re.sub(r"[<>\[\]\r\n]", " ", str(info.get("name") or p.stem)).strip()
                subjects.append(f"<Subject {len(subjects)+1}> ({name})")
    # Remove only our generated lines so rebuilding/queueing is idempotent.
    prompt = re.sub(r"(?im)^Cast direction(?: \(automatic\))?[ \t]*:[^\n]*\n?", "", prompt)
    header = re.search(r"(?im)^\[SCENE DESCRIPTION\][ \t]*$", prompt)
    if not header:
        return prompt
    end = re.search(r"(?m)^\[[^\n]+\][ \t]*$", prompt[header.end():])
    scene = prompt[header.end():header.end()+end.start()] if end else prompt[header.end():]
    lines = []
    if subjects and not re.search(r"(?i)<?\bSubject\s+\d+\b>?", scene):
        cast = ", ".join(subjects)
        action = "perform the requested dance action together" if _shot_needs_dance_action(project, shot) else "take part in the requested scene action in their appropriate roles"
        if len(subjects) == 1:
            action = "performs the requested dance action" if _shot_needs_dance_action(project, shot) else "takes part in the requested scene action"
            lines.append(f"{cast} is the featured character and {action}. Preserve this character's distinct identity and appearance; integrate the character into the described setting instead of reproducing character reference backgrounds.")
        else:
            lines.append(f"{cast} are all present in the same scene and {action}. Preserve each distinct identity and appearance; integrate them into the described setting instead of reproducing character reference backgrounds.")
        camera = re.search(r"(?im)^Camera choreography:\s*(.*)$", scene)
        if len(subjects)>1 and not (camera and re.search(r"(?i)\b(wide|establishing|aerial|overhead|group shot)\b", camera.group(1))):
            seed = f"{getattr(project, 'project_id', '')}:{getattr(shot, 'seed', -1)}:{shot.index}"
            focus = random.Random(seed).choice(subjects)
            lines.append(f"Give {focus} the main camera emphasis while the remaining cast continues the scene nearby; do not remove them from the setting. Respect the requested framing and camera movement.")
    lines.extend(extras)
    if lines:
        prompt = prompt[:header.end()] + "\nCast direction: " + " ".join(lines) + prompt[header.end():]
    return prompt


def _music_reference_payload(project: MusicProject, prompt: str, selected, shot=None):
    mode, paths, audio_offset = _selected_generation_assets(project, shot)
    if not mode:
        return prompt, [arg for ref in selected for arg in ("--ref-image", ref.path)]
    # Old image-mode Director prompts must not silently address different people.
    # New pack/mod plans have empty image and subject sections by design.
    pattern = r"(?im)^\[(?:REFERENCE IMAGES|REFERENCES|SUBJECTS)\][ \t]*\n(.*?)(?=^\[[^\n]+\][ \t]*$|\Z)"
    pattern = pattern.replace("(.*?)", r"([\s\S]*?)")
    if any(m.group(1).strip() for m in re.finditer(pattern, prompt)):
        raise ValueError("This Director prompt contains existing reference definitions. Rebuild prompts for the selected reference mode, or remove the old reference/subject definitions manually.")
    prompt = re.sub(pattern, "", prompt).strip()
    if shot is not None:
        prompt = _apply_generation_cast_direction(project, shot, prompt, mode, paths)
    prompt = re.sub(r"(?im)^\[SUBJECT DESCRIPTIONS\][ \t]*\n[\s\S]*?(?=^\[[^\n]+\][ \t]*$|\Z)", "", prompt)
    # Music Creator's Audio 1 always means the locked song, even if packs/voice mods precede it.
    prompt = re.sub(r"(?i)<?\bAudio\s+1\b>?", f"<Audio {audio_offset + 1}>", prompt)
    cfg = _effective_generation_settings(project)
    if mode == "refmods":
        args = [arg for path in paths for arg in ("--refmod", path)]
        if cfg.get("refmod_qwen_vision", False):
            args.append("--refmod-qwen-vision")
        return _insert_generation_descriptions(project, mode, paths, prompt).replace("[SUBJECT DESCRIPTIONS]", "[SUBJECTS]"), args
    try:
        from helpers.refpacks import plan
    except ModuleNotFoundError:
        from refpacks import plan
    # Keep Music Creator's style, scene and soundscape blocks intact rather than
    # nesting a complete structured prompt inside the compiler's scene block.
    _, compiled, _ = plan(paths, prompt, bool(cfg.get("refpack_auto_outfit", True)), False, 0, 0, 1)
    prefix, separator, body = compiled.partition("[SCENE DESCRIPTION]\n")
    if separator and re.search(r"(?im)^\[SCENE DESCRIPTION\]", body):
        compiled = prefix + body
    for line in _generation_description_lines(project, mode, paths):
        label, _, detail = line.partition(": ")
        # Keep the compiler's explicit picture-to-subject bindings, adding the
        # description to the same definition instead of defining subjects twice.
        if label.startswith("<Subject "):
            pattern = r"(?m)^" + re.escape(label) + r" is the character shown in [^\n]+$"
            compiled, found = re.subn(pattern, lambda m: m.group(0) + " " + detail, compiled, count=1)
            if found:
                continue
        compiled = compiled.replace("[SUBJECTS]\n", "[SUBJECTS]\n" + line + "\n", 1)
    # Already compiled and validated; prevent the worker compiling it a second time.
    plan(paths, compiled, False, True, 0, 0, 1)
    return compiled, [arg for path in paths for arg in ("--refpack", path)] + ["--refpack-raw"]


def _append_main_gui_generation_args(args: List[str], project: MusicProject) -> Dict[str, Any]:
    """Append model/runtime switches from the authoritative main MiniMax settings."""
    cfg = _effective_generation_settings(project)

    use_hybrid = bool(cfg.get("use_hybrid_model", False))
    hybrid = str(cfg.get("hybrid_model", "") or "").strip()
    ref2va = str(cfg.get("ref2va_model", "") or "").strip()
    if use_hybrid:
        hp = Path(hybrid)
        if not hp.is_file():
            raise RuntimeError("Use hybrid model is enabled in the main MiniMax settings, but the selected hybrid checkpoint was not found.")
        args += ["--ref2va-checkpoint", str(hp.resolve())]
    elif ref2va:
        rp = Path(ref2va)
        if not rp.is_file():
            raise RuntimeError(f"Selected Ref2VA checkpoint was not found: {ref2va}")
        args += ["--ref2va-checkpoint", str(rp.resolve())]

    for key, flag in (("text_encoder_model", "--text-encoder"), ("video_vae_model", "--video-vae"), ("audio_vae_model", "--audio-vae")):
        raw = str(cfg.get(key, "") or "").strip()
        if raw:
            mp = Path(raw)
            if not mp.is_file():
                raise RuntimeError(f"Selected MiniMax model file was not found: {raw}")
            args += [flag, str(mp.resolve())]

    if bool(cfg.get("vram_manager_enabled", True)):
        args += ["--vram-manager-auto" if bool(cfg.get("vram_manager_auto_bypass", True)) else "--vram-manager"]
        runtime_free_gb = float(cfg.get("vram_runtime_free_gb", 0.5))
        if use_hybrid:
            runtime_free_gb = max(1.50, runtime_free_gb)
        args += [
            "--vram-residency-engine", str(cfg.get("vram_residency_engine", "static") or "static"),
            "--vram-runtime-free-gb", str(runtime_free_gb),
            "--vram-text-headroom-gb", str(float(cfg.get("vram_text_headroom_gb", 1.0))),
            "--vram-diffusion-headroom-gb", str(float(cfg.get("vram_diffusion_headroom_gb", 1.0))),
            "--vram-offload-chunk-mb", str(int(cfg.get("vram_offload_chunk_mb", 512))),
            "--vram-max-resident-weights-gb", str(float(cfg.get("vram_max_resident_weights_gb", 0.0))),
            "--vram-block-check-interval", str(int(cfg.get("vram_block_check_interval", 1))),
            "--vram-async-streams", str(int(cfg.get("vram_async_streams", 2))),
            "--vram-video-vae-reserve-gb", str(float(cfg.get("vram_video_vae_reserve_gb", 2.0))),
            "--vram-audio-vae-reserve-gb", str(float(cfg.get("vram_audio_vae_reserve_gb", 1.0))),
            "--vram-residency-target-free-gb", str(float(cfg.get("vram_residency_target_free_gb", 0.5))),
            "--vram-residency-warmup-blocks", str(int(cfg.get("vram_residency_warmup_blocks", 2))),
            "--vram-residency-refill-interval", str(int(cfg.get("vram_residency_refill_interval", 1))),
        ]
        args += ["--vram-residency-fill" if bool(cfg.get("vram_residency_fill", False)) else "--no-vram-residency-fill"]

    tile_size = int(cfg.get("vram_video_vae_tile_size", 256) or 256)
    tile_overlap = int(cfg.get("vram_video_vae_tile_overlap", 64) or 64)
    args += ["--video-vae-tile-size", str(tile_size), "--video-vae-tile-overlap", str(tile_overlap)]

    if bool(cfg.get("spectrum_enabled", False)):
        args += ["--spectrum"]
    if bool(cfg.get("sage_attention_enabled", False)):
        args += ["--sage-attention"]
    if bool(cfg.get("sol_attention_enabled", False)):
        args += ["--sol-attention"]
    if bool(cfg.get("sla_attention_enabled", False)):
        args += ["--sla-attention"]

    for item in cfg.get("loras", []) or []:
        if not isinstance(item, dict):
            continue
        raw = str(item.get("path", "") or "").strip()
        if not raw:
            continue
        strength = float(item.get("strength", 1.0))
        if strength == 0.0:
            continue
        lp = Path(raw)
        if not lp.is_file():
            raise RuntimeError(f"Selected LoRA file was not found: {raw}")
        args += ["--lora", str(lp.resolve()), "--lora-strength", str(strength)]
    return cfg


def _tela_music_config(project: MusicProject) -> tuple[Path, dict]:
    root = Path(project.tela_root or ROOT).expanduser().resolve()
    runtime = root / "runtime" / "fv_tela" / "bin"
    exe = next(iter(runtime.rglob("tela.exe")), None)
    if exe is None:
        raise RuntimeError(f"Tela not installed in {root}. Select the Tela installation root in Music Settings.")
    settings = root / "presets" / "setsave" / "tela_settings.json"
    if not settings.is_file():
        raise RuntimeError(f"Open Tela and save its Ref2VA settings first: {settings}")
    cfg = json.loads(_read_text_tolerant(settings))
    if not isinstance(cfg, dict):
        raise RuntimeError("Invalid Tela settings file.")
    models = root / "models" / "minimax_h3"
    checkpoint = Path(cfg.get("ref_checkpoint") or models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors")
    required = [checkpoint, models / "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors", models / "vae/minimax_h3_video_vae_int8_convrot.safetensors", models / "vae/minimax_h3_audio_vae_fp32.safetensors"]
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"Missing Tela model: {path}")
    cfg["ref_checkpoint"] = str(checkpoint.resolve())
    cfg["_exe"] = str(exe.resolve())
    cfg["_models"] = str(models.resolve())
    return root, cfg


def _tela_music_validate(project: MusicProject) -> None:
    if not project.use_tela:
        return
    if _generation_reference_mode(project):
        raise RuntimeError("Tela Music currently supports ordinary reference images only. Disable GrizzlyMax generation refpacks/refmods and use project reference images instead.")
    _tela_music_config(project)


def _tela_music_command(project, shot, width, height, prompt, reference_args, audio_chunk, out_path):
    root, cfg = _tela_music_config(project)
    if _generation_reference_mode(project):
        raise RuntimeError("GrizzlyMax refpacks/refmods are not supported by this Tela adapter.")
    if len(reference_args) % 2 or any(reference_args[i] != "--ref-image" for i in range(0, len(reference_args), 2)):
        raise RuntimeError("Unexpected reference payload; Tela generation blocked.")
    refs = reference_args[1::2]
    for path in [*refs, str(audio_chunk)]:
        if not Path(path).is_file():
            raise RuntimeError(f"Missing Tela reference: {path}")
    if shot.frames < 5 or (shot.frames - 5) % 17 or width % 32 or height % 32:
        raise RuntimeError("Tela requires 17k+5 video frames and dimensions divisible by 32. Adjust the shot or resolution.")
    steps = int(cfg.get("steps", 25))
    lora = str(cfg.get("ref_lora") or "")
    if lora and not Path(lora).is_file():
        raise RuntimeError(f"Missing Tela Ref2VA LoRA: {lora}")
    if steps <= 8 and not lora:
        raise RuntimeError("Tela Ref2VA has no LoRA selected with 8 or fewer steps. Set a compatible adapter or increase steps in Tela Settings.")
    mode = str(cfg.get("lora_mode", "auto")).lower()
    if mode not in ("auto", "branch", "fold"):
        raise RuntimeError("Unknown Tela LoRA mode.")
    if mode == "fold" and lora:
        raise RuntimeError("Use Auto/Branch for Tela Ref2VA LoRA; Fold is not supported by this adapter.")
    strength = float(cfg.get("lora_strength", 1.0))
    cmd = [cfg["_exe"], "render", "--checkpoint", cfg["ref_checkpoint"], "--models", cfg["_models"],
           "--quant", "dit=" + str(cfg.get("quant", "w4a8")), "--quant", "vae-video-dec=int8",
           "--size", f"{width}x{height}", "--frames", str(shot.frames), "--steps", str(steps),
           "--sampler", "euler", "--cfg", str(cfg.get("cfg", 1.0)), "--shift", str(cfg.get("shift", "6/3")),
           "--seed", str(shot.seed), "--spark", "on" if cfg.get("spark", True) else "off",
           "--vram-budget", str(cfg.get("budget", "auto")), "--step-cache", str(cfg.get("cache", "off")),
           "--ref-cache", str(cfg.get("ref_cache", "off")), "--crf", str(cfg.get("crf", 16)), "--preview", "off",
           "--lora", "none", "--prompt", prompt, "-o", str(out_path)]
    if lora:
        cmd += ["--lora", f"{lora}:{strength:g}:branch"]
    for ref in refs:
        cmd += ["--ref", str(ref)]
    # Preserve the existing Audio 1 reference and also request the source audio as target.
    cmd += ["--ref", str(audio_chunk), "--audio", str(audio_chunk)]
    if sum(cmd[i] == "--ref" for i in range(len(cmd))) != len(refs) + 1:
        raise RuntimeError("Tela reference count mismatch; render blocked.")
    # Single-pass music shots initially: no temporal windowing, to preserve exact timing.
    env = os.environ.copy()
    ff = ffmpeg_path(); fp = ffprobe_path()
    if not ff or not fp:
        raise RuntimeError("FrameVision FFmpeg/FFprobe are required for Tela music generation.")
    paths = [str(Path(ff).resolve().parent), str(Path(fp).resolve().parent)]
    external = str(cfg.get("ffmpeg_dir") or "")
    if external:
        paths.extend([external, str(Path(external) / "bin")])
    env.update(TELA_MODELS=cfg["_models"], COMFYUI_MODELS="off", TELA_CACHE=str(root / "runtime/fv_tela/cache"),
               TELA_OUTPUT_DIR=str(out_path.parent), TELA_OVERWRITE="0", NO_COLOR="1",
               PATH=os.pathsep.join(paths + [env.get("PATH", "")]))
    return cmd, env, steps


def _generation_task(progress, project: MusicProject, shot_indices: List[int]) -> List[Dict[str, Any]]:
    global _ACTIVE_GENERATION_PROCESS
    _GENERATION_CANCEL.clear()
    _tela_music_validate(project)
    if not project.use_tela and not MINIMAX_PY.is_file():
        raise RuntimeError(f"MiniMax environment Python not found. Checked: {MINIMAX_ENV / 'python.exe'} and {MINIMAX_ENV / 'Scripts' / 'python.exe'}")
    if not project.use_tela and not GENERATE_REF.is_file():
        raise RuntimeError("MiniMax Ref2VA launcher not found: helpers/generate_ref.py")
    if not Path(project.audio_path).is_file():
        raise RuntimeError("The project song file is missing.")

    out_dir = Path(project.output_dir or OUTPUT_ROOT / _safe_stem(project.audio_path)).resolve()
    raw_dir = out_dir / "raw_clips"
    audio_dir = out_dir / "audio_chunks"
    logs_dir = ROOT / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    width, height = RESOLUTION_PRESETS[project.resolution][project.aspect]
    refs_by_name = {r.name: r for r in project.references if r.enabled and Path(r.path).is_file()}
    results: List[Dict[str, Any]] = []
    targets = [s for s in project.shots if s.index in shot_indices]
    for pos, shot in enumerate(targets, start=1):
        if _GENERATION_CANCEL.is_set():
            progress("Generation stopped. Completed clips were kept.")
            break
        progress(f"Generating shot {shot.index} ({pos}/{len(targets)})...")
        audio_chunk = audio_dir / f"shot_{shot.index:03d}.wav"
        _extract_audio_slice(project.audio_path, audio_chunk, shot.generation_start, shot.frames / FPS)
        out_path, used_retry_name = _recreate_output_path(raw_dir, shot.index)
        if used_retry_name:
            progress(f"Shot {shot.index}: recreation uses a new output file {out_path.name}; the existing clip is left untouched.")
        shot.output_path = str(out_path)
        if _generation_reference_mode(project):
            selected_names = []
        elif bool(getattr(project, "randomize_reference_characters", False)):
            # Randomized projects must resolve references for this exact shot at run
            # time. Do not let an older/stale Director assignment pin the first ref.
            selected_names = [n for n in auto_assign_references(project, shot) if n in refs_by_name]
            shot.reference_names = list(selected_names)
        else:
            selected_names = [n for n in shot.reference_names if n in refs_by_name]
        if not selected_names:
            # Older/restored projects can have an empty shot assignment even though valid
            # project references exist. Re-run the same conservative router at generation
            # time so a selected project reference image is never silently dropped.
            selected_names = [n for n in auto_assign_references(project, shot) if n in refs_by_name]
        if not selected_names and refs_by_name and not _generation_reference_mode(project):
            # Last-resort safety: Ref2VA music shots should not silently ignore all images.
            selected_names = [next(iter(refs_by_name))]
        selected_names = _limit_character_reference_names(project, selected_names, list(refs_by_name.values()))
        selected = [refs_by_name[n] for n in selected_names[:9]]
        if _generation_reference_mode(project):
            selected = []
        generation_prompt = build_generation_prompt(project, shot, selected)
        generation_prompt, reference_args = _music_reference_payload(project, generation_prompt, selected, shot)
        shot.generation_prompt = generation_prompt
        (raw_dir / f"shot_{shot.index:03d}_prompt.txt").write_text(generation_prompt, encoding="utf-8")
        gen_cfg = _effective_generation_settings(project)
        cmd = [
            str(MINIMAX_PY), "-u", str(GENERATE_REF),
            "--prompt", generation_prompt,
            "--width", str(width), "--height", str(height),
            "--frames", str(shot.frames), "--steps", str(int(gen_cfg.get("steps", 15))),
            "--cfg", str(float(gen_cfg.get("cfg", 1.0))), "--seed", str(shot.seed),
            "--shift", str(float(gen_cfg.get("shift", 12.0))), "--audio-shift", str(float(gen_cfg.get("audio_shift", 3.0))),
            "--sampler", str(gen_cfg.get("sampler", "euler") or "euler"),
            "--scheduler", str(gen_cfg.get("scheduler", "beta") or "beta"),
            "--ref-image-size", str(gen_cfg.get("ref_size", "match") or "match"),
            "--ref-audio", str(audio_chunk),
            "--lock-source-audio-index", "1",
            "--save-generated-audio-original", str(out_dir / "original" / out_path.name),
            "--output", str(out_path),
        ]
        launch_env = os.environ.copy()
        if project.use_tela:
            cmd, launch_env, _ = _tela_music_command(project, shot, width, height, generation_prompt, reference_args, audio_chunk, out_path)
        else:
            _append_main_gui_generation_args(cmd, project)
            cmd += reference_args
        # Ref2VA only requires at least one reference. The song chunk already fills that requirement.
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = logs_dir / f"minimax_music_clip_{stamp}_shot{shot.index:03d}.log"
        cp = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            # Match the already-working MiniMax GUI launch behavior: use the
            # dedicated MiniMax Python executable, but inherit the normal process
            # environment unchanged. Do not sanitize PYTHONPATH/user-site/PATH here;
            # the standalone MiniMax GUI does not do that and its Ref2VA runtime is
            # already proven on this install.
            env=launch_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with _ACTIVE_GENERATION_LOCK:
            _ACTIVE_GENERATION_PROCESS = cp
        tail: List[str] = []
        assert cp.stdout is not None
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write("MiniMax Music Clip Creator - Ref2VA shot log\n")
            log.write(f"Shot: {shot.index}\n")
            log.write(f"Backend: {'Tela' if project.use_tela else 'GrizzlyMax'}\n")
            log.write(f"Working directory: {ROOT}\n")
            log.write(f"Audio chunk: {audio_chunk}\n")
            log.write(f"Output: {out_path}\n")
            log.write("Command: " + subprocess.list2cmdline(cmd) + "\n\n")
            log.flush()
            for line in cp.stdout:
                if _GENERATION_CANCEL.is_set() and cp.poll() is None:
                    _terminate_generation_process_tree()
                log.write(line)
                log.flush()
                text = line.rstrip()
                if text:
                    tail.append(text)
                    tail = tail[-40:]
                    if "step" in text.lower() or "saved" in text.lower() or "error" in text.lower():
                        progress(f"Shot {shot.index}: {text}")
        rc = cp.wait()
        with _ACTIVE_GENERATION_LOCK:
            if _ACTIVE_GENERATION_PROCESS is cp:
                _ACTIVE_GENERATION_PROCESS = None
        if _GENERATION_CANCEL.is_set():
            if out_path.is_file():
                results.append({"index": shot.index, "ok": True, "output_path": str(out_path), "log_path": str(log_path)})
                progress(f"__MINIMAX_SHOT_DONE__|{shot.index}|{out_path}")
            else:
                results.append({"index": shot.index, "ok": False, "cancelled": True, "message": "Cancelled", "log_path": str(log_path)})
            progress("Generation stopped. Completed clips were kept.")
            break
        if rc != 0 or not out_path.is_file():
            results.append({
                "index": shot.index,
                "ok": False,
                "message": ("\n".join(tail) or f"Exit code {rc}") + f"\n\nLog: {log_path}",
                "log_path": str(log_path),
            })
            progress(f"__MINIMAX_SHOT_FAILED__|{shot.index}|{log_path}")
            continue
        results.append({"index": shot.index, "ok": True, "output_path": str(out_path), "log_path": str(log_path)})
        progress(f"__MINIMAX_SHOT_DONE__|{shot.index}|{out_path}")
    return results


def _probe_video_frame_count(path: str) -> int:
    """Return decoded video-frame count, or 0 when ffprobe cannot provide it."""
    probe = ffprobe_path()
    if not probe:
        return 0
    cp = subprocess.run(
        [probe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        return max(0, int((cp.stdout or "").strip()))
    except Exception:
        return 0


def _assembly_frame_plan(project: MusicProject) -> List[Tuple[MusicShot, int]]:
    """Build one authoritative 24-fps edit timeline for the whole song.

    Each shot uses adjacent absolute frame boundaries instead of independently
    rounding floating-point durations. That prevents one-frame rounding errors from
    accumulating across a long music video.
    """
    if not project.shots:
        return []
    ordered = list(project.shots)
    plan: List[Tuple[MusicShot, int]] = []
    previous_boundary = int(round(float(ordered[0].edit_start) * FPS))
    for pos, shot in enumerate(ordered):
        start_boundary = int(round(float(shot.edit_start) * FPS))
        if pos and abs(start_boundary - previous_boundary) > 1:
            raise RuntimeError(
                f"Shot timeline is not contiguous at shot {shot.index}: "
                f"previous boundary={previous_boundary}, start={start_boundary} frames."
            )
        end_boundary = int(round(float(shot.edit_end) * FPS))
        target_frames = end_boundary - previous_boundary
        if target_frames <= 0:
            raise RuntimeError(
                f"Shot {shot.index} has an invalid edit range "
                f"({shot.edit_start:.6f} -> {shot.edit_end:.6f})."
            )
        plan.append((shot, target_frames))
        previous_boundary = end_boundary
    return plan


def _assembly_task(progress, project: MusicProject) -> str:
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    if not project.shots:
        raise RuntimeError("No shot plan exists.")
    # Queue assembly snapshots may be written before queued shot jobs finish.
    # Resolve the actual completed files when assembly RUNS, not when queued.
    out_dir = Path(project.output_dir or OUTPUT_ROOT / _safe_stem(project.audio_path)).resolve()
    raw_dir = out_dir / "raw_clips"
    for shot in project.shots:
        completed = _latest_shot_output(raw_dir, shot.index, shot.output_path)
        if completed is not None:
            shot.output_path = str(completed)
    missing = [s.index for s in project.shots if not s.output_path or not Path(s.output_path).is_file()]
    if missing:
        raise RuntimeError("Missing generated clips for shots: " + ", ".join(map(str, missing)))

    # One shared frame plan is the sync invariant. Never round each shot duration
    # independently, because those one-frame errors accumulate across many cuts.
    frame_plan = _assembly_frame_plan(project)
    expected_total_frames = sum(frame_count for _shot, frame_count in frame_plan)

    out_dir = Path(project.output_dir or OUTPUT_ROOT / _safe_stem(project.audio_path)).resolve()
    temp_dir = out_dir / "_assembly"
    temp_dir.mkdir(parents=True, exist_ok=True)
    trimmed: List[Path] = []
    for i, (shot, target_frames) in enumerate(frame_plan, start=1):
        progress(
            f"Trimming shot {shot.index} ({i}/{len(frame_plan)}) - "
            f"{target_frames} frames @ {FPS} fps..."
        )
        target = temp_dir / f"trim_{shot.index:03d}.mp4"

        # Keep the tested MiniMax audio-context cut point, then normalize to native
        # 24 fps and take an exact integer number of frames. Playback speed is never
        # stretched or slowed to repair the finished video.
        vf = (
            "tpad=stop_mode=clone:stop_duration=1.0,"
            f"trim=start={shot.trim_in:.6f},"
            "setpts=PTS-STARTPTS,"
            f"fps={FPS},"
            f"trim=start_frame=0:end_frame={target_frames},"
            "setpts=PTS-STARTPTS"
        )
        cmd = [
            ffmpeg, "-y", "-i", shot.output_path, "-an", "-vf", vf,
            "-r", str(FPS), "-fps_mode", "cfr",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(target),
        ]
        cp = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not target.is_file():
            raise RuntimeError(f"Could not trim shot {shot.index}:\n" + (cp.stderr or cp.stdout or ""))
        actual_frames = _probe_video_frame_count(str(target))
        if actual_frames and actual_frames != target_frames:
            raise RuntimeError(
                f"Shot {shot.index} trim produced {actual_frames} frames; "
                f"the timeline requires {target_frames}. Assembly stopped rather than hiding sync drift."
            )
        trimmed.append(target)

    concat_file = temp_dir / "concat.txt"
    concat_file.write_text(
        "\n".join("file '" + str(p).replace("'", "'\\''") + "'" for p in trimmed),
        encoding="utf-8",
    )
    video_only = temp_dir / "video_only.mp4"
    progress("Concatenating frame-locked shots...")

    # Re-encode the stitch rather than packet-copying dozens of independent MP4
    # timelines. Every input is already exact CFR 24 fps; this normalizes timestamps
    # without retiming the footage.
    cp = subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
         "-an", "-r", str(FPS), "-fps_mode", "cfr",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(video_only)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if cp.returncode != 0 or not video_only.is_file():
        raise RuntimeError("Could not concatenate clips:\n" + (cp.stderr or cp.stdout or ""))

    actual_total_frames = _probe_video_frame_count(str(video_only))
    if actual_total_frames and actual_total_frames != expected_total_frames:
        raise RuntimeError(
            f"Assembled timeline produced {actual_total_frames} frames; expected "
            f"{expected_total_frames}. Assembly stopped rather than stretching the video or masking drift."
        )

    expected_duration = expected_total_frames / float(FPS)
    progress(
        f"Timeline verified: {expected_total_frames} frames @ {FPS} fps "
        f"({expected_duration:.3f}s). Muxing the untouched master song..."
    )
    final = out_dir / f"{_safe_stem(project.title or project.audio_path)}_minimax_music_video.mp4"
    cmd = [
        ffmpeg, "-y", "-i", str(video_only), "-i", project.audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
        str(final),
    ]
    cp = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if cp.returncode != 0 or not final.is_file():
        raise RuntimeError("Final mux failed:\n" + (cp.stderr or cp.stdout or ""))
    progress(f"Saved final music video: {final}")

    # Keep raw clips and WAV chunks as permanent project assets. Only assembly and
    # queue scratch are disposable after a successful build.
    for disposable in (temp_dir, out_dir / "_queue"):
        try:
            if disposable.is_dir():
                shutil.rmtree(disposable, ignore_errors=True)
        except Exception:
            pass
    _persist_project_manifest(project, snapshot_assets=False)
    return str(final)


# ---------------------------------- GUI ------------------------------------


class MiniMaxMusicClipWidget(QWidget):
    """Embeddable MiniMax Music Clip Creator widget."""

    def __init__(self, parent: Optional[QWidget] = None, queue_adapter=None, settings_provider=None):
        super().__init__(parent)
        self.queue_adapter = queue_adapter
        self.settings_provider = settings_provider
        self.project = MusicProject(output_dir=str(OUTPUT_ROOT))
        self.project_path = ""
        self.worker: Optional[FunctionWorker] = None
        self._autosave_last_text = ""
        self._one_click_active = False
        _cleanup_music_clip_temp_artifacts()
        self._build_ui()
        # Restore the complete working session first. The older small settings file
        # remains only as a fallback for installs that do not have a session save yet.
        if not self._load_autosave():
            self._load_settings()
        self._sync_ui_from_project()
        self._start_autosave()

    # ---- UI construction ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        self.page_project = QWidget(self)
        self.page_refs = QWidget(self)
        self.page_analysis = QWidget(self)
        self.page_director = QWidget(self)
        self.page_generate = QWidget(self)
        self.page_settings = QWidget(self)
        for page, title in (
            (self.page_project, "Project"),
            (self.page_refs, "References"),
            (self.page_analysis, "Song Analysis"),
            (self.page_director, "Director / Shot List"),
            (self.page_generate, "Generate & Review"),
            (self.page_settings, "Settings"),
        ):
            self.tabs.addTab(page, title)

        self._build_project_tab()
        self._build_refs_tab()
        self._build_analysis_tab()
        self._build_director_tab()
        self._build_generate_tab()
        self._build_settings_tab()

        footer = QHBoxLayout()
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QLabel("Ready.", self)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        footer.addWidget(self.progress, 1)
        footer.addWidget(self.status, 2)
        outer.addLayout(footer)

    def _scrollable_tab_body(self, page: QWidget) -> tuple[QVBoxLayout, QWidget, QVBoxLayout]:
        """Create a vertically scrollable tab body plus a fixed bottom area.

        The returned outer layout belongs to the tab page. Add normal content to
        body_layout and add action rows directly to outer after the scroll area so
        buttons stay visible at the bottom while only the content scrolls.
        """
        outer = QVBoxLayout(page)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background:#11151b; border:none; } QScrollArea > QWidget > QWidget { background:#11151b; }")
        scroll.viewport().setStyleSheet("background:#11151b;")
        body = QWidget(scroll)
        body.setStyleSheet("background:#11151b;")
        body.setMinimumWidth(0)
        body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(2, 2, 2, 2)
        body_layout.setSpacing(6)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        return outer, body, body_layout

    def _build_project_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_project)
        audio_box = QGroupBox("Song", body)
        form = QFormLayout(audio_box)
        row = QHBoxLayout()
        self.edit_audio = QLineEdit(audio_box)
        self.btn_audio = QPushButton("Browse...", audio_box)
        row.addWidget(self.edit_audio, 1); row.addWidget(self.btn_audio)
        form.addRow("Master song:", row)
        self.label_duration = QLabel("Duration: not analyzed", audio_box)
        form.addRow("", self.label_duration)
        row2 = QHBoxLayout()
        self.edit_output = QLineEdit(audio_box)
        self.btn_output = QPushButton("Browse...", audio_box)
        row2.addWidget(self.edit_output, 1); row2.addWidget(self.btn_output)
        form.addRow("Project output:", row2)
        self.edit_title = QLineEdit(audio_box)
        form.addRow("Project title:", self.edit_title)
        self.check_random_seed_per_clip = QCheckBox("Random seed for every clip", audio_box)
        self.check_random_seed_per_clip.setToolTip(
            "Assign each newly planned clip a unique random seed from 1 to 99,000,000. "
            "Seeds are saved and reused for retries; edit them in Generate / Review. "
            "Turning this on or off does not overwrite existing assigned seeds. "
            "Create a new shot plan to apply the mode to all clips."
        )
        form.addRow("", self.check_random_seed_per_clip)
        self.check_random_seed_per_clip.toggled.connect(self._random_seed_mode_changed)
        lay.addWidget(audio_box)

        brief = QGroupBox("Creative brief", body)
        bf = QFormLayout(brief)
        self.edit_idea = QPlainTextEdit(brief); self.edit_idea.setMaximumHeight(90)
        self.edit_style = QLineEdit(brief)
        self.edit_subjects = QPlainTextEdit(brief); self.edit_subjects.setMaximumHeight(90)
        self.edit_world = QLineEdit(brief)
        self.edit_camera = QLineEdit(brief)
        self.edit_subjects.setToolTip("Optional continuity details for named reference images. Example: Erica is the blue-haired woman in her reference, keeps that outfit, and is always the drummer when the drum kit is present. Leave blank when MiniMax may invent role, outfit or props.")
        self.edit_idea.setToolTip("Write one continuous story, or put alternative story beats on separate lines / separated by semicolons. Alternative beats are distributed across clips instead of being crammed into every clip.")
        self.edit_world.setToolTip("Enter one location, or a list separated by commas, semicolons or new lines. One primary location is assigned per clip and the list rotates before reuse.")
        self.edit_camera.setToolTip("Enter one camera concept, or a list separated by commas, semicolons or new lines. One primary camera concept is assigned per clip and the list rotates before reuse. Connected instructions such as 'whip pan then rack focus' stay together.")
        bf.addRow("Main idea / story:", self.edit_idea)
        bf.addRow("Style / theme:", self.edit_style)
        bf.addRow("Ref image purpose details:", self.edit_subjects)
        bf.addRow("Locations / world:", self.edit_world)
        bf.addRow("Camera choreography:", self.edit_camera)
        lay.addWidget(brief)

        actions = QHBoxLayout()
        self.btn_new = QPushButton("New project", self.page_project)
        self.btn_open = QPushButton("Load project...", self.page_project)
        actions.addWidget(self.btn_new); actions.addWidget(self.btn_open); actions.addStretch(1)
        lay.addStretch(1)
        outer.addLayout(actions)

        self.btn_audio.clicked.connect(self._browse_audio)
        self.btn_output.clicked.connect(self._browse_output)
        self.btn_new.clicked.connect(self._new_project)
        self.btn_open.clicked.connect(self._open_project)

    def _build_refs_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_refs)
        info = QLabel(
            "Choose what each image is for, MiniMax then receives the correct <Subject N> and  <Picture N> relationship automatically.  "
            "Tip use transparent refs with only 1 full body shot for the best results, reference sheets don't always get used properly in here.  "
            "Always add a subject description to avoid generic results, if you want somebody to play guitar it should be in the description."
            "With Randomize off, all enabled cast/other refs are included, up to 9 in total, and multiple background locations rotate between shots. "
            " With Randomize on, each shot can use a different subset. (randomize allows unlimited refs and backgrounds)",
            body,
        )
        info.setWordWrap(True); lay.addWidget(info)
        mode_row = QHBoxLayout()
        self.check_use_refpacks = QCheckBox("Use RefPacks", body)
        self.check_use_refmods = QCheckBox("Use RefMods", body)
        mode_row.addWidget(self.check_use_refpacks)
        mode_row.addWidget(self.check_use_refmods)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)
        self.generation_reference_hint = QLabel("", body)
        self.generation_reference_hint.setWordWrap(True)
        self.generation_reference_hint.hide()
        lay.addWidget(self.generation_reference_hint)
        ref_toggle_row = QHBoxLayout()
        self.check_fixed_cast_prompt = QCheckBox("Fixed cast", body)
        self.check_fixed_cast_prompt.setToolTip("Keep selected characters and their roles consistent across clips, using clear scene and camera instructions. Randomized reference mode uses its own behavior.")
        lay.addWidget(self.check_fixed_cast_prompt)
        self.check_help_avoid_duplicates = QCheckBox("Help avoid duplicates", body)
        self.check_help_avoid_duplicates.setToolTip("if you get duplicated characters, try enabling this")
        lay.addWidget(self.check_help_avoid_duplicates)
        self.check_randomize_ref_characters = QCheckBox("Randomize references per clip", body)
        self.check_randomize_ref_characters.setToolTip(
            "Randomize reference selection per shot, including RefPacks and RefMods. Packs/mods cycle through a shuffled "
            "character deck so everyone gets a turn before the next round. Image references keep their existing behavior. "
            "When 'Use only 1 ref per clip' is also enabled, each non-character role/type (such as Background / Location or Style / Mood) "
            "also rotates through its available images instead of always choosing the first one."
        )
        self.check_single_character_ref = QCheckBox("Use only 1 ref per clip", body)
        self.check_single_character_ref.setToolTip(
            "Used with Randomize references per clip: limit each clip to one reference per role/type. "
            "For RefPacks this means one character pack plus at most one pack per supporting role; "
            "for RefMods, one visual mod plus at most one audio mod. A pack can contain several views of one character. "
            "With Randomize disabled, all enabled cast/prop/style refs are used (up to 9 images total), "
            "and multiple backgrounds rotate between clips."
        )
        ref_toggle_row.addWidget(self.check_randomize_ref_characters)
        ref_toggle_row.addWidget(self.check_single_character_ref)
        ref_toggle_row.addStretch(1)
        lay.addLayout(ref_toggle_row)
        self.check_unlimited_random_refs = QCheckBox("Unlimited random refs", body)
        self.check_unlimited_random_refs.setToolTip(
            "Only available while random reference characters are enabled. Removes the 9-image project-pool limit, "
            "allows loading a whole folder, and cycles through the complete Character pool without repeating an image until all have been used. "
            "RefPacks/RefMods always cycle the enabled pool when randomized; native per-shot media limits still apply."
        )
        self.check_unlimited_random_refs.setVisible(False)
        lay.addWidget(self.check_unlimited_random_refs)
        self.check_randomize_ref_characters.toggled.connect(self._update_unlimited_random_ref_controls)
        self.check_unlimited_random_refs.toggled.connect(self._update_unlimited_random_ref_controls)
        self.refs_table = QTableWidget(0, 7, body)
        # Put the useful editable fields first. Long filenames/paths are supporting
        # metadata and must never consume the reference tab at the expense of role
        # and identity/purpose descriptions.
        self.refs_table.setHorizontalHeaderLabels(["Use", "Preview", "Reference role", "Subject description", "Name", "Path", "Save"])
        header = self.refs_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.resizeSection(1, 122)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.resizeSection(2, 190)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        header.resizeSection(4, 180)
        header.setSectionResizeMode(5, QHeaderView.Fixed)
        header.resizeSection(5, 150)
        header.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.refs_table.setWordWrap(True)
        self.refs_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.refs_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.refs_table.setMinimumHeight(320)
        lay.addWidget(self.refs_table, 1)
        row = QHBoxLayout()
        self.btn_add_ref = QPushButton("Add reference image...", self.page_refs)
        self.btn_add_ref_folder = QPushButton("Add reference folder...", self.page_refs)
        self.btn_add_ref_folder.setToolTip("Add every supported image in a folder to the unlimited random Character reference pool.")
        self.btn_add_ref_folder.setVisible(False)
        self.btn_remove_ref = QPushButton("Remove selected", self.page_refs)
        self.btn_select_all_refs = QPushButton("Select all", self.page_refs)
        self.btn_clear_refs = QPushButton("Clear list", self.page_refs)
        self.btn_restore_generation_refs = QPushButton("Restore from Generation", self.page_refs)
        self.btn_restore_generation_refs.setToolTip("Restore removed and disabled packs/mods and reload saved subject descriptions from disk. Saved descriptions replace project copies.")
        self.btn_restore_generation_refs.clicked.connect(self._restore_generation_references)
        self.btn_select_all_refs.setToolTip("Select every reference row so role changes can be applied to the whole selection at once.")
        self.btn_clear_refs.setToolTip("Remove every reference image from the current project reference list.")
        row.addWidget(self.btn_add_ref); row.addWidget(self.btn_add_ref_folder); row.addWidget(self.btn_remove_ref); row.addWidget(self.btn_select_all_refs); row.addWidget(self.btn_clear_refs); row.addWidget(self.btn_restore_generation_refs); row.addStretch(1)
        outer.addLayout(row)
        self.btn_add_ref.clicked.connect(self._add_reference)
        self.btn_add_ref_folder.clicked.connect(self._add_reference_folder)
        self.btn_remove_ref.clicked.connect(self._remove_reference)
        self.btn_select_all_refs.clicked.connect(self._select_all_references)
        self.btn_clear_refs.clicked.connect(self._clear_reference_list)
        self.check_use_refpacks.toggled.connect(lambda checked: self._generation_reference_mode_changed("refpacks", checked))
        self.check_use_refmods.toggled.connect(lambda checked: self._generation_reference_mode_changed("refmods", checked))
        self._displayed_reference_mode = ""
        self.refs_table.itemChanged.connect(self._generation_reference_use_changed)
        self._displayed_reference_signature = None
        self._update_generation_reference_controls()
        self._reference_refresh_timer = QTimer(self)
        self._reference_refresh_timer.setInterval(1200)
        self._reference_refresh_timer.timeout.connect(self._refresh_generation_reference_rows)
        self._reference_refresh_timer.start()

    def _generation_reference_mode_changed(self, mode, checked):
        self._capture_reference_descriptions()
        if not self._displayed_reference_mode:
            self.project.references = self._refs_from_table()
        if checked:
            other = self.check_use_refmods if mode == "refpacks" else self.check_use_refpacks
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self.project.use_generation_refpacks = self.check_use_refpacks.isChecked()
        self.project.use_generation_refmods = self.check_use_refmods.isChecked()
        self._update_generation_reference_controls()
        self._populate_refs()

    def _update_generation_reference_controls(self):
        packs = self.check_use_refpacks.isChecked()
        mods = self.check_use_refmods.isChecked()
        active = packs or mods
        name = "refpack" if packs else "refmod"
        self.generation_reference_hint.setText(f"Create/select {name} in the main GrizzlyMax 'Generation' tab to use {name}(s).")
        self.generation_reference_hint.setVisible(active)
        for widget in (self.btn_add_ref, self.btn_add_ref_folder):
            widget.setEnabled(not active)
        for widget in (self.check_randomize_ref_characters, self.check_single_character_ref,
                       self.check_unlimited_random_refs):
            widget.setEnabled(True)
        self.btn_restore_generation_refs.setVisible(active)
        self.btn_clear_refs.setToolTip("Clear this project's reference selection; original files and Generation tab are unchanged.")


    def _build_analysis_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_analysis)
        box = QGroupBox("Analysis", body)
        form = QFormLayout(box)
        self.spin_sensitivity = QSpinBox(box); self.spin_sensitivity.setRange(0, 20); self.spin_sensitivity.setValue(10)
        self.spin_sensitivity.setToolTip("Beat detector sensitivity. 0 = strict/fewer peaks, 10 = normal, 20 = loose/more peaks.")
        form.addRow("Beat sensitivity:", self.spin_sensitivity)
        self.check_dance_timing = QCheckBox("Dance", box)
        self.check_dance_timing.setToolTip("Prefer 4/4 phrasing and beat-aligned cuts, with varied shot lengths. Off: original timing planner.")
        form.addRow("Music timing:", self.check_dance_timing)
        self.check_whisper_timing = QCheckBox("Use Whisper lyrics for shot timing", box)
        self.check_whisper_timing.setChecked(True)
        self.check_whisper_timing.setToolTip(
            "On: prefer lyric punctuation (comma, period, question mark or exclamation mark) and clear sung pauses as shot boundaries. "
            "Beat/energy analysis becomes supporting information. Off: use the normal beat/energy duration planner. If no lyrics are loaded, normal planning is used automatically."
        )
        form.addRow("Lyric-aware planning:", self.check_whisper_timing)
        self.check_visible_lyric_subtitles = QCheckBox("Generate visible lyric subtitles", box)
        self.check_visible_lyric_subtitles.setChecked(False)
        self.check_visible_lyric_subtitles.setToolTip(
            "Off (default): Whisper lyrics are audio/performance timing guidance only and must not appear as subtitles, captions, karaoke text or lyric overlays. "
            "On: MiniMax may render the current lyric phrase as visible subtitles. Text explicitly requested as a physical part of the scene remains independent of this option."
        )
        form.addRow("Visible lyrics:", self.check_visible_lyric_subtitles)
        lay.addWidget(box)
        row = QHBoxLayout()
        self.btn_analyze = QPushButton("Analyze track", self.page_analysis)
        self.btn_whisper = QPushButton("Transcribe lyrics with Whisper.cpp", self.page_analysis)
        self.btn_download_whisper = QPushButton("Download Whisper.cpp Small", self.page_analysis)
        self.btn_download_whisper.setToolTip(
            "Downloads the standalone multilingual Whisper.cpp Small model (~488 MiB) plus the small Windows runtime into presets/bin/whisper. "
            "It is independent of FrameVision's old Whisper environment and can be reused when this creator is added to the standalone MiniMax app."
        )
        self.btn_clear_lyrics = QPushButton("Treat as instrumental", self.page_analysis)
        row.addWidget(self.btn_analyze); row.addWidget(self.btn_whisper); row.addWidget(self.btn_download_whisper); row.addWidget(self.btn_clear_lyrics); row.addStretch(1)
        self.analysis_summary = QLabel("No analysis yet.", body); self.analysis_summary.setWordWrap(True); lay.addWidget(self.analysis_summary)
        self.lyrics_table = QTableWidget(0, 3, body)
        self.lyrics_table.setHorizontalHeaderLabels(["Start", "End", "Whisper phrase"])
        self.lyrics_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.lyrics_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.lyrics_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.lyrics_table.setMinimumHeight(360)
        lay.addWidget(self.lyrics_table, 1)
        outer.addLayout(row)
        self.btn_analyze.clicked.connect(self._start_analysis)
        self.btn_whisper.clicked.connect(self._start_whisper)
        self.btn_download_whisper.clicked.connect(self._download_whisper_cpp)
        self.btn_clear_lyrics.clicked.connect(self._clear_lyrics)
        self._update_whisper_buttons()

    def _build_director_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_director)
        top = QHBoxLayout()
        self.btn_plan = QPushButton("Create / rebuild shot plan", self.page_director)
        self.btn_refresh_prompts = QPushButton("Rebuild H3 Ref2VA prompts", self.page_director)
        top.addWidget(self.btn_plan); top.addWidget(self.btn_refresh_prompts); top.addStretch(1)
        note = QLabel(
            "Prompts are built in MiniMax-H3 full-reference format: subject definitions, reference retention, shot-by-shot description and explicit audio roles. "
            "Lyric/section boundaries that fall inside a generated clip become timestamped H3 shots while the supplied audio continues across the cut.",
            body,
        ); note.setWordWrap(True); lay.addWidget(note)
        self.shot_table = QTableWidget(0, 10, body)
        self.shot_table.setHorizontalHeaderLabels([
            "#", "Song range", "Edit", "MiniMax frames", "Gen", "Section", "Lyrics", "Internal cuts", "References", "Prompt"
        ])
        for col in (0, 2, 3, 4): self.shot_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        for col in (1, 5, 6, 7, 8, 9): self.shot_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.Stretch)
        self.shot_table.setWordWrap(True)
        self.shot_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.shot_table.verticalHeader().setDefaultSectionSize(72)
        self.shot_table.verticalHeader().setMinimumSectionSize(56)
        self.shot_table.setMinimumHeight(420)
        lay.addWidget(self.shot_table, 1)

        prompt_box = QGroupBox("Selected shot H3 prompt", body)
        prompt_lay = QVBoxLayout(prompt_box)
        self.shot_prompt_editor = QPlainTextEdit(prompt_box)
        self.shot_prompt_editor.setPlaceholderText("Select a shot above to view or edit its complete MiniMax-H3 Ref2VA prompt.")
        self.shot_prompt_editor.setMinimumHeight(260)
        self.shot_prompt_editor.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        prompt_lay.addWidget(self.shot_prompt_editor)
        lay.addWidget(prompt_box)

        outer.addLayout(top)
        self.btn_plan.clicked.connect(self._create_plan)
        self.btn_refresh_prompts.clicked.connect(self._rebuild_prompts)
        self.shot_table.itemChanged.connect(self._shot_table_item_changed)
        self.shot_table.itemSelectionChanged.connect(self._show_selected_shot_prompt)
        self.shot_prompt_editor.textChanged.connect(self._selected_shot_prompt_changed)

    def _build_generate_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_generate)
        row = QHBoxLayout()
        self.btn_generate_selected = QPushButton("Generate selected shot", self.page_generate)
        self.btn_generate_all = QPushButton("Generate all missing shots", self.page_generate)
        self.btn_stop_generation = QPushButton("Stop generation", self.page_generate)
        self.btn_stop_generation.setEnabled(False)
        self.btn_stop_generation.setToolTip("Stops the current direct MiniMax clip. When embedded in the standalone app, use the main Queue tab to cancel/requeue jobs.")
        if callable(getattr(self, "queue_adapter", None)):
            self.btn_stop_generation.setVisible(False)
        self.btn_assemble = QPushButton("Assemble final music video", self.page_generate)
        self.btn_open_output = QPushButton("Open output folder", self.page_generate)
        row.addWidget(self.btn_generate_selected); row.addWidget(self.btn_generate_all); row.addWidget(self.btn_stop_generation); row.addWidget(self.btn_assemble); row.addWidget(self.btn_open_output); row.addStretch(1)
        self.label_job_seed = QLabel("Job seed: auto (first generation locks one random seed for the whole job). Edit a shot's Seed value below to override it for retries.", body)
        self.label_job_seed.setWordWrap(True)
        lay.addWidget(self.label_job_seed)
        self.review_table = QTableWidget(0, 6, body)
        # Keep the compact/editable values at the left and give the remaining width
        # to Output.  Long Windows paths are much easier to inspect this way.
        self.review_table.setHorizontalHeaderLabels(["#", "Seed", "Status", "Frames", "Edit range", "Output"])
        self.review_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.review_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.review_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.review_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.review_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.review_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.review_table.setTextElideMode(Qt.ElideMiddle)
        self.review_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.review_table.setMinimumHeight(320)
        lay.addWidget(self.review_table, 1)

        preview_box = QGroupBox("Selected clip preview", body)
        preview_lay = QVBoxLayout(preview_box)
        self.review_preview = QLabel("Select a generated shot to preview it.", preview_box)
        self.review_preview.setAlignment(Qt.AlignCenter)
        self.review_preview.setMinimumHeight(180)
        self.review_preview.setMaximumHeight(280)
        # Do not use palette(base) here: when embedded, Qt's native palette may still
        # be light even though the standalone GUI uses a dark stylesheet.
        self.review_preview.setStyleSheet(
            "QLabel { border:1px solid #334556; background:#0b0f14; color:#9ab8d8; border-radius:5px; }"
        )
        preview_lay.addWidget(self.review_preview, 1)
        preview_actions = QHBoxLayout()
        self.btn_play_clip = QPushButton("Play selected clip", preview_box)
        self.btn_open_clip_folder = QPushButton("Open clip folder", preview_box)
        preview_actions.addWidget(self.btn_play_clip); preview_actions.addWidget(self.btn_open_clip_folder); preview_actions.addStretch(1)
        preview_lay.addLayout(preview_actions)
        lay.addWidget(preview_box)
        outer.addLayout(row)

        self.btn_generate_selected.clicked.connect(self._generate_selected)
        self.btn_generate_all.clicked.connect(self._generate_all)
        self.btn_stop_generation.clicked.connect(self._stop_generation)
        self.btn_assemble.clicked.connect(self._assemble)
        self.btn_open_output.clicked.connect(self._open_output_folder)
        self.btn_play_clip.clicked.connect(self._play_selected_clip)
        self.btn_open_clip_folder.clicked.connect(self._open_selected_clip_folder)
        self.review_table.itemSelectionChanged.connect(self._show_selected_clip_preview)
        self.review_table.itemChanged.connect(self._review_table_item_changed)
        self.review_table.cellDoubleClicked.connect(lambda _r, _c: self._play_selected_clip())

    def _build_settings_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_settings)
        clip = QGroupBox("Music Clip Creator", body)
        form = QFormLayout(clip)
        self.check_tela = QCheckBox("Use Tela native backend (experimental)", clip)
        self.check_tela.setToolTip("Default: Off (GrizzlyMax). Uses the saved Tela Ref2VA checkpoint, LoRA, steps and Spark settings. Song timing and final assembly remain unchanged.")
        form.addRow("Generation engine:", self.check_tela)
        tela_row = QHBoxLayout()
        self.edit_tela_root = QLineEdit(clip)
        self.edit_tela_root.setPlaceholderText(str(ROOT))
        self.edit_tela_root.setToolTip("Tela installation root, e.g. C:/tela. Default: FrameVision root. Must contain runtime/fv_tela, models/minimax_h3 and saved Tela settings.")
        browse_tela = QPushButton("Browse…", clip)
        browse_tela.clicked.connect(self._browse_tela_root)
        tela_row.addWidget(self.edit_tela_root, 1); tela_row.addWidget(browse_tela)
        form.addRow("Tela installation:", tela_row)
        self.combo_resolution = QComboBox(clip); self.combo_resolution.addItems(list(RESOLUTION_PRESETS.keys())); self.combo_resolution.setCurrentText("832 × 480")
        self.combo_aspect = QComboBox(clip); self.combo_aspect.addItems(["16:9", "9:16", "1:1"])
        form.addRow("Resolution:", self.combo_resolution); form.addRow("Aspect ratio:", self.combo_aspect)

        max_row = QHBoxLayout()
        self.slider_frames = QSlider(Qt.Horizontal, clip); self.slider_frames.setRange(0, len(MUSIC_FRAME_GRID) - 1); self.slider_frames.setValue(len(MUSIC_FRAME_GRID) - 1)
        self.label_frames = QLabel(clip)
        max_row.addWidget(self.slider_frames, 1); max_row.addWidget(self.label_frames)
        form.addRow("Maximum generated shot length:", max_row)
        self.slider_frames.setToolTip(
            "Sets the maximum MiniMax Ref2VA generation length used by the planner. The director may use shorter valid frame counts. "
            "Generated clips can include extra material at the beginning/end and are trimmed during final assembly."
        )
        self.spin_head = QDoubleSpinBox(clip); self.spin_head.setRange(0.0, 2.0); self.spin_head.setSingleStep(0.05); self.spin_head.setValue(0.35); self.spin_head.setSuffix(" s")
        self.spin_tail = QDoubleSpinBox(clip); self.spin_tail.setRange(0.0, 2.0); self.spin_tail.setSingleStep(0.05); self.spin_tail.setValue(0.45); self.spin_tail.setSuffix(" s")
        self.spin_snap = QDoubleSpinBox(clip); self.spin_snap.setRange(0.0, 3.0); self.spin_snap.setSingleStep(0.05); self.spin_snap.setValue(1.25); self.spin_snap.setSuffix(" s")
        form.addRow("Extra context before edit:", self.spin_head)
        form.addRow("Extra context after edit:", self.spin_tail)
        form.addRow("Phrase-boundary snap tolerance:", self.spin_snap)
        lay.addWidget(clip)

        inherited = QLabel(
            "MiniMax generation settings are inherited from the main standalone Settings tab. "
            "Model / hybrid checkpoint, LoRAs and strengths, steps, CFG, video/audio shift, sampler, scheduler, "
            "Ref2VA/model paths, VRAM Manager, Spectrum and Sage/Sol/SLA Attention are not duplicated here.",
            body,
        )
        inherited.setWordWrap(True)
        lay.addWidget(inherited)
        explanation = QLabel(
            "Timing rule: the song timeline is authoritative. MiniMax valid frame counts determine how much source footage is generated, "
            "then FFmpeg trims each source clip to its exact edit slot.",
            body,
        )
        explanation.setWordWrap(True); lay.addWidget(explanation); lay.addStretch(1)
        self.slider_frames.valueChanged.connect(self._update_frame_label)
        self._update_frame_label()

    def _browse_tela_root(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Tela installation root", _dialog_start_dir("music_tela_root", preferred=self.edit_tela_root.text(), fallback=ROOT))
        if folder:
            self.edit_tela_root.setText(folder)
            _remember_dialog_folder("music_tela_root", folder)

    # ---- state conversion ----
    def _commit_selected_shot_prompt(self) -> None:
        """Commit the visible Director editor text into the selected shot immediately."""
        if not hasattr(self, "shot_prompt_editor") or not hasattr(self, "shot_table"):
            return
        shot = self._selected_director_shot()
        if shot is None:
            return
        text = self.shot_prompt_editor.toPlainText()
        if shot.prompt != text:
            shot.prompt = text
        row = next((r for r, s in enumerate(self.project.shots) if s.index == shot.index), -1)
        if row >= 0:
            item = self.shot_table.item(row, 9)
            if item is not None and item.text() != text:
                self.shot_table.blockSignals(True)
                item.setText(text)
                self.shot_table.blockSignals(False)

    def _read_main_gui_generation_settings(self) -> Dict[str, Any]:
        """Read one authoritative MiniMax generation configuration.

        When embedded, the host callback first saves and returns the live main-GUI
        settings. When launched independently, fall back to the same persisted file.
        """
        if callable(getattr(self, "settings_provider", None)):
            try:
                data = self.settings_provider()
                if isinstance(data, dict):
                    return dict(data)
            except (AttributeError, RuntimeError):
                # The Music Clip tab is constructed before the main Settings tab,
                # so some host widgets do not exist yet during initial restore.
                # Fall back to the already-saved main GUI settings for startup only.
                pass
        try:
            if MAIN_GUI_SETTINGS_PATH.is_file():
                data = json.loads(_read_text_tolerant(MAIN_GUI_SETTINGS_PATH))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return dict(getattr(self.project, "generation_settings_snapshot", {}) or {})

    def _refresh_generation_settings_snapshot(self) -> Dict[str, Any]:
        data = self._read_main_gui_generation_settings()
        if data:
            # Keep the complete main-GUI snapshot in the job manifest for review.
            self.project.generation_settings_snapshot = data
            # Populate legacy scalar fields too, only for backward compatibility with
            # older manifests/tools that know these names. They are no longer UI-owned.
            self.project.steps = int(data.get("steps", self.project.steps))
            self.project.cfg = float(data.get("cfg", self.project.cfg))
            self.project.shift = float(data.get("shift", self.project.shift))
            self.project.audio_shift = float(data.get("audio_shift", self.project.audio_shift))
            self.project.ref_image_size = str(data.get("ref_size", self.project.ref_image_size) or self.project.ref_image_size)
            self.project.vram_manager_enabled = bool(data.get("vram_manager_enabled", self.project.vram_manager_enabled))
            self.project.vram_auto_bypass = bool(data.get("vram_manager_auto_bypass", self.project.vram_auto_bypass))
            self.project.sage_attention = bool(data.get("sage_attention_enabled", False))
            self.project.spectrum = bool(data.get("spectrum_enabled", False))
            self.project.use_hybrid_model = bool(data.get("use_hybrid_model", False))
            self.project.hybrid_model_path = str(data.get("hybrid_model", "") or "")
            loras = data.get("loras", []) or []
            first = next((x for x in loras if isinstance(x, dict) and str(x.get("path", "") or "").strip()), None)
            self.project.turbo_lora_path = str(first.get("path", "") or "") if first else ""
            self.project.turbo_lora_strength = float(first.get("strength", 1.0)) if first else 1.0
        return data

    def _pull_ui(self) -> None:
        # The Director prompt editor is authoritative. Commit it before ANY save,
        # queue, generation, restart autosave, or project-state snapshot.
        self._commit_selected_shot_prompt()
        self.project.audio_path = self.edit_audio.text().strip()
        self.project.output_dir = self.edit_output.text().strip() or str(OUTPUT_ROOT)
        self.project.title = self.edit_title.text().strip()
        self.project.random_seed_per_clip = self.check_random_seed_per_clip.isChecked()
        self.project.main_idea = self.edit_idea.toPlainText().strip()
        self.project.style_theme = self.edit_style.text().strip()
        self.project.characters_subjects = self.edit_subjects.toPlainText().strip()
        self.project.locations_world = self.edit_world.text().strip()
        self.project.camera_choreography = self.edit_camera.text().strip()
        self.project.beat_sensitivity = self.spin_sensitivity.value()
        self.project.dance_timing = self.check_dance_timing.isChecked()
        self.project.whisper_timing_enabled = self.check_whisper_timing.isChecked()
        self.project.visible_lyric_subtitles = self.check_visible_lyric_subtitles.isChecked()
        self.project.use_tela = self.check_tela.isChecked()
        self.project.tela_root = self.edit_tela_root.text().strip()
        self.project.resolution = self.combo_resolution.currentText()
        self.project.aspect = self.combo_aspect.currentText()
        self.project.max_frames = MUSIC_FRAME_GRID[self.slider_frames.value()]
        self.project.head_padding = self.spin_head.value()
        self.project.tail_padding = self.spin_tail.value()
        self.project.phrase_snap_tolerance = self.spin_snap.value()
        # Generation/runtime options come from the main MiniMax GUI and are
        # snapshotted only when a generation job is actually prepared. This keeps
        # an old project's historical generation snapshot intact while merely reviewing it.
        self.project.use_generation_refpacks = self.check_use_refpacks.isChecked()
        self.project.use_generation_refmods = self.check_use_refmods.isChecked()
        self.project.fixed_cast_prompt_mode = bool(self.check_fixed_cast_prompt.isChecked())
        self.project.help_avoid_duplicates = bool(self.check_help_avoid_duplicates.isChecked())
        self.project.randomize_reference_characters = bool(self.check_randomize_ref_characters.isChecked())
        self.project.unlimited_random_references = bool(self.project.randomize_reference_characters and self.check_unlimited_random_refs.isChecked())
        self.project.single_character_reference_per_clip = bool(self.check_single_character_ref.isChecked())
        self._capture_reference_descriptions()
        self.project.references = self._refs_from_table()
        if _generation_reference_mode(self.project):
            self._refresh_generation_settings_snapshot()

    def _sync_ui_from_project(self) -> None:
        p = self.project
        self.edit_audio.setText(p.audio_path); self.edit_output.setText(p.output_dir or str(OUTPUT_ROOT)); self.edit_title.setText(p.title)
        self.check_random_seed_per_clip.blockSignals(True)
        self.check_random_seed_per_clip.setChecked(bool(p.random_seed_per_clip))
        self.check_random_seed_per_clip.blockSignals(False)
        self.edit_idea.setPlainText(p.main_idea); self.edit_style.setText(p.style_theme); self.edit_subjects.setPlainText(p.characters_subjects); self.edit_world.setText(p.locations_world); self.edit_camera.setText(p.camera_choreography)
        self.spin_sensitivity.setValue(p.beat_sensitivity)
        self.check_dance_timing.setChecked(bool(p.dance_timing))
        self.check_whisper_timing.setChecked(bool(getattr(p, "whisper_timing_enabled", True)))
        self.check_visible_lyric_subtitles.setChecked(bool(getattr(p, "visible_lyric_subtitles", False)))
        self.check_tela.setChecked(bool(p.use_tela))
        self.edit_tela_root.setText(p.tela_root)
        self.combo_resolution.setCurrentText(p.resolution if p.resolution in RESOLUTION_PRESETS else "832 × 480")
        self.combo_aspect.setCurrentText(p.aspect if p.aspect in ("16:9", "9:16", "1:1") else "16:9")
        nearest_idx = min(range(len(MUSIC_FRAME_GRID)), key=lambda i: abs(MUSIC_FRAME_GRID[i] - int(p.max_frames or MUSIC_FRAME_DEFAULT_MAX)))
        self.slider_frames.setValue(nearest_idx)
        self.spin_head.setValue(p.head_padding); self.spin_tail.setValue(p.tail_padding); self.spin_snap.setValue(p.phrase_snap_tolerance)
        self.check_use_refpacks.blockSignals(True)
        self.check_use_refmods.blockSignals(True)
        self.check_use_refpacks.setChecked(bool(getattr(p, "use_generation_refpacks", False)))
        self.check_use_refmods.setChecked(bool(getattr(p, "use_generation_refmods", False)) and not self.check_use_refpacks.isChecked())
        self.check_use_refpacks.blockSignals(False)
        self.check_use_refmods.blockSignals(False)
        self._update_generation_reference_controls()
        self.check_fixed_cast_prompt.setChecked(bool(getattr(p, "fixed_cast_prompt_mode", False)))
        self.check_help_avoid_duplicates.setChecked(bool(getattr(p, "help_avoid_duplicates", False)))
        self.check_randomize_ref_characters.setChecked(bool(getattr(p, "randomize_reference_characters", False)))
        self.check_unlimited_random_refs.setChecked(bool(getattr(p, "unlimited_random_references", False)))
        self.check_single_character_ref.setChecked(bool(getattr(p, "single_character_reference_per_clip", False)))
        self._update_unlimited_random_ref_controls()
        self._populate_refs(); self._populate_analysis(); self._populate_shots(); self._populate_review(); self._update_frame_label()

    def _project_dict(self) -> Dict[str, Any]:
        self._pull_ui()
        return asdict(self.project)

    @staticmethod
    def _project_from_dict(data: Dict[str, Any]) -> MusicProject:
        p = MusicProject()
        simple_fields = [k for k in p.__dataclass_fields__ if k not in ("references", "lyrics", "analysis", "shots")]
        for key in simple_fields:
            if key in data:
                setattr(p, key, data[key])
        p.references = [ReferenceAsset(**x) for x in data.get("references", []) if isinstance(x, dict)]
        p.lyrics = [LyricSegment(**x) for x in data.get("lyrics", []) if isinstance(x, dict)]
        a = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
        p.analysis = AnalysisResult(
            duration=float(a.get("duration", 0.0) or 0.0),
            beats=[Beat(**x) for x in a.get("beats", []) if isinstance(x, dict)],
            sections=[Section(**x) for x in a.get("sections", []) if isinstance(x, dict)],
        )
        shot_fields = set(MusicShot.__dataclass_fields__)
        p.shots = [MusicShot(**{k: v for k, v in x.items() if k in shot_fields}) for x in data.get("shots", []) if isinstance(x, dict)]
        return p

    def _ensure_project_output_folder(self, reset_generated_state: bool = True) -> Path:
        """Bind output to the current title+track pair and create its persistent manifest."""
        title = self.edit_title.text().strip() if hasattr(self, "edit_title") else self.project.title
        audio = self.edit_audio.text().strip() if hasattr(self, "edit_audio") else self.project.audio_path
        identity = _music_project_identity(title, audio)
        if not identity:
            return Path(self.project.output_dir or OUTPUT_ROOT)

        previous_identity = str(self.project.output_identity or "")
        if previous_identity and previous_identity != identity:
            # A title/track identity change starts a new output job, but the existing
            # project may already have a locked generation seed. Ask whether that
            # seed should be carried into the new job or replaced with a fresh one.
            try:
                previous_job_seed = int(getattr(self.project, "job_seed", -1))
            except Exception:
                previous_job_seed = -1
            if previous_job_seed >= 0 and not self.project.random_seed_per_clip:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Question)
                box.setWindowTitle("Seed for new job")
                box.setText(f"The previous job used seed {previous_job_seed}.")
                box.setInformativeText(
                    "Do you want the newly named job to reuse that seed, or start fresh with a new random seed?"
                )
                keep_btn = box.addButton("Use same seed again", QMessageBox.ButtonRole.AcceptRole)
                fresh_btn = box.addButton("Start fresh with random seed", QMessageBox.ButtonRole.ActionRole)
                box.setDefaultButton(fresh_btn)
                box.exec()
                if box.clickedButton() is fresh_btn:
                    fresh_seed = self._next_job_seed()
                    while fresh_seed == previous_job_seed:
                        fresh_seed = self._next_job_seed()
                    self.project.job_seed = fresh_seed
                    # Any per-shot seeds inherited from the old job must follow the
                    # new job seed on the next generation instead of silently keeping
                    # the previous value.
                    for shot in self.project.shots:
                        shot.seed = -1
                    try:
                        self._update_job_seed_label()
                        self._populate_review()
                    except Exception:
                        pass
                else:
                    # Explicitly preserve both the job seed and any per-shot retry
                    # overrides when the user chooses reproducibility.
                    self.project.job_seed = previous_job_seed

            self.project.project_id = ""
            self.project.created_at = ""
            self.project.updated_at = ""
            self.project_path = ""

        if self.project.output_identity == identity and self.project.output_dir:
            out = Path(self.project.output_dir)
            self.project_path = str(out / PROJECT_MANIFEST_NAME)
            _persist_project_manifest(self.project, snapshot_assets=True)
            return out

        label = _safe_stem(title or (Path(audio).stem if audio else "music_project")) or "music_project"
        track_label = _safe_stem(Path(audio).stem) if audio else ""
        if track_label and track_label.casefold() != label.casefold():
            label = f"{label}__{track_label}"

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        base = OUTPUT_ROOT / label
        candidate = base
        serial = 2
        while candidate.exists():
            marker = candidate / PROJECT_MARKER_NAME
            try:
                if marker.is_file():
                    data = json.loads(_read_text_tolerant(marker))
                    if str(data.get("identity") or "") == identity:
                        break
                elif not any(candidate.iterdir()):
                    break
            except Exception:
                pass
            candidate = Path(str(base) + f"_{serial}")
            serial += 1

        old_identity = previous_identity
        candidate.mkdir(parents=True, exist_ok=True)
        if not self.project.project_id:
            try:
                existing_manifest = candidate / PROJECT_MANIFEST_NAME
                existing_marker = candidate / PROJECT_MARKER_NAME
                existing = {}
                if existing_manifest.is_file():
                    existing = json.loads(_read_text_tolerant(existing_manifest))
                elif existing_marker.is_file():
                    existing = json.loads(_read_text_tolerant(existing_marker))
                self.project.project_id = str(existing.get("project_id") or "")
                self.project.created_at = str(existing.get("created_at") or "")
            except Exception:
                pass
        if not self.project.project_id:
            self.project.project_id = uuid.uuid4().hex
        if not self.project.created_at:
            self.project.created_at = _utc_now_iso()

        self.project.output_identity = identity
        self.project.output_dir = str(candidate)
        if hasattr(self, "edit_output"):
            self.edit_output.setText(str(candidate))

        if reset_generated_state and old_identity and old_identity != identity:
            for shot in self.project.shots:
                shot.output_path = ""
                if shot.status == "Generated":
                    shot.status = "Planned"
        self.project_path = str(candidate / PROJECT_MANIFEST_NAME)
        _persist_project_manifest(self.project, snapshot_assets=True)
        return candidate

    # ---- project file operations ----
    def _new_project(self) -> None:
        # Keep user generation preferences when starting a new project. Project-specific
        # material (song, creative brief, references, analysis and shots) is cleared.
        self._pull_ui()
        old = self.project
        self.project = MusicProject(output_dir=str(OUTPUT_ROOT))
        for name in (
            "use_tela", "tela_root", "resolution", "aspect", "max_frames", "head_padding", "tail_padding",
            "phrase_snap_tolerance", "beat_sensitivity", "dance_timing", "whisper_timing_enabled", "visible_lyric_subtitles", "random_seed_per_clip",
            "use_generation_refpacks", "use_generation_refmods", "randomize_reference_characters", "fixed_cast_prompt_mode", "help_avoid_duplicates", "unlimited_random_references", "single_character_reference_per_clip",
        ):
            setattr(self.project, name, getattr(old, name))
        self._refresh_generation_settings_snapshot()
        self.project.project_id = ""
        self.project.created_at = ""
        self.project.updated_at = ""
        self.project_path = ""
        _cleanup_music_clip_temp_artifacts()
        self._sync_ui_from_project()
        self.status.setText("New project.")
        self._save_settings()
        self._write_autosave(force=True)

    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select master song", _dialog_start_dir("music_audio", fallback=ROOT), "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*.*)")
        if path:
            _remember_dialog_folder("music_audio", path)
            self.edit_audio.setText(path)
            if not self.edit_title.text().strip(): self.edit_title.setText(Path(path).stem)
            # A newly selected track invalidates the old project's output binding.
            # Do not create the replacement folder yet: the user may still rename the
            # project before Analyze/Create plan. That avoids leaving empty test folders.
            self.project.audio_path = path
            self.project.title = self.edit_title.text().strip()
            self.project.output_identity = ""
            self.project.output_dir = str(OUTPUT_ROOT)
            self.project.project_id = ""
            self.project.created_at = ""
            self.project.updated_at = ""
            self.project_path = ""
            self.edit_output.setText(str(OUTPUT_ROOT))
            for shot in self.project.shots:
                shot.output_path = ""
                if shot.status == "Generated":
                    shot.status = "Planned"
            dur = probe_duration(path)
            self.label_duration.setText(f"Duration: {_fmt_time(dur)} ({dur:.2f} s)" if dur else "Duration: unknown")

    def _browse_output(self) -> None:
        current_output = self.edit_output.text().strip()
        preferred_output = current_output if current_output and Path(current_output) != OUTPUT_ROOT else None
        path = QFileDialog.getExistingDirectory(self, "Select project output folder", _dialog_start_dir("music_output", preferred_output, OUTPUT_ROOT))
        if path:
            _remember_dialog_folder("music_output", path)
            self.edit_output.setText(path)

    def _save_project(self, force_as: bool = False) -> None:
        """Compatibility entry point: project saving is automatic and job-folder scoped."""
        self._pull_ui()
        self._ensure_project_output_folder(reset_generated_state=False)
        manifest = _persist_project_manifest(self.project, snapshot_assets=True)
        if manifest is not None:
            self.project_path = str(manifest)
            self.status.setText(f"Project autosaved: {manifest.parent.name}")
        self._save_settings()
        self._write_autosave(force=True)

    def _open_project(self) -> None:
        preferred = self.project.output_dir if self.project.output_dir and Path(self.project.output_dir).is_dir() else None
        folder = QFileDialog.getExistingDirectory(self, "Load MiniMax music job folder", _dialog_start_dir("music_projects", preferred, OUTPUT_ROOT))
        if not folder:
            return
        _remember_dialog_folder("music_projects", folder)
        try:
            project, manifest = _load_project_manifest(Path(folder))
            self.project = project
            self.project_path = str(manifest)
            self._sync_ui_from_project()
            self.status.setText(f"Loaded project {self.project.project_id[:8]}: {manifest.parent.name}")
            _persist_project_manifest(self.project, snapshot_assets=True)
            self._write_autosave(force=True)
        except Exception as exc:
            QMessageBox.critical(self, "Load project failed", str(exc))

    # ---- refs ----
    def _unlimited_random_refs_enabled(self) -> bool:
        return bool(
            getattr(self, "check_randomize_ref_characters", None)
            and self.check_randomize_ref_characters.isChecked()
            and getattr(self, "check_unlimited_random_refs", None)
            and self.check_unlimited_random_refs.isChecked()
        )

    def _update_unlimited_random_ref_controls(self, *_args) -> None:
        random_on = bool(getattr(self, "check_randomize_ref_characters", None) and self.check_randomize_ref_characters.isChecked())
        unlimited_on = bool(random_on and getattr(self, "check_unlimited_random_refs", None) and self.check_unlimited_random_refs.isChecked())
        if getattr(self, "check_unlimited_random_refs", None) is not None:
            self.check_unlimited_random_refs.setVisible(random_on)
        if getattr(self, "btn_add_ref_folder", None) is not None:
            self.btn_add_ref_folder.setVisible(unlimited_on)

    @staticmethod
    def _supported_reference_image(path: str | Path) -> bool:
        return Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def _append_reference_paths(self, paths: Sequence[str]) -> None:
        current = self._refs_from_table()
        unlimited = self._unlimited_random_refs_enabled()
        existing = {os.path.normcase(os.path.abspath(r.path)) for r in current if r.path}
        added = 0
        for path in paths:
            if not unlimited and len(current) >= 9:
                break
            if not self._supported_reference_image(path):
                continue
            norm = os.path.normcase(os.path.abspath(path))
            if norm in existing:
                continue
            current.append(ReferenceAsset(name=Path(path).stem, kind="Character", path=str(path), description=_read_subject_description(path)))
            existing.add(norm)
            added += 1
        self.project.references = current
        self._populate_refs()
        if paths and not unlimited and len(current) >= 9:
            self.status.setText("Reference pool is limited to 9. Enable Randomize reference characters and Unlimited random refs to load more.")
        elif added:
            self.status.setText(f"Added {added} reference image{'s' if added != 1 else ''}.")

    def _add_reference(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add MiniMax reference images", _dialog_start_dir("music_ref_images", fallback=ROOT), "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*.*)")
        if not paths:
            return
        _remember_dialog_folder("music_ref_images", paths[0])
        self._append_reference_paths(paths)

    def _add_reference_folder(self) -> None:
        if not self._unlimited_random_refs_enabled():
            return
        folder = QFileDialog.getExistingDirectory(self, "Add random reference folder", _dialog_start_dir("music_ref_images", fallback=ROOT))
        if not folder:
            return
        _remember_dialog_folder("music_ref_images", folder)
        root = Path(folder)
        paths = [str(p) for p in sorted(root.iterdir(), key=lambda x: x.name.lower()) if p.is_file() and self._supported_reference_image(p)]
        if not paths:
            QMessageBox.information(self, "No reference images", "That folder contains no supported image files.")
            return
        self._append_reference_paths(paths)

    def _generation_reference_use_changed(self, item):
        mode = getattr(self, "_displayed_reference_mode", "")
        if not mode or item.column() != 0:
            return
        path = self.refs_table.item(item.row(), 5)
        if path is None:
            return
        keys = set(self.project.generation_reference_disabled.get(mode, []))
        key = _subject_key(path.text())
        if item.checkState() == Qt.Checked:
            keys.discard(key)
        else:
            keys.add(key)
        self.project.generation_reference_disabled[mode] = sorted(keys)
        self.status.setText("Reference selection changed. Rebuild H3 Ref2VA prompts before generating.")

    def _restore_generation_references(self):
        mode = _generation_reference_mode(self.project)
        if not mode:
            return
        self._capture_reference_descriptions()
        # Explicit restore reloads saved descriptions, even when the selected
        # paths have not changed. Project copies otherwise shadow the sidecars.
        try:
            cfg = self._refresh_generation_settings_snapshot()
            rows = _generation_subject_rows(self.project, mode, list(cfg.get(mode) or []))
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Could not restore references", str(exc))
            return
        for path, _role in rows:
            saved = _read_saved_subject_description(path)
            if saved is not None:
                self.project.subject_descriptions[_subject_key(path)] = saved
        self.project.generation_reference_disabled.pop(mode, None)
        self.project.generation_reference_removed.pop(mode, None)
        self._populate_refs()
        self.status.setText("References and saved subject descriptions restored. Rebuild H3 Ref2VA prompts before generating.")

    def _remove_reference(self) -> None:
        rows = sorted({i.row() for i in self.refs_table.selectedIndexes()}, reverse=True)
        mode = getattr(self, "_displayed_reference_mode", "")
        if mode:
            self._capture_reference_descriptions()
            keys = set(self.project.generation_reference_removed.get(mode, []))
            keys.update(_subject_key(self.refs_table.item(row, 5).text()) for row in rows if self.refs_table.item(row, 5))
            self.project.generation_reference_removed[mode] = sorted(keys)
            self._populate_refs()
            self.status.setText("References removed from this project. Rebuild H3 Ref2VA prompts before generating.")
            return
        for row in rows: self.refs_table.removeRow(row)
        self.project.references = self._refs_from_table()

    def _select_all_references(self) -> None:
        if self.refs_table.rowCount() > 0:
            self.refs_table.selectAll()

    def _clear_reference_list(self) -> None:
        if self.refs_table.rowCount() <= 0:
            return
        answer = QMessageBox.question(
            self,
            "Clear reference list",
            "Remove all references from this project? Original files and Generation tab selections are kept.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        mode = getattr(self, "_displayed_reference_mode", "")
        if mode:
            self._capture_reference_descriptions()
            keys = set(self.project.generation_reference_removed.get(mode, []))
            keys.update(_subject_key(self.refs_table.item(row, 5).text()) for row in range(self.refs_table.rowCount()) if self.refs_table.item(row, 5))
            self.project.generation_reference_removed[mode] = sorted(keys)
            self._populate_refs()
            self.status.setText("Reference list cleared for this project. Restore from Generation to reuse the packs/mods.")
            return
        self.refs_table.setRowCount(0)
        self.project.references = []

    def _reference_role_changed(self, source_row: int, role: str) -> None:
        """Apply a role edit to every selected reference row when editing a selection."""
        role = _normalise_reference_kind(role)
        selected_rows = sorted({idx.row() for idx in self.refs_table.selectedIndexes()})
        target_rows = selected_rows if source_row in selected_rows and len(selected_rows) > 1 else [source_row]
        for row in target_rows:
            combo = self.refs_table.cellWidget(row, 2)
            if not isinstance(combo, QComboBox) or combo.currentText() == role:
                continue
            combo.blockSignals(True)
            combo.setCurrentText(role)
            combo.blockSignals(False)
        self.project.references = self._refs_from_table()

    def _capture_reference_descriptions(self):
        if not getattr(self, "_displayed_reference_mode", ""):
            return
        for row in range(self.refs_table.rowCount()):
            path, desc = self.refs_table.item(row, 5), self.refs_table.item(row, 3)
            if path and desc:
                self.project.subject_descriptions[_subject_key(path.text())] = desc.text().strip()

    def _refresh_generation_reference_rows(self):
        mode = _generation_reference_mode(self.project)
        if not mode or not self.isVisible():
            return
        if self.refs_table.state() == QAbstractItemView.State.EditingState:
            return
        cfg = self._read_main_gui_generation_settings()
        signature = (mode, tuple(cfg.get(mode) or []))
        if signature != self._displayed_reference_signature:
            self._capture_reference_descriptions()
            self._populate_refs()

    def _save_reference_row(self, button):
        for row in range(self.refs_table.rowCount()):
            if self.refs_table.cellWidget(row, 6) is button:
                try:
                    path = self.refs_table.item(row, 5).text()
                    desc = self.refs_table.item(row, 3).text().strip()
                    _save_subject_description(path, desc)
                    self._capture_reference_descriptions()
                    if not self._displayed_reference_mode:
                        self.project.references = self._refs_from_table()
                    self.status.setText(f"Saved subject description: {Path(path).with_suffix('.json')}")
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Could not save subject description", str(exc))
                return

    def _populate_refs(self) -> None:
        mode = _generation_reference_mode(self.project)
        self._displayed_reference_mode = mode
        self.refs_table.blockSignals(True); self.refs_table.setRowCount(0)
        # The table is the editable project reference pool. In unlimited-random
        # mode it must display the *entire* pool; otherwise the first UI refresh
        # would silently collapse the project back to nine refs. MiniMax still
        # receives at most nine refs per individual shot in auto_assign_references().
        visible_refs = self.project.references if self._unlimited_random_refs_enabled() else self.project.references[:9]
        if mode:
            cfg = self._refresh_generation_settings_snapshot()
            paths = list(cfg.get(mode) or [])
            self._displayed_reference_signature = (mode, tuple(paths))
            try:
                removed = set(self.project.generation_reference_removed.get(mode, []))
                disabled = set(self.project.generation_reference_disabled.get(mode, []))
                visible_refs = [ReferenceAsset(name=Path(path).stem, kind=role, path=path,
                    enabled=_subject_key(path) not in disabled,
                    description=self.project.subject_descriptions.get(_subject_key(path), _read_subject_description(path)))
                    for path, role in _generation_subject_rows(self.project, mode, paths) if _subject_key(path) not in removed]
            except (OSError, ValueError, KeyError) as exc:
                visible_refs = []
                self.generation_reference_hint.setText(f"Could not read selected references: {exc}")
        for ref in visible_refs:
            row = self.refs_table.rowCount(); self.refs_table.insertRow(row); self.refs_table.setRowHeight(row, 92)
            use = QTableWidgetItem(""); use.setFlags(use.flags() | Qt.ItemIsUserCheckable); use.setCheckState(Qt.Checked if ref.enabled else Qt.Unchecked); self.refs_table.setItem(row, 0, use)
            preview = QLabel(self.refs_table); preview.setAlignment(Qt.AlignCenter); preview.setMinimumSize(112, 78); preview.setMaximumSize(112, 78)
            pix = QPixmap(ref.path) if ref.path and Path(ref.path).is_file() else QPixmap()
            if not pix.isNull():
                preview.setPixmap(pix.scaled(108, 74, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                preview.setToolTip(ref.path)
            else:
                preview.setText("No preview")
            self.refs_table.setCellWidget(row, 1, preview)
            role_combo = QComboBox(self.refs_table)
            role_combo.addItems(list(REFERENCE_TYPES))
            if mode and role_combo.findText(ref.kind) < 0:
                role_combo.addItem(ref.kind)
            role_combo.setCurrentText(ref.kind if mode else _normalise_reference_kind(ref.kind))
            role_combo.setEnabled(not mode)
            if mode:
                use.setFlags((use.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            role_combo.setToolTip(
                "Character = reusable person/identity. Background / Location = recurring environment. Object / Prop = reusable item. "
                "Style / Mood = visual treatment. Picture / Composition anchor = use the image itself as framing/keyframe/shot-planning guidance. "
                "When multiple rows are selected, changing this role applies it to all selected rows."
            )
            role_combo.currentTextChanged.connect(lambda value, r=row: self._reference_role_changed(r, value))
            self.refs_table.setCellWidget(row, 2, role_combo)
            desc_item = QTableWidgetItem(ref.description or (_read_subject_description(ref.path) if not mode else ""))
            desc_item.setToolTip(ref.description or "For characters: describe the individual appearance/identity traits that should stay distinct from other refs.")
            self.refs_table.setItem(row, 3, desc_item)
            name_item = QTableWidgetItem(ref.name); name_item.setToolTip(ref.name)
            path_item = QTableWidgetItem(ref.path); path_item.setToolTip(ref.path)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            path_item.setFlags(path_item.flags() & ~Qt.ItemIsEditable)
            self.refs_table.setItem(row, 4, name_item); self.refs_table.setItem(row, 5, path_item)
            save = QPushButton("Save", self.refs_table)
            save.clicked.connect(lambda checked=False, b=save: self._save_reference_row(b))
            self.refs_table.setCellWidget(row, 6, save)
        self.refs_table.blockSignals(False)

    def _refs_from_table(self) -> List[ReferenceAsset]:
        if getattr(self, "_displayed_reference_mode", ""):
            return self.project.references
        refs: List[ReferenceAsset] = []
        for row in range(self.refs_table.rowCount()):
            def txt(col): return self.refs_table.item(row, col).text().strip() if self.refs_table.item(row, col) else ""
            role_widget = self.refs_table.cellWidget(row, 2)
            kind = _normalise_reference_kind(role_widget.currentText() if isinstance(role_widget, QComboBox) else txt(2))
            refs.append(ReferenceAsset(name=txt(4) or Path(txt(5)).stem, kind=kind, path=txt(5), description=txt(3), enabled=bool(self.refs_table.item(row,0) and self.refs_table.item(row,0).checkState() == Qt.Checked)))
        # Nine is the per-shot MiniMax input ceiling, not a project-pool ceiling.
        # Keep every row when unlimited random refs is enabled so _pull_ui(),
        # autosave and project persistence cannot throw away refs 10+.
        return refs if self._unlimited_random_refs_enabled() else refs[:9]

    # ---- one-click video clip workflow ----
    def create_video_clip(self) -> None:
        """Run the user-facing Music Clip workflow and enqueue the complete video.

        The standalone host routes its fixed bottom Generate button here while the
        Music Clip Creator tab is selected. Analysis/transcription/planning happen
        first; normal MiniMax queue jobs are then created for the physical shots,
        followed by one final trim/assembly queue job.
        """
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Music Clip Creator busy", "Wait for the current analysis or Whisper task to finish first.")
            return

        audio = self.edit_audio.text().strip()
        if not audio or not Path(audio).is_file():
            path, _ = QFileDialog.getOpenFileName(
                self, "Select master song for the video clip", _dialog_start_dir("music_audio", fallback=ROOT),
                "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*.*)"
            )
            if not path:
                return
            _remember_dialog_folder("music_audio", path)
            self.edit_audio.setText(path)
            if not self.edit_title.text().strip():
                self.edit_title.setText(Path(path).stem)
            audio = path

        self._pull_ui()
        self.project.audio_path = audio
        self._ensure_project_output_folder(reset_generated_state=True)
        self._one_click_active = True
        # Show the stage that is actually running; the user can still inspect/change tabs.
        self.tabs.setCurrentIndex(2)
        self._set_busy("Video clip: analyzing track structure...")
        self._run_worker(_analysis_task, self._one_click_analysis_done, audio, int(self.project.beat_sensitivity))

    def _one_click_start_worker_when_idle(self, fn, success, *args) -> None:
        # FunctionWorker emits its success signal immediately before QThread emits
        # finished. Wait for that tiny handoff window so chained one-click stages do
        # not trip the normal "A job is already running" protection.
        if self.worker is not None and self.worker.isRunning():
            QTimer.singleShot(60, lambda: self._one_click_start_worker_when_idle(fn, success, *args))
            return
        self._run_worker(fn, success, *args)

    def _one_click_analysis_done(self, result: AnalysisResult) -> None:
        self.project.analysis = result
        self._populate_analysis()
        self._write_autosave(force=True)

        if not bool(self.check_whisper_timing.isChecked()):
            self._one_click_build_plan_and_queue()
            return

        if _whisper_cpp_ready():
            self._set_busy("Video clip: transcribing lyrics with Whisper.cpp...")
            self._one_click_start_worker_when_idle(_whisper_task, self._one_click_whisper_done, self.project.audio_path)
            return

        answer = QMessageBox.question(
            self,
            "Whisper.cpp not installed",
            "Lyric-aware timing is enabled, but portable Whisper.cpp Small is not installed yet.\n\n"
            "Download it now to presets/bin/whisper?\n\n"
            "Choose No to continue this video with beat/energy timing only.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._set_busy("Video clip: downloading portable Whisper.cpp Small...")
            self._one_click_start_worker_when_idle(_download_whisper_cpp_task, self._one_click_whisper_downloaded)
        else:
            # Do not accidentally reuse lyrics from an older song/session.
            self.project.lyrics = []
            self._populate_analysis()
            self._one_click_build_plan_and_queue()

    def _one_click_whisper_downloaded(self, _path: str) -> None:
        self._update_whisper_buttons()
        self._set_busy("Video clip: transcribing lyrics with Whisper.cpp...")
        self._one_click_start_worker_when_idle(_whisper_task, self._one_click_whisper_done, self.project.audio_path)

    def _one_click_whisper_done(self, lyrics: List[LyricSegment]) -> None:
        self.project.lyrics = list(lyrics or [])
        self._populate_analysis()
        self._write_autosave(force=True)
        self._one_click_build_plan_and_queue()

    def _one_click_build_plan_and_queue(self) -> None:
        self.tabs.setCurrentIndex(3)
        self._pull_ui()
        if self.project.analysis.duration <= 0:
            self.project.analysis.duration = probe_duration(self.project.audio_path)
        try:
            self.project.shots = build_shot_plan(self.project)
            self.project.reference_random_seed = self._next_job_seed() if self.project.randomize_reference_characters else -1
            for shot in self.project.shots:
                shot.reference_names = auto_assign_references(self.project, shot)
                shot.prompt = build_default_prompt(self.project, shot)
            self._populate_shots()
            self._populate_review()
            self._write_autosave(force=True)
        except Exception as exc:
            self._one_click_active = False
            self._set_ready("Video clip planning failed.")
            QMessageBox.critical(self, "Video clip planning failed", str(exc))
            return

        if not self.project.shots:
            self._one_click_active = False
            self._set_ready("No shots were created.")
            QMessageBox.warning(self, "No shots", "The Director did not create any shots for this track.")
            return

        self.tabs.setCurrentIndex(4)
        self._sync_existing_generated_outputs()
        missing = [
            shot.index for shot in self.project.shots
            if not shot.output_path or not Path(shot.output_path).is_file() or shot.status == "Failed"
        ]

        if self._queue_mode_active():
            if missing:
                self._queue_shots(missing)
            # Assembly is deliberately enqueued last. The standalone queue therefore
            # reaches it only after all physical shot jobs ahead of it have finished.
            self._queue_assembly()
            self._one_click_active = False
            self._set_ready(
                f"Video clip queued: {len(missing)} shot{'s' if len(missing) != 1 else ''} + final trim/assembly."
                if missing else "All shot files already exist; final trim/assembly queued."
            )
            return

        # Direct/standalone helper fallback: generate first; assembly remains the
        # explicit next action because there is no host queue dependency mechanism.
        self._one_click_active = False
        if missing:
            self._generate_indices(missing)
        else:
            self._assemble()

    # ---- analysis ----
    def _require_audio(self) -> Optional[str]:
        path = self.edit_audio.text().strip()
        if not path or not Path(path).is_file(): QMessageBox.warning(self, "Song missing", "Select a readable master song first."); return None
        return path

    def _set_busy(self, text: str) -> None:
        self.progress.setRange(0, 0); self.status.setText(text)

    def _set_ready(self, text: str = "Ready.") -> None:
        self.progress.setRange(0, 1); self.progress.setValue(0); self.status.setText(text)

    def _run_worker(self, fn, success, *args) -> None:
        if self.worker is not None and self.worker.isRunning(): QMessageBox.information(self, "Busy", "A job is already running."); return
        self.worker = FunctionWorker(fn, *args); self.worker.progress.connect(self._worker_progress); self.worker.succeeded.connect(success); self.worker.failed.connect(self._worker_failed); self.worker.finished.connect(lambda: self.progress.setRange(0,1)); self.worker.start()

    def _worker_progress(self, text: str) -> None:
        marker = "__MINIMAX_SHOT_DONE__|"
        fail_marker = "__MINIMAX_SHOT_FAILED__|"
        if text.startswith(marker):
            parts = text.split("|", 2)
            if len(parts) == 3:
                try:
                    index = int(parts[1]); output_path = parts[2]
                    for shot in self.project.shots:
                        if shot.index == index:
                            shot.output_path = output_path; shot.status = "Generated"; break
                    self._populate_review(select_index=index)
                    self._write_autosave(force=True)
                    self.status.setText(f"Shot {index} finished. Continuing with the remaining shots...")
                    return
                except Exception:
                    pass
        elif text.startswith(fail_marker):
            parts = text.split("|", 2)
            if len(parts) >= 2:
                try:
                    index = int(parts[1])
                    for shot in self.project.shots:
                        if shot.index == index:
                            shot.status = "Failed"; break
                    self._populate_review(select_index=index)
                    self.status.setText(f"Shot {index} failed. Continuing with the remaining shots...")
                    return
                except Exception:
                    pass
        self.status.setText(text)

    def _worker_failed(self, message: str) -> None:
        if hasattr(self, "btn_stop_generation"):
            self.btn_stop_generation.setEnabled(False)
        self._set_ready("Failed."); QMessageBox.critical(self, "MiniMax Music Clip Creator", message)

    def _start_analysis(self) -> None:
        audio = self._require_audio()
        if not audio: return
        self._pull_ui(); self._ensure_project_output_folder(reset_generated_state=True); self._set_busy("Analyzing track..."); self._run_worker(_analysis_task, self._analysis_done, audio, self.spin_sensitivity.value())

    def _analysis_done(self, result: AnalysisResult) -> None:
        self.project.analysis = result; self._populate_analysis(); self._set_ready("Music analysis complete.")

    def _update_whisper_buttons(self) -> None:
        ready = _whisper_cpp_ready()
        if hasattr(self, "btn_whisper"):
            self.btn_whisper.setEnabled(ready)
            self.btn_whisper.setToolTip(
                "Transcribe the selected song with the portable multilingual Whisper.cpp Small model."
                if ready else "Download Whisper.cpp Small first."
            )
        if hasattr(self, "btn_download_whisper"):
            self.btn_download_whisper.setText("Whisper.cpp Small installed" if ready else "Download Whisper.cpp Small")
            self.btn_download_whisper.setEnabled(not ready)

    def _download_whisper_cpp(self) -> None:
        if _whisper_cpp_ready():
            self._update_whisper_buttons()
            return
        self._set_busy("Downloading Whisper.cpp Small multilingual...")
        self._run_worker(_download_whisper_cpp_task, self._whisper_download_done)

    def _whisper_download_done(self, _path: str) -> None:
        self._update_whisper_buttons()
        self._set_ready("Whisper.cpp Small multilingual installed in presets/bin/whisper.")

    def _start_whisper(self) -> None:
        if not _whisper_cpp_ready():
            QMessageBox.information(self, "Whisper.cpp not installed", "Use the Download Whisper.cpp Small button first. It will be stored in presets/bin/whisper.")
            return
        audio = self._require_audio()
        if not audio: return
        self._set_busy("Transcribing lyrics with standalone Whisper.cpp..."); self._run_worker(_whisper_task, self._whisper_done, audio)

    def _whisper_done(self, lyrics: List[LyricSegment]) -> None:
        self.project.lyrics = lyrics; self._populate_analysis(); self._set_ready(f"Whisper.cpp produced {len(lyrics)} cleaned lyric phrases for safe shot timing." if lyrics else "Whisper.cpp found no lyric phrases; instrumental planning will be used.")

    def _clear_lyrics(self) -> None:
        self.project.lyrics = []; self._populate_analysis(); self.status.setText("Lyrics cleared. Planner will use instrumental timing.")

    def _populate_analysis(self) -> None:
        a = self.project.analysis
        dur = a.duration or (probe_duration(self.project.audio_path) if self.project.audio_path else 0.0)
        self.label_duration.setText(f"Duration: {_fmt_time(dur)} ({dur:.2f} s)" if dur else "Duration: not analyzed")
        mode = "Whisper lyric timing" if (self.project.whisper_timing_enabled and self.project.lyrics) else ("Lyrics loaded / default timing" if self.project.lyrics else "Instrumental/default timing")
        if self.project.dance_timing:
            mode = "Dance / beat-priority timing"
        self.analysis_summary.setText(f"{mode} • {len(a.beats)} beat candidates • {len(a.sections)} energy sections • {len(self.project.lyrics)} cleaned Whisper phrases")
        self.lyrics_table.setRowCount(0)
        for seg in self.project.lyrics:
            r = self.lyrics_table.rowCount(); self.lyrics_table.insertRow(r); self.lyrics_table.setItem(r,0,QTableWidgetItem(_fmt_time(seg.start))); self.lyrics_table.setItem(r,1,QTableWidgetItem(_fmt_time(seg.end))); self.lyrics_table.setItem(r,2,QTableWidgetItem(seg.text))

    # ---- director ----
    def _create_plan(self) -> None:
        audio = self._require_audio()
        if not audio: return
        self._pull_ui()
        self._ensure_project_output_folder(reset_generated_state=True)
        if self.project.analysis.duration <= 0:
            self.project.analysis.duration = probe_duration(audio)
        try:
            self.project.shots = build_shot_plan(self.project)
            for shot in self.project.shots:
                shot.reference_names = auto_assign_references(self.project, shot); shot.prompt = build_default_prompt(self.project, shot)
            self._populate_shots(); self._populate_review(); self.status.setText(f"Created {len(self.project.shots)} MiniMax shots.")
            self._write_autosave(force=True)
        except Exception as exc:
            QMessageBox.critical(self, "Planning failed", str(exc))

    def _rebuild_prompts(self) -> None:
        self._pull_ui()
        self.project.reference_random_seed = self._next_job_seed() if self.project.randomize_reference_characters else -1
        for shot in self.project.shots:
            shot.reference_names = auto_assign_references(self.project, shot); shot.prompt = build_default_prompt(self.project, shot)
        self._populate_shots(); self.status.setText("MiniMax-H3 Ref2VA prompts and reference suggestions rebuilt.")

    def _populate_shots(self) -> None:
        selected_index = None
        rows = sorted({i.row() for i in self.shot_table.selectedIndexes()})
        if rows and 0 <= rows[0] < len(self.project.shots):
            selected_index = self.project.shots[rows[0]].index
        self.shot_table.blockSignals(True); self.shot_table.setRowCount(0)
        select_row = -1
        for shot in self.project.shots:
            if shot.frames < 141:
                shot.internal_cuts = []
            r = self.shot_table.rowCount(); self.shot_table.insertRow(r)
            values = [
                str(shot.index), f"{_fmt_time(shot.edit_start)} – {_fmt_time(shot.edit_end)}", f"{shot.edit_duration:.2f}s",
                str(shot.frames), f"{shot.generation_duration:.2f}s", shot.section, shot.lyrics,
                ", ".join(_fmt_time(x) for x in shot.internal_cuts), ", ".join(shot.reference_names), shot.prompt,
            ]
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                if c not in (8, 9): item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.shot_table.setItem(r, c, item)
            self.shot_table.setRowHeight(r, 72)
            if selected_index == shot.index:
                select_row = r
        self.shot_table.blockSignals(False)
        if select_row >= 0:
            self.shot_table.selectRow(select_row)
        self._show_selected_shot_prompt()

    def _shot_table_item_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if not (0 <= row < len(self.project.shots)): return
        shot = self.project.shots[row]
        if item.column() == 8:
            allowed = {r.name for r in self._refs_from_table()}
            shot.reference_names = [x.strip() for x in item.text().split(",") if x.strip() in allowed][:9]
        elif item.column() == 9:
            shot.prompt = item.text().strip()
            if row in {i.row() for i in self.shot_table.selectedIndexes()}:
                self.shot_prompt_editor.blockSignals(True)
                self.shot_prompt_editor.setPlainText(shot.prompt)
                self.shot_prompt_editor.blockSignals(False)

    def _selected_director_shot(self) -> Optional[MusicShot]:
        rows = sorted({i.row() for i in self.shot_table.selectedIndexes()})
        if not rows or not (0 <= rows[0] < len(self.project.shots)):
            return None
        return self.project.shots[rows[0]]

    def _show_selected_shot_prompt(self) -> None:
        shot = self._selected_director_shot()
        self.shot_prompt_editor.blockSignals(True)
        if shot is None:
            self.shot_prompt_editor.clear()
            self.shot_prompt_editor.setPlaceholderText("Select a shot above to view or edit its complete MiniMax-H3 Ref2VA prompt.")
        else:
            self.shot_prompt_editor.setPlainText(shot.prompt or "")
        self.shot_prompt_editor.blockSignals(False)

    def _selected_shot_prompt_changed(self) -> None:
        self._commit_selected_shot_prompt()

    def _random_seed_mode_changed(self, checked: bool) -> None:
        self.project.random_seed_per_clip = bool(checked)
        self._update_job_seed_label()

    def _next_job_seed(self) -> int:
        return random.SystemRandom().randint(0, 2_147_483_647)

    def _ensure_job_seed(self) -> int:
        try:
            current = int(self.project.job_seed)
        except Exception:
            current = -1
        if current < 0:
            current = self._next_job_seed()
            self.project.job_seed = current
        return current

    def _prepare_generation_seeds(self, shot_indices: Sequence[int]) -> int:
        if self.project.random_seed_per_clip:
            # Also cover old projects, or a row manually reset to -1. Never reroll
            # a saved seed when retrying, queuing, or regenerating an existing shot.
            _assign_random_clip_seeds(self.project.shots)
            return -1  # no shared job seed in this mode
        base_seed = self._ensure_job_seed()
        target_set = {int(x) for x in shot_indices}
        for shot in self.project.shots:
            if shot.seed < 0:
                # Default behavior: one random seed is chosen once for the full job
                # and reused for every shot unless the user manually overrides a row.
                shot.seed = base_seed
            elif shot.index in target_set and shot.seed >= 0:
                # Explicit per-shot retry seed override; keep it as entered.
                pass
        return base_seed

    def _review_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 1:
            return
        row = item.row()
        if not (0 <= row < len(self.project.shots)):
            return
        shot = self.project.shots[row]
        text = (item.text() or "").strip()
        try:
            value = int(text) if text else -1
        except Exception:
            self.review_table.blockSignals(True)
            item.setText(str(shot.seed))
            self.review_table.blockSignals(False)
            reset_hint = "assign a new random clip seed" if self.project.random_seed_per_clip else "follow the job seed"
            QMessageBox.warning(self, "Invalid seed", f"Seed must be an integer. Use -1 to {reset_hint}.")
            return
        if value < -1:
            self.review_table.blockSignals(True)
            item.setText(str(shot.seed))
            self.review_table.blockSignals(False)
            QMessageBox.warning(self, "Invalid seed", "Seed must be -1 or a non-negative integer.")
            return
        shot.seed = value
        if value >= 0:
            self.status.setText(f"Shot {shot.index} seed override set to {value}.")
        else:
            if self.project.random_seed_per_clip:
                self.status.setText(f"Shot {shot.index} will receive a new random seed before generation.")
            else:
                self.status.setText(f"Shot {shot.index} will follow the job seed.")
        self._update_job_seed_label()
        self._write_autosave(force=True)

    def _update_job_seed_label(self) -> None:
        if self.project.random_seed_per_clip:
            self.label_job_seed.setText(
                "Random seed for every clip: ON (1–99,000,000 for new shots). "
                "Saved seeds are kept for retries. Enter -1 to assign a new random seed before generation."
            )
            return
        base = getattr(self.project, "job_seed", -1)
        if base is None or int(base) < 0:
            text = "Job seed: auto (first generation locks one random seed for the whole job). Edit a shot's Seed value below to override it for retries."
        else:
            overrides = sum(1 for s in self.project.shots if int(getattr(s, "seed", -1)) >= 0 and int(getattr(s, "seed", -1)) != int(base))
            if overrides:
                text = f"Job seed: {int(base)} ({overrides} shot override{'s' if overrides != 1 else ''}). Enter -1 in a shot row to follow the job seed again."
            else:
                text = f"Job seed: {int(base)}. All shots use this seed unless you enter a different value in the Seed column for a retry."
        self.label_job_seed.setText(text)

    # ---- generation / assembly ----
    def _sync_existing_generated_outputs(self) -> int:
        """Reconcile saved shot state with raw clips already present on disk."""
        if not self.project.shots:
            return 0
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        found = 0
        changed = False
        for shot in self.project.shots:
            active = _latest_shot_output(raw_dir, shot.index, shot.output_path)
            if active is not None:
                active_text = str(active)
                if shot.output_path != active_text or shot.status != "Generated":
                    shot.output_path = active_text
                    shot.status = "Generated"
                    changed = True
                found += 1
            elif shot.status == "Generated" or shot.output_path:
                shot.output_path = ""
                shot.status = "Planned"
                changed = True
        # Persist a discovered retry immediately so preview, assembly and the next
        # restart all agree on the same active file.
        if changed:
            try:
                _persist_project_manifest(self.project, snapshot_assets=False)
            except Exception:
                pass
        return found

    def _populate_review(self, select_index: Optional[int] = None) -> None:
        self._sync_existing_generated_outputs()
        current_index = select_index
        if current_index is None:
            rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
            if rows and 0 <= rows[0] < len(self.project.shots): current_index = self.project.shots[rows[0]].index
        self.review_table.blockSignals(True); self.review_table.setRowCount(0)
        select_row = -1
        for shot in self.project.shots:
            r = self.review_table.rowCount(); self.review_table.insertRow(r)
            output_path = str(shot.output_path or "")
            # Show the useful tail of a potentially very long path in the cell.
            # The complete path remains available by hovering the Output cell.
            output_display = output_path
            if output_path:
                try:
                    out = Path(output_path)
                    parent = out.parent.name
                    output_display = str(Path(parent) / out.name) if parent else out.name
                except Exception:
                    pass
            vals = [str(shot.index), str(shot.seed), shot.status, str(shot.frames), f"{_fmt_time(shot.edit_start)}–{_fmt_time(shot.edit_end)}", output_display]
            for c, value in enumerate(vals):
                item = QTableWidgetItem(value)
                if c != 1:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if c == 5 and output_path:
                    item.setToolTip(output_path)
                self.review_table.setItem(r, c, item)
            if current_index == shot.index: select_row = r
        self.review_table.blockSignals(False)
        self._update_job_seed_label()
        if select_row >= 0:
            self.review_table.selectRow(select_row)
        self._show_selected_clip_preview()

    def _selected_review_shot(self) -> Optional[MusicShot]:
        rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
        if not rows or not (0 <= rows[0] < len(self.project.shots)): return None
        return self.project.shots[rows[0]]

    def _video_thumbnail(self, video_path: str) -> Optional[QPixmap]:
        path = Path(video_path)
        if not path.is_file(): return None
        ffmpeg = ffmpeg_path()
        if not ffmpeg: return None
        preview_dir = OUTPUT_ROOT / "_preview_cache"; preview_dir.mkdir(parents=True, exist_ok=True)
        key = f"{path.stem}_{int(path.stat().st_mtime_ns)}.jpg"
        thumb = preview_dir / key
        if not thumb.is_file():
            subprocess.run([ffmpeg, "-y", "-ss", "0.5", "-i", str(path), "-frames:v", "1", "-vf", "scale=640:-2", str(thumb)], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not thumb.is_file(): return None
        pix = QPixmap(str(thumb))
        return None if pix.isNull() else pix

    def _show_selected_clip_preview(self) -> None:
        if not hasattr(self, "review_preview"): return
        shot = self._selected_review_shot()
        if not shot:
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText("Select a generated shot to preview it."); return
        if not shot.output_path or not Path(shot.output_path).is_file():
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText(f"Shot {shot.index}: {shot.status or 'Not generated yet'}"); return
        pix = self._video_thumbnail(shot.output_path)
        if pix is None:
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText(f"Shot {shot.index} generated. Use Play selected clip to review it."); return
        self.review_preview.setText("")
        self.review_preview.setPixmap(pix.scaled(640, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.review_preview.setToolTip(shot.output_path)

    def _play_selected_clip(self) -> None:
        shot = self._selected_review_shot()
        if not shot or not shot.output_path or not Path(shot.output_path).is_file():
            QMessageBox.information(self, "No clip", "Select a generated shot first."); return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(shot.output_path).resolve())))

    def _open_selected_clip_folder(self) -> None:
        shot = self._selected_review_shot()
        if not shot or not shot.output_path or not Path(shot.output_path).is_file():
            QMessageBox.information(self, "No clip", "Select a generated shot first."); return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(shot.output_path).resolve().parent)))

    def _queue_mode_active(self) -> bool:
        return callable(self.queue_adapter)

    def _prepare_shot_queue_job(self, shot: MusicShot) -> Dict[str, Any]:
        # A retry/recreate must use what is visible in Director right now, not a
        # regenerated project-Idea prompt and not a stale autosave copy.
        self._commit_selected_shot_prompt()
        _tela_music_validate(self.project)
        if not self.project.use_tela and not MINIMAX_PY.is_file():
            raise RuntimeError(f"MiniMax environment Python not found: {MINIMAX_PY}")
        if not self.project.use_tela and not GENERATE_REF.is_file():
            raise RuntimeError("MiniMax Ref2VA launcher not found: helpers/generate_ref.py")
        if not Path(self.project.audio_path).is_file():
            raise RuntimeError("The project song file is missing.")
        self._ensure_project_output_folder(reset_generated_state=True)
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        audio_dir = out_dir / "audio_chunks"
        raw_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_chunk = audio_dir / f"shot_{shot.index:03d}.wav"
        _extract_audio_slice(self.project.audio_path, audio_chunk, shot.generation_start, shot.frames / FPS)
        out_path, used_retry_name = _recreate_output_path(raw_dir, shot.index)
        if used_retry_name:
            self.status.setText(
                f"Shot {shot.index}: recreation uses a new output file {out_path.name} so the existing clip can stay open."
            )
        refs_by_name = {r.name: r for r in self.project.references if r.enabled and Path(r.path).is_file()}
        if _generation_reference_mode(self.project):
            selected_names = []
        elif bool(getattr(self.project, "randomize_reference_characters", False)):
            selected_names = [n for n in auto_assign_references(self.project, shot) if n in refs_by_name]
            shot.reference_names = list(selected_names)
        else:
            selected_names = [n for n in shot.reference_names if n in refs_by_name]
        if not selected_names:
            selected_names = [n for n in auto_assign_references(self.project, shot) if n in refs_by_name]
        if not selected_names and refs_by_name and not _generation_reference_mode(self.project):
            selected_names = [next(iter(refs_by_name))]
        selected_names = _limit_character_reference_names(self.project, selected_names, list(refs_by_name.values()))
        selected = [refs_by_name[n] for n in selected_names[:9]]
        if _generation_reference_mode(self.project):
            selected = []
        generation_prompt = build_generation_prompt(self.project, shot, selected)
        generation_prompt, reference_args = _music_reference_payload(self.project, generation_prompt, selected, shot)
        shot.generation_prompt = generation_prompt

        # Persist the exact text handed to MiniMax for audit/debugging. This makes it
        # impossible to confuse the Director editor, autosave state, and actual queue prompt.
        prompt_sidecar = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
        prompt_sidecar.write_text(generation_prompt, encoding="utf-8")

        width, height = RESOLUTION_PRESETS[self.project.resolution][self.project.aspect]
        gen_cfg = _effective_generation_settings(self.project)
        args = [
            "helpers/generate_ref.py",
            "--prompt", generation_prompt,
            "--width", str(width), "--height", str(height),
            "--frames", str(shot.frames), "--steps", str(int(gen_cfg.get("steps", 15))),
            "--cfg", str(float(gen_cfg.get("cfg", 1.0))), "--seed", str(shot.seed),
            "--shift", str(float(gen_cfg.get("shift", 12.0))), "--audio-shift", str(float(gen_cfg.get("audio_shift", 3.0))),
            "--sampler", str(gen_cfg.get("sampler", "euler") or "euler"),
            "--scheduler", str(gen_cfg.get("scheduler", "beta") or "beta"),
            "--ref-image-size", str(gen_cfg.get("ref_size", "match") or "match"),
            "--ref-audio", str(audio_chunk),
            "--lock-source-audio-index", "1",
            "--save-generated-audio-original", str(out_dir / "original" / out_path.name),
            "--output", str(out_path),
        ]
        actual_steps = int(gen_cfg.get("steps", 15))
        if self.project.use_tela:
            native, launch_env, actual_steps = _tela_music_command(self.project, shot, width, height, generation_prompt, reference_args, audio_chunk, out_path)
            queue_dir = out_dir / "_queue"
            queue_dir.mkdir(parents=True, exist_ok=True)
            snapshot = queue_dir / f"tela_shot_{shot.index:03d}_{uuid.uuid4().hex}.json"
            keys = ("TELA_MODELS", "COMFYUI_MODELS", "TELA_CACHE", "TELA_OUTPUT_DIR", "TELA_OVERWRITE", "NO_COLOR", "PATH")
            snapshot.write_text(json.dumps({"command": native, "env": {k: launch_env[k] for k in keys}, "output": str(out_path)}, ensure_ascii=False, indent=2), encoding="utf-8")
            args = ["helpers/minimax_music_clip.py", "--queue-tela-shot", str(snapshot)]
        else:
            _append_main_gui_generation_args(args, self.project)
            args += reference_args
        shot.output_path = str(out_path)
        shot.status = "Queued"
        return {
            "args": args,
            "output": str(out_path),
            "label": f"Music Clip Shot {shot.index}: {(self.project.title or _safe_stem(self.project.audio_path))}",
            "frames": int(shot.frames),
            "steps": actual_steps,
            "seed": int(shot.seed),
            "resolution": f"{width} × {height}",
            "prompt": generation_prompt,
            "music_prompt_file": str(prompt_sidecar),
            "music_shot_index": int(shot.index),
            "music_project_output": str(out_dir),
            "music_recreated_to_new_name": bool(used_retry_name),
        }

    def _queue_shots(self, indices: Sequence[int]) -> None:
        if not self._queue_mode_active():
            return
        self._pull_ui()
        self._refresh_generation_settings_snapshot()
        self._prepare_generation_seeds(list(indices))
        by_index = {s.index: s for s in self.project.shots}
        queued = 0
        try:
            _tela_music_validate(self.project)
            _selected_generation_assets(self.project)
            for index in indices:
                shot = by_index.get(int(index))
                if shot is None:
                    continue
                spec = self._prepare_shot_queue_job(shot)
                self.queue_adapter(spec)
                queued += 1
            self._populate_review(select_index=(int(indices[0]) if len(indices) == 1 else None))
            self._write_autosave(force=True)
            self.status.setText(f"Added {queued} Music Clip shot{'s' if queued != 1 else ''} to the MiniMax queue.")
        except Exception as exc:
            QMessageBox.critical(self, "Could not queue Music Clip shot", str(exc))

    def _queue_assembly(self) -> None:
        if not self._queue_mode_active():
            return
        self._pull_ui()
        self._sync_existing_generated_outputs()
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        for shot in self.project.shots:
            active = _latest_shot_output(raw_dir, shot.index, shot.output_path)
            if active is not None:
                shot.output_path = str(active)
        queue_dir = out_dir / "_queue"
        queue_dir.mkdir(parents=True, exist_ok=True)
        snapshot = queue_dir / f"assembly_project_{int(time.time() * 1000)}.json"
        snapshot.write_text(json.dumps(asdict(self.project), ensure_ascii=False, indent=2), encoding="utf-8")
        final = out_dir / f"{_safe_stem(self.project.title or self.project.audio_path)}_minimax_music_video.mp4"
        spec = {
            "args": ["helpers/minimax_music_clip.py", "--queue-assemble", str(snapshot)],
            "output": str(final),
            "label": f"Assemble Music Video: {(self.project.title or _safe_stem(self.project.audio_path))}",
            "frames": 0,
            "steps": 0,
            "seed": -1,
            "resolution": "Music assembly",
            "prompt": "Assemble trimmed Music Clip shots and mux the original master song.",
            "music_assembly": True,
            "music_project_output": str(out_dir),
        }
        self.queue_adapter(spec)
        self.status.setText("Added final Music Clip assembly to the MiniMax queue.")

    def external_queue_updated(self, job: Optional[Dict[str, Any]] = None) -> None:
        """Called by the standalone host when its queue changes or a Music Clip job ends."""
        changed = self._sync_existing_generated_outputs()
        if changed or (job and (job.get("music_shot_index") or job.get("music_assembly"))):
            self._populate_review(select_index=(int(job.get("music_shot_index")) if job and job.get("music_shot_index") else None))
            self._write_autosave(force=True)

    def _generate_selected(self) -> None:
        rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
        if not rows: QMessageBox.information(self, "Select shot", "Select a shot row first."); return
        indices = [self.project.shots[rows[0]].index]
        if self._queue_mode_active():
            self._queue_shots(indices)
            return
        self._generate_indices(indices)

    def _generate_all(self) -> None:
        self._sync_existing_generated_outputs()
        indices = [s.index for s in self.project.shots if not s.output_path or not Path(s.output_path).is_file() or s.status == "Failed"]
        if not indices: self.status.setText("All planned shots already have outputs."); return
        if self._queue_mode_active():
            self._queue_shots(indices)
            return
        self._generate_indices(indices)

    def _generate_indices(self, indices: List[int]) -> None:
        if not self.project.shots: QMessageBox.warning(self, "No plan", "Create a shot plan first."); return
        _GENERATION_CANCEL.clear()
        self.btn_stop_generation.setEnabled(True)
        self._pull_ui()
        self._refresh_generation_settings_snapshot()
        try:
            _tela_music_validate(self.project)
            _selected_generation_assets(self.project)
        except Exception as exc:
            self.btn_stop_generation.setEnabled(False)
            QMessageBox.warning(self, "Reference selection", str(exc))
            return
        self._ensure_project_output_folder(reset_generated_state=True)
        base_seed = self._prepare_generation_seeds(indices)
        selected_index = indices[0] if len(indices) == 1 else None
        self._populate_review(select_index=selected_index)
        seed_description = "individual clip seeds" if self.project.random_seed_per_clip else f"job seed {base_seed}"
        self._set_busy(f"Starting MiniMax Ref2VA generation... {seed_description}")
        self._write_autosave(force=True)
        self._run_worker(_generation_task, self._generation_done, self.project, indices)

    def _stop_generation(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            self.btn_stop_generation.setEnabled(False)
            return
        _GENERATION_CANCEL.set()
        self.btn_stop_generation.setEnabled(False)
        self.status.setText("Stopping MiniMax generation...")
        _terminate_generation_process_tree()

    def _generation_done(self, results: List[Dict[str, Any]]) -> None:
        by_index = {s.index: s for s in self.project.shots}
        failures = []
        cancelled = False
        for result in results:
            shot = by_index.get(int(result.get("index", -1)))
            if not shot: continue
            if result.get("ok"):
                shot.output_path = str(result.get("output_path") or ""); shot.status = "Generated"
            elif result.get("cancelled"):
                shot.status = "Planned"
                cancelled = True
            else:
                shot.status = "Failed"; failures.append(f"Shot {shot.index}: {result.get('message','failed')}")
        self.btn_stop_generation.setEnabled(False)
        self._populate_review()
        if cancelled or _GENERATION_CANCEL.is_set():
            self._set_ready("Generation stopped. Finished clips were kept; unfinished clips remain planned.")
        else:
            self._set_ready("Generation finished." if not failures else f"Generation finished with {len(failures)} failed shot(s).")
        if failures: QMessageBox.warning(self, "Some shots failed", "\n\n".join(failures[:5]))
        self._write_autosave(force=True)

    def _assemble(self) -> None:
        if not self.project.shots: QMessageBox.warning(self, "No plan", "Create and generate the shot plan first."); return
        if self._queue_mode_active():
            self._queue_assembly()
            return
        self._pull_ui(); self._set_busy("Assembling final music video..."); self._run_worker(_assembly_task, self._assembly_done, self.project)

    def _assembly_done(self, path: str) -> None:
        self._set_ready(f"Final video saved: {path}")
        self._write_autosave(force=True)
        QMessageBox.information(self, "Finished", f"Final music video saved:\n{path}")

    def _open_output_folder(self) -> None:
        self._pull_ui()
        path = self._ensure_project_output_folder(reset_generated_state=False)
        path.mkdir(parents=True, exist_ok=True); QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    # ---- working-session autosave ----
    def _autosave_payload(self, pull_ui: bool = True) -> Dict[str, Any]:
        """Return the complete recoverable working state.

        ``pull_ui`` must be False while *loading* a saved session. The widgets still
        contain their construction defaults at that point; pulling them would overwrite
        the just-restored project (idea text, references, LoRA, steps, etc.).
        """
        if pull_ui:
            self._pull_ui()
        return {
            "version": 2,
            "project_path": str(self.project_path or ""),
            "project": asdict(self.project),
        }

    def _load_autosave(self) -> bool:
        try:
            if not AUTOSAVE_PATH.is_file():
                return False
            data = json.loads(_read_text_tolerant(AUTOSAVE_PATH))
            if not isinstance(data, dict):
                return False
            # Current format wraps the project so we can also remember the explicit
            # project filename. Accept an old/direct project dict as a safe fallback.
            project_data = data.get("project") if isinstance(data.get("project"), dict) else data
            self.project = self._project_from_dict(project_data)
            self.project_path = str(data.get("project_path") or "") if isinstance(data.get("project"), dict) else ""
            # Critical: do NOT pull values from the not-yet-synchronised widgets here.
            # Doing that used to replace restored fields with UI defaults on every start.
            self._autosave_last_text = json.dumps(self._autosave_payload(pull_ui=False), ensure_ascii=False, sort_keys=True)
            return True
        except Exception:
            return False

    def _write_autosave(self, force: bool = False) -> None:
        try:
            self._commit_selected_shot_prompt()
            payload = self._autosave_payload()
            compare_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            if not force and compare_text == self._autosave_last_text:
                return
            AUTOSAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = AUTOSAVE_PATH.with_suffix(AUTOSAVE_PATH.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(AUTOSAVE_PATH))
            self._autosave_last_text = compare_text
            # Once a real job folder exists, that folder owns a complete project manifest.
            _persist_project_manifest(self.project, snapshot_assets=True)
            # Generation preferences also survive deliberate New Project/session resets.
            self._save_settings()
        except Exception:
            # Autosave must never interrupt generation or normal GUI use.
            pass

    def _start_autosave(self) -> None:
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(self._write_autosave)
        self._autosave_timer.start()
        # Create presets/setsave/minimax_music_clip.json immediately, even before
        # the first edit, so the persistence location is predictable.
        self._write_autosave(force=True)
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.connect(lambda: self._write_autosave(force=True))
            except Exception:
                pass

    # ---- settings ----
    def _update_frame_label(self) -> None:
        frames = MUSIC_FRAME_GRID[self.slider_frames.value()]
        self.label_frames.setText(f"{frames} frames (~{frames / FPS:.2f} s)")

    def _load_settings(self) -> None:
        """Load only Music Clip Creator-specific preferences.

        Generation/model/runtime settings intentionally live only in the main MiniMax GUI.
        """
        try:
            if SETTINGS_PATH.is_file():
                data = json.loads(_read_text_tolerant(SETTINGS_PATH))
                self.project.use_tela = bool(data.get("use_tela", False))
                self.project.tela_root = str(data.get("tela_root") or "")
                self.project.output_dir = str(data.get("output_dir") or self.project.output_dir)
                self.project.resolution = str(data.get("resolution") or self.project.resolution)
                self.project.aspect = str(data.get("aspect") or self.project.aspect)
                self.project.max_frames = int(data.get("max_frames") or self.project.max_frames)
                self.project.head_padding = float(data.get("head_padding", self.project.head_padding))
                self.project.tail_padding = float(data.get("tail_padding", self.project.tail_padding))
                self.project.phrase_snap_tolerance = float(data.get("phrase_snap_tolerance", self.project.phrase_snap_tolerance))
                self.project.random_seed_per_clip = bool(data.get("random_seed_per_clip", self.project.random_seed_per_clip))
                self.project.use_generation_refpacks = bool(data.get("use_generation_refpacks", False))
                self.project.use_generation_refmods = bool(data.get("use_generation_refmods", False)) and not self.project.use_generation_refpacks
                self.project.randomize_reference_characters = bool(data.get("randomize_reference_characters", self.project.randomize_reference_characters))
                self.project.help_avoid_duplicates = bool(data.get("help_avoid_duplicates", self.project.help_avoid_duplicates))
                self.project.unlimited_random_references = bool(data.get("unlimited_random_references", self.project.unlimited_random_references))
                self.project.single_character_reference_per_clip = bool(data.get("single_character_reference_per_clip", self.project.single_character_reference_per_clip))
        except Exception:
            pass
        self._refresh_generation_settings_snapshot()

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "use_tela": self.project.use_tela,
                "tela_root": self.project.tela_root,
                "output_dir": self.project.output_dir,
                "resolution": self.project.resolution,
                "aspect": self.project.aspect,
                "max_frames": self.project.max_frames,
                "head_padding": self.project.head_padding,
                "tail_padding": self.project.tail_padding,
                "phrase_snap_tolerance": self.project.phrase_snap_tolerance,
                "random_seed_per_clip": self.project.random_seed_per_clip,
                "use_generation_refpacks": self.project.use_generation_refpacks,
                "use_generation_refmods": self.project.use_generation_refmods,
                "randomize_reference_characters": self.project.randomize_reference_characters,
                "help_avoid_duplicates": self.project.help_avoid_duplicates,
                "unlimited_random_references": self.project.unlimited_random_references,
                "single_character_reference_per_clip": self.project.single_character_reference_per_clip,
            }
            SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass


class MiniMaxMusicClipWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MiniMax H3 Music Clip Creator")
        self.resize(1500, 900)
        self.setCentralWidget(MiniMaxMusicClipWidget(self))


def install_minimax_music_clip_tool(parent: QWidget, container: QWidget, queue_adapter=None) -> MiniMaxMusicClipWidget:
    """Small integration hook for FrameVision/standalone hosts."""
    widget = MiniMaxMusicClipWidget(container, queue_adapter=queue_adapter)
    layout = container.layout()
    if layout is None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(widget)
    return widget


def _queue_cli_main(argv: Sequence[str]) -> Optional[int]:
    if "--queue-tela-shot" in argv:
        try:
            pos = list(argv).index("--queue-tela-shot")
            data = json.loads(_read_text_tolerant(argv[pos + 1]))
            cmd = data["command"]
            env = os.environ.copy(); env.update(data["env"])
            print("Tela command: " + subprocess.list2cmdline(cmd), flush=True)
            cp = subprocess.run(cmd, cwd=str(ROOT), env=env)
            if cp.returncode:
                return cp.returncode
            output = Path(data["output"])
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f"Tela did not create expected output: {output}")
            print(f"Saved: {output}", flush=True)
            return 0
        except Exception as exc:
            print(f"Tela music shot failed: {exc}", file=sys.stderr, flush=True)
            return 2
    if "--queue-assemble" not in argv:
        return None
    try:
        pos = list(argv).index("--queue-assemble")
        project_path = Path(argv[pos + 1]).resolve()
        data = json.loads(_read_text_tolerant(project_path))
        project = MiniMaxMusicClipWidget._project_from_dict(data)
        result = _assembly_task(lambda text: print(text, flush=True), project)
        print(f"Saved final music video: {result}", flush=True)
        return 0
    except Exception as exc:
        print(f"Music Clip assembly failed: {exc}", file=sys.stderr, flush=True)
        return 2


def main() -> int:
    cli_rc = _queue_cli_main(sys.argv[1:])
    if cli_rc is not None:
        return cli_rc
    app = QApplication.instance() or QApplication(sys.argv)
    win = MiniMaxMusicClipWindow(); win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
