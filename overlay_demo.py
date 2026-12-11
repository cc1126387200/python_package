"""
跨平台（Windows / macOS）全屏透明桌面标注与多 AI 视觉助手（PySide6 + OpenAI SDK）

依赖：
    pip install PySide6 openai pynput
    # macOS 可选（用于隐藏 Dock 图标）：
    pip install pyobjc-framework-Cocoa

默认快捷键（均可在托盘右键 -> 设置 -> 快捷键中自定义）：
    - 截图并分析：  Ctrl+Alt+S（macOS 默认 Cmd+Alt+S）
    - 复制当前结果：Ctrl+Alt+C（macOS 默认 Cmd+Alt+C）
    - 切换 AI 模型：Ctrl+Alt+M（macOS 默认 Cmd+Alt+M）
    - 显隐结果区：  Ctrl+Alt+H（macOS 默认 Cmd+Alt+H）
    - 结果向上滚动：Ctrl+Alt+PageUp（macOS 默认 Cmd+Alt+PageUp）
    - 结果向下滚动：Ctrl+Alt+PageDown（macOS 默认 Cmd+Alt+PageDown）
    - 提高透明度：  Ctrl+Alt+Up（macOS 默认 Cmd+Alt+Up）
    - 降低透明度：  Ctrl+Alt+Down（macOS 默认 Cmd+Alt+Down）
    - 退出程序：    Ctrl+Alt+Q（macOS 默认 Cmd+Alt+Q）
"""

from __future__ import annotations

import base64
from collections.abc import Callable
import copy
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from openai import OpenAI
from PySide6.QtCore import QObject, QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAbstractTextDocumentLayout,
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QFont,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QTextDocument,
    QTextOption,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QSystemTrayIcon,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

try:
    from pynput import keyboard as pynput_keyboard
    from pynput import mouse as pynput_mouse
except ImportError:
    pynput_keyboard = None
    pynput_mouse = None


IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"

if IS_MACOS and getattr(sys, "frozen", False):
    BASE_DIR = Path.home() / "Library" / "Application Support" / "DesktopAIAssistant"
elif getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

DEFAULT_SCREENSHOT_DIR = BASE_DIR / "screenshots"
DEFAULT_CONFIG_PATH = BASE_DIR / "overlay_config.json"

# 默认环境变量 fallback
WORKSPACE_ID = os.environ.get("BAILIAN_WORKSPACE_ID", "ws-ki6upve5jh21301d")
BAILIAN_BASE_URL = (
    os.environ.get("DASHSCOPE_BASE_URL")
    or f"https://{WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)
BAILIAN_VISION_MODEL = (
    os.environ.get("DASHSCOPE_MODEL")
    or os.environ.get("ALI_MODEL")
    or "qwen4-max"
)
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1"
AI_PROMPT = "帮我分析图并做题，然后只给我问题的答案"

PROMPT_MODE_DEFAULT = "__default__"
PROMPT_MODE_CUSTOM = "__custom__"

PROVIDER_PRESETS: list[tuple[str, str]] = [
    ("阿里云百炼", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ("DeepSeek", "https://api.deepseek.com/v1"),
    ("OpenAI", "https://api.openai.com/v1"),
]

DEFAULT_FONT_FAMILY = "PingFang SC" if IS_MACOS else "Microsoft YaHei UI"
DEFAULT_MOD = "Cmd+Alt" if IS_MACOS else "Ctrl+Alt"

DEFAULT_HOTKEYS: dict[str, str] = {
    "screenshot": f"{DEFAULT_MOD}+S",
    "copy_result": f"{DEFAULT_MOD}+C",
    "switch_model": f"{DEFAULT_MOD}+M",
    "toggle_visibility": f"{DEFAULT_MOD}+H",
    "scroll_up": f"{DEFAULT_MOD}+PageUp",
    "scroll_down": f"{DEFAULT_MOD}+PageDown",
    "opacity_up": f"{DEFAULT_MOD}+Up",
    "opacity_down": f"{DEFAULT_MOD}+Down",
    "exit": f"{DEFAULT_MOD}+Q",
}

HOTKEY_LABELS: list[tuple[str, str]] = [
    ("screenshot", "截图并调用 AI 分析"),
    ("copy_result", "复制当前结果到剪贴板"),
    ("switch_model", "切换下一个 AI 模型"),
    ("toggle_visibility", "显示 / 隐藏结果区域"),
    ("scroll_up", "结果框向上滚动"),
    ("scroll_down", "结果框向下滚动"),
    ("opacity_up", "提高整体透明度 (+5%)"),
    ("opacity_down", "降低整体透明度 (-5%)"),
    ("exit", "退出程序"),
]

REPEATABLE_ACTIONS = frozenset({"scroll_up", "scroll_down", "opacity_up", "opacity_down"})

POSITION_OPTIONS: list[tuple[str, str]] = [
    ("top_left", "左上角"),
    ("top_center", "顶部居中"),
    ("top_right", "右上角"),
    ("middle_left", "左侧居中"),
    ("center", "屏幕正中"),
    ("middle_right", "右侧居中"),
    ("bottom_left", "左下角"),
    ("bottom_center", "底部居中"),
    ("bottom_right", "右下角"),
    ("custom", "自定义坐标 (可拖动定位)"),
]
POSITION_KEY_TO_LABEL = {k: v for k, v in POSITION_OPTIONS}
POSITION_LABEL_TO_KEY = {v: k for k, v in POSITION_OPTIONS}

MODIFIER_ORDER = ("Ctrl", "Cmd", "Alt", "Shift", "Win")


# ========================== 快捷键解析工具 ==========================
def parse_hotkey_tokens(combo: str) -> frozenset[str]:
    """将 'Ctrl+Alt+Up' 规范化为小写 token 集合。"""
    if not combo:
        return frozenset()
    alias = {
        "control": "ctrl",
        "option": "alt",
        "opt": "alt",
        "command": "cmd",
        "meta": "cmd" if IS_MACOS else "win",
        "super": "win",
        "plus": "=",
        "minus": "-",
        "pgup": "pageup",
        "pgdown": "pagedown",
    }
    tokens: set[str] = set()
    for part in combo.split("+"):
        t = part.strip().lower()
        if not t:
            continue
        tokens.add(alias.get(t, t))
    return frozenset(tokens)


def format_hotkey_string(modifiers: list[str], key_name: str) -> str:
    """按统一顺序格式化快捷键字符串。"""
    ordered_mods = [m for m in MODIFIER_ORDER if m in modifiers]
    return "+".join(ordered_mods + [key_name])


def qt_key_to_token(key: int) -> str | None:
    """将 Qt.Key 转换为可读键名。"""
    if Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
        return chr(key)
    if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
        return chr(key)
    if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F12:
        return f"F{key - Qt.Key.Key_F1 + 1}"
    special_map = {
        Qt.Key.Key_Up: "Up",
        Qt.Key.Key_Down: "Down",
        Qt.Key.Key_Left: "Left",
        Qt.Key.Key_Right: "Right",
        Qt.Key.Key_Space: "Space",
        Qt.Key.Key_Tab: "Tab",
        Qt.Key.Key_Home: "Home",
        Qt.Key.Key_End: "End",
        Qt.Key.Key_PageUp: "PageUp",
        Qt.Key.Key_PageDown: "PageDown",
        Qt.Key.Key_Equal: "=",
        Qt.Key.Key_Plus: "=",
        Qt.Key.Key_Minus: "-",
        Qt.Key.Key_BracketLeft: "[",
        Qt.Key.Key_BracketRight: "]",
    }
    return special_map.get(key)


# ========================== 配置管理（服务商 + 提示词库 + 模型） ==========================
def create_default_config(
    api_key: str | None = None,
    base_url: str = BAILIAN_BASE_URL,
    model: str = BAILIAN_VISION_MODEL,
    prompt: str = AI_PROMPT,
) -> dict:
    ali_key = (
        api_key
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("ALI_API_KEY")
        or ""
    ).strip()
    ds_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()

    return {
        "active_ai_id": "model_bailian_default",
        "default_prompt_id": "prompt_default",
        "providers": [
            {
                "id": "provider_bailian",
                "name": "阿里云百炼",
                "base_url": base_url,
                "api_key": ali_key,
            },
            {
                "id": "provider_deepseek",
                "name": "DeepSeek",
                "base_url": DEEPSEEK_BASE_URL,
                "api_key": ds_key,
            },
        ],
        "prompts": [
            {
                "id": "prompt_default",
                "name": "默认做题提示词",
                "content": prompt,
            }
        ],
        "ai_profiles": [
            {
                "id": "model_bailian_default",
                "name": f"百炼 - {model}",
                "provider_id": "provider_bailian",
                "model": model,
                "prompt_id": PROMPT_MODE_DEFAULT,
                "custom_prompt": "",
            },
            {
                "id": "model_deepseek_chat",
                "name": "DeepSeek - Chat",
                "provider_id": "provider_deepseek",
                "model": "deepseek-chat",
                "prompt_id": PROMPT_MODE_DEFAULT,
                "custom_prompt": "",
            },
        ],
        "display": {
            "position": "bottom_left",
            "margin_x": 24,
            "margin_y": 24,
            "custom_x": 24,
            "custom_y": 24,
            "max_width": 800,
            "max_height": 360,
            "fixed_size": False,
            "font_family": DEFAULT_FONT_FAMILY,
            "font_size": 20,
            "font_bold": True,
            "font_color": "#E5E7EB",
            "opacity": 0.92,
            "show_bg_card": True,
            "hover_show_bg_card": False,
            "hover_boost_opacity": False,
            "hover_opacity": 0.95,
            "bg_color": "#111827",
        },
        "hotkeys": copy.deepcopy(DEFAULT_HOTKEYS),
    }


class ConfigManager:
    """线程安全的 JSON 配置管理器（overlay_config.json），支持旧版配置自动迁移。"""

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        api_key: str | None = None,
        base_url: str = BAILIAN_BASE_URL,
        model: str = BAILIAN_VISION_MODEL,
        prompt: str = AI_PROMPT,
    ) -> None:
        self.path = Path(config_path)
        self._lock = threading.RLock()
        self._default = create_default_config(
            api_key=api_key, base_url=base_url, model=model, prompt=prompt
        )
        self._data = self._load_or_init()

    def _migrate_legacy_profiles(
        self, raw_profiles: list[dict]
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """将旧版（每个 AI 独立保存 base_url / api_key / prompt）平滑迁移为共享服务商 + 共享提示词库。"""
        providers: list[dict] = []
        provider_lookup: dict[tuple[str, str], str] = {}

        prompts: list[dict] = []
        prompt_lookup: dict[str, str] = {}

        profiles: list[dict] = []

        for idx, item in enumerate(raw_profiles):
            if not isinstance(item, dict):
                continue
            b_url = str(item.get("base_url") or BAILIAN_BASE_URL).strip()
            a_key = str(item.get("api_key") or "").strip()
            p_key = (b_url, a_key)
            if p_key not in provider_lookup:
                pid = f"provider_{idx}_{uuid.uuid4().hex[:6]}"
                if "aliyuncs.com" in b_url:
                    pname = "阿里云百炼"
                elif "deepseek.com" in b_url:
                    pname = "DeepSeek"
                elif "openai.com" in b_url:
                    pname = "OpenAI"
                else:
                    pname = f"服务商 {len(providers) + 1}"
                if any(p["name"] == pname for p in providers):
                    pname = f"{pname} ({len(providers) + 1})"
                providers.append(
                    {
                        "id": pid,
                        "name": pname,
                        "base_url": b_url,
                        "api_key": a_key,
                    }
                )
                provider_lookup[p_key] = pid

            prompt_text = str(item.get("prompt") or AI_PROMPT).strip() or AI_PROMPT
            if prompt_text not in prompt_lookup:
                pr_id = (
                    "prompt_default"
                    if not prompts
                    else f"prompt_{len(prompts)}_{uuid.uuid4().hex[:6]}"
                )
                prompts.append(
                    {
                        "id": pr_id,
                        "name": "默认提示词" if not prompts else f"提示词模板 {len(prompts) + 1}",
                        "content": prompt_text,
                    }
                )
                prompt_lookup[prompt_text] = pr_id

            assigned_prompt_id = prompt_lookup[prompt_text]
            profiles.append(
                {
                    "id": str(item.get("id") or f"ai_{idx}_{uuid.uuid4().hex[:6]}"),
                    "name": str(item.get("name") or f"模型 {idx + 1}").strip(),
                    "provider_id": provider_lookup[p_key],
                    "model": str(item.get("model") or BAILIAN_VISION_MODEL).strip(),
                    "prompt_id": PROMPT_MODE_DEFAULT
                    if assigned_prompt_id == prompts[0]["id"]
                    else assigned_prompt_id,
                    "custom_prompt": "",
                }
            )

        return providers, prompts, profiles

    def _normalize(self, raw: dict) -> dict:
        data = copy.deepcopy(self._default)
        if not isinstance(raw, dict):
            return data

        raw_providers = raw.get("providers")
        raw_prompts = raw.get("prompts")
        raw_profiles = raw.get("ai_profiles")

        is_legacy = (
            not isinstance(raw_providers, list)
            and isinstance(raw_profiles, list)
            and len(raw_profiles) > 0
            and any(
                "base_url" in p or "api_key" in p
                for p in raw_profiles
                if isinstance(p, dict)
            )
        )

        if is_legacy:
            mig_providers, mig_prompts, mig_profiles = self._migrate_legacy_profiles(
                raw_profiles
            )
            if mig_providers:
                data["providers"] = mig_providers
            if mig_prompts:
                data["prompts"] = mig_prompts
                data["default_prompt_id"] = mig_prompts[0]["id"]
            if mig_profiles:
                data["ai_profiles"] = mig_profiles
        else:
            if isinstance(raw_providers, list) and raw_providers:
                cleaned_providers: list[dict] = []
                for idx, p in enumerate(raw_providers):
                    if not isinstance(p, dict):
                        continue
                    cleaned_providers.append(
                        {
                            "id": str(p.get("id") or f"provider_{idx}_{uuid.uuid4().hex[:6]}"),
                            "name": str(p.get("name") or f"服务商 {idx + 1}").strip(),
                            "base_url": str(p.get("base_url") or BAILIAN_BASE_URL).strip(),
                            "api_key": str(p.get("api_key") or "").strip(),
                        }
                    )
                if cleaned_providers:
                    data["providers"] = cleaned_providers

            if isinstance(raw_prompts, list) and raw_prompts:
                cleaned_prompts: list[dict] = []
                for idx, pr in enumerate(raw_prompts):
                    if not isinstance(pr, dict):
                        continue
                    cleaned_prompts.append(
                        {
                            "id": str(pr.get("id") or f"prompt_{idx}_{uuid.uuid4().hex[:6]}"),
                            "name": str(pr.get("name") or f"提示词 {idx + 1}").strip(),
                            "content": str(pr.get("content") or AI_PROMPT),
                        }
                    )
                if cleaned_prompts:
                    data["prompts"] = cleaned_prompts

            valid_provider_ids = {p["id"] for p in data["providers"]}
            valid_prompt_ids = {pr["id"] for pr in data["prompts"]}
            first_provider_id = data["providers"][0]["id"]

            def_prompt_id = str(raw.get("default_prompt_id") or "")
            data["default_prompt_id"] = (
                def_prompt_id
                if def_prompt_id in valid_prompt_ids
                else data["prompts"][0]["id"]
            )

            if isinstance(raw_profiles, list) and raw_profiles:
                cleaned_profiles: list[dict] = []
                for idx, item in enumerate(raw_profiles):
                    if not isinstance(item, dict):
                        continue
                    pid = str(item.get("provider_id") or "")
                    if pid not in valid_provider_ids:
                        pid = first_provider_id
                    pr_id = str(item.get("prompt_id") or PROMPT_MODE_DEFAULT)
                    if (
                        pr_id not in (PROMPT_MODE_DEFAULT, PROMPT_MODE_CUSTOM)
                        and pr_id not in valid_prompt_ids
                    ):
                        pr_id = PROMPT_MODE_DEFAULT
                    cleaned_profiles.append(
                        {
                            "id": str(item.get("id") or f"ai_{idx}_{uuid.uuid4().hex[:6]}"),
                            "name": str(item.get("name") or f"模型 {idx + 1}").strip(),
                            "provider_id": pid,
                            "model": str(item.get("model") or BAILIAN_VISION_MODEL).strip(),
                            "prompt_id": pr_id,
                            "custom_prompt": str(item.get("custom_prompt") or ""),
                        }
                    )
                if cleaned_profiles:
                    data["ai_profiles"] = cleaned_profiles

        valid_ids = {p["id"] for p in data["ai_profiles"]}
        active_id = str(raw.get("active_ai_id") or "")
        data["active_ai_id"] = (
            active_id if active_id in valid_ids else data["ai_profiles"][0]["id"]
        )

        raw_display = raw.get("display")
        if isinstance(raw_display, dict):
            disp = data["display"]
            pos = str(raw_display.get("position", disp["position"]))
            disp["position"] = pos if pos in POSITION_KEY_TO_LABEL else "bottom_left"
            for int_key, lo, hi in (
                ("margin_x", 0, 4000),
                ("margin_y", 0, 4000),
                ("custom_x", 0, 10000),
                ("custom_y", 0, 10000),
                ("max_width", 180, 3840),
                ("max_height", 80, 2160),
                ("font_size", 8, 96),
            ):
                try:
                    val = int(raw_display.get(int_key, disp[int_key]))
                    disp[int_key] = max(lo, min(hi, val))
                except (TypeError, ValueError):
                    pass
            disp["fixed_size"] = bool(raw_display.get("fixed_size", disp["fixed_size"]))
            disp["font_family"] = (
                str(raw_display.get("font_family") or disp["font_family"]).strip()
                or DEFAULT_FONT_FAMILY
            )
            disp["font_bold"] = bool(raw_display.get("font_bold", disp["font_bold"]))
            disp["show_bg_card"] = bool(
                raw_display.get("show_bg_card", disp["show_bg_card"])
            )
            disp["hover_show_bg_card"] = bool(
                raw_display.get("hover_show_bg_card", disp["hover_show_bg_card"])
            )
            disp["hover_boost_opacity"] = bool(
                raw_display.get("hover_boost_opacity", disp["hover_boost_opacity"])
            )
            for color_key in ("font_color", "bg_color"):
                c = str(raw_display.get(color_key) or disp[color_key]).strip()
                if QColor(c).isValid():
                    disp[color_key] = c
            for float_key in ("opacity", "hover_opacity"):
                try:
                    val_f = float(raw_display.get(float_key, disp[float_key]))
                    disp[float_key] = round(max(0.10, min(1.00, val_f)), 2)
                except (TypeError, ValueError):
                    pass

        raw_hotkeys = raw.get("hotkeys")
        if isinstance(raw_hotkeys, dict):
            for action_id, default_combo in DEFAULT_HOTKEYS.items():
                val = str(raw_hotkeys.get(action_id, default_combo)).strip()
                data["hotkeys"][action_id] = (
                    val if parse_hotkey_tokens(val) else default_combo
                )

        return data

    def _load_or_init(self) -> dict:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                normalized = self._normalize(raw)
                if "providers" not in raw or "prompts" not in raw:
                    self._write_file(normalized)
                return normalized
            except Exception as exc:
                print(
                    f"Warning: failed to load {self.path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        data = copy.deepcopy(self._default)
        self._write_file(data)
        return data

    def _write_file(self, data: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            print(
                f"Warning: failed to save {self.path}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    def get_snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def get_display(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data["display"])

    def get_hotkeys(self) -> dict[str, str]:
        with self._lock:
            return copy.deepcopy(self._data["hotkeys"])

    def _resolve_profile_locked(self, prof: dict) -> dict:
        providers_map = {p["id"]: p for p in self._data["providers"]}
        prompts_map = {pr["id"]: pr for pr in self._data["prompts"]}

        provider = providers_map.get(prof["provider_id"]) or self._data["providers"][0]
        def_prompt = (
            prompts_map.get(self._data["default_prompt_id"]) or self._data["prompts"][0]
        )

        pr_id = prof.get("prompt_id", PROMPT_MODE_DEFAULT)
        if pr_id == PROMPT_MODE_CUSTOM:
            prompt_text = (prof.get("custom_prompt") or "").strip() or def_prompt["content"]
            prompt_name = "自定义"
        elif pr_id == PROMPT_MODE_DEFAULT or pr_id not in prompts_map:
            prompt_text = def_prompt["content"]
            prompt_name = def_prompt["name"]
        else:
            prompt_text = prompts_map[pr_id]["content"]
            prompt_name = prompts_map[pr_id]["name"]

        return {
            "id": prof["id"],
            "name": prof["name"],
            "model": prof["model"],
            "provider_id": provider["id"],
            "provider_name": provider["name"],
            "base_url": provider["base_url"],
            "api_key": provider["api_key"],
            "prompt": prompt_text,
            "prompt_name": prompt_name,
        }

    def get_active_profile(self) -> dict:
        with self._lock:
            active_id = self._data["active_ai_id"]
            for p in self._data["ai_profiles"]:
                if p["id"] == active_id:
                    return self._resolve_profile_locked(p)
            return self._resolve_profile_locked(self._data["ai_profiles"][0])

    def get_all_resolved_profiles(self) -> list[dict]:
        with self._lock:
            return [self._resolve_profile_locked(p) for p in self._data["ai_profiles"]]

    def set_active_profile(self, profile_id: str) -> bool:
        with self._lock:
            if any(p["id"] == profile_id for p in self._data["ai_profiles"]):
                self._data["active_ai_id"] = profile_id
                self._write_file(self._data)
                return True
            return False

    def cycle_active_profile(self) -> dict | None:
        """循环切换到下一个已配置的模型，返回切换后的完整解析配置。"""
        with self._lock:
            profiles = self._data["ai_profiles"]
            if not profiles:
                return None
            active_id = self._data["active_ai_id"]
            cur_idx = 0
            for idx, p in enumerate(profiles):
                if p["id"] == active_id:
                    cur_idx = idx
                    break
            next_idx = (cur_idx + 1) % len(profiles)
            self._data["active_ai_id"] = profiles[next_idx]["id"]
            self._write_file(self._data)
            return self._resolve_profile_locked(profiles[next_idx])

    def set_opacity(self, opacity: float) -> float:
        with self._lock:
            clamped = round(max(0.10, min(1.00, opacity)), 2)
            self._data["display"]["opacity"] = clamped
            self._write_file(self._data)
            return clamped

    def save_all(self, new_data: dict) -> dict:
        with self._lock:
            self._data = self._normalize(new_data)
            self._write_file(self._data)
            return copy.deepcopy(self._data)

    def load_config_file(self, source_path: Path | str) -> dict:
        """读取并校验外部 JSON 配置文件，返回规范化后的配置字典。"""
        src = Path(source_path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("配置文件格式无效：根节点必须是 JSON 对象")
        expected_keys = {"providers", "prompts", "ai_profiles", "display", "hotkeys"}
        if not (expected_keys & set(raw.keys())):
            raise ValueError("不是有效的桌面 AI 助手配置文件（缺少核心配置字段）")
        with self._lock:
            return self._normalize(raw)

    def export_config_file(
        self,
        target_path: Path | str,
        data: dict | None = None,
        include_api_keys: bool = True,
    ) -> Path:
        """将配置导出为 JSON 文件，支持选择是否脱敏（清空 API Key）。"""
        with self._lock:
            export_data = copy.deepcopy(
                self._normalize(data) if data is not None else self._data
            )
        if not include_api_keys:
            for prov in export_data.get("providers", []):
                if isinstance(prov, dict):
                    prov["api_key"] = ""
        dst = Path(target_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(
            json.dumps(export_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return dst


# ========================== AI 视觉调用与跨平台截屏 ==========================
def analyze_screenshot_with_ai(
    image_path: Path,
    prompt: str = AI_PROMPT,
    api_key: str | None = None,
    base_url: str = BAILIAN_BASE_URL,
    model: str = BAILIAN_VISION_MODEL,
) -> str:
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        if "deepseek" in base_url.lower():
            resolved_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        elif "aliyuncs" in base_url.lower():
            resolved_key = (
                os.environ.get("DASHSCOPE_API_KEY")
                or os.environ.get("ALI_API_KEY")
                or ""
            ).strip()
        else:
            resolved_key = (os.environ.get("OPENAI_API_KEY") or "").strip()

    if not resolved_key:
        raise RuntimeError(
            "当前服务商未配置 API Key，请右键托盘图标 -> 设置 -> 服务商(Key)中填写"
        )

    b64_image = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    client = OpenAI(api_key=resolved_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                    },
                ],
            }
        ],
    )
    return (response.choices[0].message.content or "").strip()


def get_virtual_desktop_rect() -> QRect:
    """合并所有显示器的逻辑坐标区域。"""
    screens = QGuiApplication.screens()
    if not screens:
        return QRect(0, 0, 1920, 1080)
    rect = QRect(screens[0].geometry())
    for screen in screens[1:]:
        rect = rect.united(screen.geometry())
    return rect


def capture_all_screens_png(output_path: Path) -> Path:
    """使用 Qt 原生接口截取所有显示器并拼合为单张 PNG。"""
    screens = QGuiApplication.screens()
    if not screens:
        raise RuntimeError("未检测到可用显示器")

    virtual_rect = get_virtual_desktop_rect()
    canvas = QPixmap(virtual_rect.size())
    canvas.fill(Qt.GlobalColor.black)

    painter = QPainter(canvas)
    try:
        for screen in screens:
            geo = screen.geometry()
            grabbed = screen.grabWindow(0)
            if grabbed.isNull():
                continue
            target = QRect(
                geo.x() - virtual_rect.x(),
                geo.y() - virtual_rect.y(),
                geo.width(),
                geo.height(),
            )
            painter.drawPixmap(target, grabbed)
    finally:
        painter.end()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not canvas.save(str(output_path), "PNG"):
        raise RuntimeError(f"保存截图失败：{output_path}")
    return output_path


def create_tray_icon() -> QIcon:
    """动态绘制圆角蓝底 AI 托盘图标。"""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    path = QPainterPath()
    path.addRoundedRect(QRectF(4, 4, size - 8, size - 8), 14, 14)
    painter.fillPath(path, QColor("#2563EB"))

    font = QFont(DEFAULT_FONT_FAMILY, 22, QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "AI")
    painter.end()
    return QIcon(pixmap)


# ========================== 平台特定窗口增强 ==========================
def apply_platform_overlay_tweaks(widget: QWidget) -> None:
    """按操作系统补充底层窗口属性，确保鼠标穿透、绝不抢焦点、失焦不隐藏、全屏可见。"""
    if IS_WINDOWS:
        try:
            user32 = ctypes.windll.user32
            hwnd = int(widget.winId())
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000

            is_64bit = sys.maxsize > 2**32
            get_wl = user32.GetWindowLongPtrW if is_64bit else user32.GetWindowLongW
            set_wl = user32.SetWindowLongPtrW if is_64bit else user32.SetWindowLongW
            get_wl.restype = ctypes.c_ssize_t
            set_wl.restype = ctypes.c_ssize_t
            set_wl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]

            ex_style = get_wl(hwnd, GWL_EXSTYLE)
            ex_style |= WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            set_wl(hwnd, GWL_EXSTYLE, ex_style)
        except Exception as exc:
            print(f"Warning: Win32 overlay tweak failed: {exc}", file=sys.stderr)

    elif IS_MACOS:
        try:
            objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]

            msg_void_p = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", objc))
            msg_set_bool = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool
            )(("objc_msgSend", objc))
            msg_set_long = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
            )(("objc_msgSend", objc))

            ns_view = int(widget.winId())
            if not ns_view:
                return
            ns_win = msg_void_p(ns_view, objc.sel_registerName(b"window"))
            if not ns_win:
                return

            # 1. 关闭“应用失焦自动隐藏”（解决切窗口后消失的核心）
            msg_set_bool(ns_win, objc.sel_registerName(b"setHidesOnDeactivate:"), False)
            # 2. 鼠标事件完全穿透
            msg_set_bool(ns_win, objc.sel_registerName(b"setIgnoresMouseEvents:"), True)
            # 3. 置顶层级：NSStatusWindowLevel (25)，高于普通与浮动窗口
            msg_set_long(ns_win, objc.sel_registerName(b"setLevel:"), 25)
            # 4. 跨桌面可见 + 静止 + 全屏应用上方可见
            # CanJoinAllSpaces(1) | Stationary(16) | FullScreenAuxiliary(256)
            msg_set_long(
                ns_win, objc.sel_registerName(b"setCollectionBehavior:"), 1 | 16 | 256
            )
        except Exception as exc:
            print(f"Warning: macOS overlay tweak failed: {exc}", file=sys.stderr)


def hide_macos_dock_icon() -> None:
    if not IS_MACOS:
        return
    try:
        from AppKit import (  # type: ignore
            NSApp,
            NSApplicationActivationPolicyAccessory,
        )

        NSApp.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    except Exception:
        pass

MAC_VK_MAP: dict[int, str] = {
    0x00: "a", 0x01: "s", 0x02: "d", 0x03: "f", 0x04: "h", 0x05: "g",
    0x06: "z", 0x07: "x", 0x08: "c", 0x09: "v", 0x0B: "b", 0x0C: "q",
    0x0D: "w", 0x0E: "e", 0x0F: "r", 0x10: "y", 0x11: "t", 0x12: "1",
    0x13: "2", 0x14: "3", 0x15: "4", 0x16: "6", 0x17: "5", 0x18: "=",
    0x19: "9", 0x1A: "7", 0x1B: "-", 0x1C: "8", 0x1D: "0", 0x1E: "]",
    0x1F: "o", 0x20: "u", 0x21: "[", 0x22: "i", 0x23: "p", 0x25: "l",
    0x26: "j", 0x28: "k", 0x2D: "n", 0x2E: "m", 0x30: "tab", 0x31: "space",
    0x7A: "f1", 0x78: "f2", 0x63: "f3", 0x76: "f4", 0x60: "f5", 0x61: "f6",
    0x62: "f7", 0x64: "f8", 0x65: "f9", 0x6D: "f10", 0x67: "f11", 0x6F: "f12",
    0x73: "home", 0x74: "pageup", 0x77: "end", 0x79: "pagedown",
    0x7B: "left", 0x7C: "right", 0x7D: "down", 0x7E: "up",
}
# ========================== 跨平台自定义全局快捷键与滚轮监听 ==========================
class GlobalHotkeyManager(QObject):
    """支持运行时动态修改快捷键与全局鼠标滚轮监听的跨平台管理器。"""

    action_triggered = Signal(str)
    wheel_scrolled = Signal(int)

    def __init__(
        self, hotkeys: dict[str, str], parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._lock = threading.RLock()
        self._bindings: dict[str, frozenset[str]] = {}
        self._fired: dict[str, bool] = {}
        self._first_fire_ts: dict[str, float] = {}
        self._last_fire_ts: dict[str, float] = {}
        self._pressed_keys: set[str] = set()
        self._suspended: bool = False
        self._listener = None
        self._mouse_listener = None
        self._win_timer: QTimer | None = None
        self.update_hotkeys(hotkeys)

    def update_hotkeys(self, hotkeys: dict[str, str]) -> None:
        with self._lock:
            self._bindings = {
                action_id: parse_hotkey_tokens(combo)
                for action_id, combo in hotkeys.items()
                if parse_hotkey_tokens(combo)
            }
            self._fired = {action_id: False for action_id in self._bindings}
            self._first_fire_ts = {}
            self._last_fire_ts = {}

    def set_suspended(self, suspended: bool) -> None:
        """录入快捷键期间暂停触发，避免误触退出或截屏。"""
        with self._lock:
            self._suspended = suspended
            self._pressed_keys.clear()
            for k in self._fired:
                self._fired[k] = False
            self._first_fire_ts.clear()
            self._last_fire_ts.clear()

    def start(self) -> None:
        if pynput_keyboard is not None:
            self._start_pynput()
        elif IS_WINDOWS:
            self._start_win32_poll()
        else:
            print(
                "Warning: 未安装 pynput，macOS 全局快捷键不可用，请执行 pip install pynput",
                file=sys.stderr,
                flush=True,
            )

        if pynput_mouse is not None:
            self._start_mouse_wheel_listener()

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        if self._mouse_listener is not None:
            try:
                self._mouse_listener.stop()
            except Exception:
                pass
            self._mouse_listener = None
        if self._win_timer is not None:
            self._win_timer.stop()
            self._win_timer = None

    def _start_mouse_wheel_listener(self) -> None:
        def on_scroll(_x, _y, _dx, dy) -> None:
            if dy == 0:
                return
            with self._lock:
                if self._suspended:
                    return
            self.wheel_scrolled.emit(int(dy))

        try:
            self._mouse_listener = pynput_mouse.Listener(on_scroll=on_scroll)
            self._mouse_listener.daemon = True
            self._mouse_listener.start()
        except Exception as exc:
            print(
                f"Warning: mouse wheel listener failed to start: {exc}",
                file=sys.stderr,
                flush=True,
            )

    @staticmethod
    @staticmethod
    def _normalize_pynput_key(key) -> str | None:
        K = pynput_keyboard.Key

        def _keys(*names: str) -> tuple:
            return tuple(getattr(K, n) for n in names if hasattr(K, n))

        if key in _keys("ctrl", "ctrl_l", "ctrl_r"):
            return "ctrl"
        if key in _keys("alt", "alt_l", "alt_r", "alt_gr"):
            return "alt"
        if key in _keys("shift", "shift_l", "shift_r"):
            return "shift"
        if key in _keys("cmd", "cmd_l", "cmd_r"):
            return "cmd" if IS_MACOS else "win"

        special_map = {
            getattr(K, attr): token
            for attr, token in (
                ("up", "up"),
                ("down", "down"),
                ("left", "left"),
                ("right", "right"),
                ("space", "space"),
                ("tab", "tab"),
                ("home", "home"),
                ("end", "end"),
                ("page_up", "pageup"),
                ("page_down", "pagedown"),
            )
            if hasattr(K, attr)
        }
        if key in special_map:
            return special_map[key]
        for i in range(1, 13):
            if key == getattr(K, f"f{i}", None):
                return f"f{i}"

        vk = getattr(key, "vk", None)
        if isinstance(vk, int):
            if IS_MACOS:
                if vk in MAC_VK_MAP:
                    return MAC_VK_MAP[vk]
            else:
                if 0x41 <= vk <= 0x5A:
                    return chr(vk).lower()
                if 0x30 <= vk <= 0x39:
                    return chr(vk)
                if 0x70 <= vk <= 0x7B:
                    return f"f{vk - 0x70 + 1}"
                vk_special = {
                    0x21: "pageup",
                    0x22: "pagedown",
                    0x23: "end",
                    0x24: "home",
                    0x25: "left",
                    0x26: "up",
                    0x27: "right",
                    0x28: "down",
                    0xBB: "=",
                    0xBD: "-",
                    0xDB: "[",
                    0xDD: "]",
                }
                if vk in vk_special:
                    return vk_special[vk]

        char = getattr(key, "char", None)
        if isinstance(char, str) and len(char) == 1:
            code = ord(char)
            if 1 <= code <= 26:
                return chr(code + 96)
            if char == "+":
                return "="
            return char.lower()
        return None

    def _start_pynput(self) -> None:
        def on_press(key) -> None:
            token = self._normalize_pynput_key(key)
            if not token:
                return
            now = time.monotonic()
            triggered_actions: list[str] = []
            with self._lock:
                if self._suspended:
                    return
                self._pressed_keys.add(token)
                for action_id, required in self._bindings.items():
                    if required and required.issubset(self._pressed_keys):
                        if not self._fired.get(action_id, False):
                            self._fired[action_id] = True
                            self._first_fire_ts[action_id] = now
                            self._last_fire_ts[action_id] = now
                            triggered_actions.append(action_id)
                        elif action_id in REPEATABLE_ACTIONS:
                            last_t = self._last_fire_ts.get(action_id, 0.0)
                            if now - last_t >= 0.08:
                                self._last_fire_ts[action_id] = now
                                triggered_actions.append(action_id)
            for act in triggered_actions:
                self.action_triggered.emit(act)

        def on_release(key) -> None:
            token = self._normalize_pynput_key(key)
            if not token:
                return
            with self._lock:
                self._pressed_keys.discard(token)
                for action_id, required in self._bindings.items():
                    if token in required:
                        self._fired[action_id] = False
                        self._first_fire_ts.pop(action_id, None)
                        self._last_fire_ts.pop(action_id, None)

        self._listener = pynput_keyboard.Listener(
            on_press=on_press, on_release=on_release
        )
        self._listener.daemon = True
        self._listener.start()

    @staticmethod
    def _token_to_win_vk(token: str) -> list[int]:
        if len(token) == 1 and "a" <= token <= "z":
            return [ord(token.upper())]
        if len(token) == 1 and "0" <= token <= "9":
            return [ord(token)]
        if token.startswith("f") and token[1:].isdigit():
            num = int(token[1:])
            if 1 <= num <= 12:
                return [0x70 + num - 1]
        vk_map: dict[str, list[int]] = {
            "ctrl": [0x11],
            "alt": [0x12],
            "shift": [0x10],
            "win": [0x5B, 0x5C],
            "cmd": [0x5B, 0x5C],
            "up": [0x26],
            "down": [0x28],
            "left": [0x25],
            "right": [0x27],
            "space": [0x20],
            "tab": [0x09],
            "home": [0x24],
            "end": [0x23],
            "pageup": [0x21],
            "pagedown": [0x22],
            "=": [0xBB, 0x6B],
            "-": [0xBD, 0x6D],
            "[": [0xDB],
            "]": [0xDD],
        }
        return vk_map.get(token, [])

    def _start_win32_poll(self) -> None:
        user32 = ctypes.windll.user32

        def is_token_down(token: str) -> bool:
            vks = self._token_to_win_vk(token)
            return any((user32.GetAsyncKeyState(vk) & 0x8000) != 0 for vk in vks)

        def poll() -> None:
            now = time.monotonic()
            triggered: list[str] = []
            with self._lock:
                if self._suspended:
                    return
                for action_id, required in self._bindings.items():
                    active = bool(required) and all(is_token_down(t) for t in required)
                    if active:
                        if not self._fired.get(action_id, False):
                            self._fired[action_id] = True
                            self._first_fire_ts[action_id] = now
                            self._last_fire_ts[action_id] = now
                            triggered.append(action_id)
                        elif action_id in REPEATABLE_ACTIONS:
                            first_t = self._first_fire_ts.get(action_id, now)
                            last_t = self._last_fire_ts.get(action_id, 0.0)
                            if now - first_t >= 0.35 and now - last_t >= 0.08:
                                self._last_fire_ts[action_id] = now
                                triggered.append(action_id)
                    else:
                        self._fired[action_id] = False
                        self._first_fire_ts.pop(action_id, None)
                        self._last_fire_ts.pop(action_id, None)
            for act in triggered:
                self.action_triggered.emit(act)

        self._win_timer = QTimer(self)
        self._win_timer.timeout.connect(poll)
        self._win_timer.start(60)


# ========================== 自定义 UI 控件 ==========================
class NumberStepper(QWidget):
    """水平布局的数字步进器：[ − ] [ 数值输入 ] [ + ]。"""

    valueChanged = Signal(int)

    def __init__(
        self,
        minimum: int = 0,
        maximum: int = 100,
        step: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._step = step

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.btn_minus = QPushButton("−")
        self.btn_minus.setObjectName("StepperMinus")
        self.btn_minus.setFixedSize(30, 30)
        self.btn_minus.setAutoRepeat(True)
        self.btn_minus.setAutoRepeatDelay(300)
        self.btn_minus.setAutoRepeatInterval(50)
        self.btn_minus.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.spin = QSpinBox()
        self.spin.setObjectName("StepperSpin")
        self.spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin.setRange(minimum, maximum)
        self.spin.setSingleStep(step)
        self.spin.setFixedHeight(30)

        self.btn_plus = QPushButton("+")
        self.btn_plus.setObjectName("StepperPlus")
        self.btn_plus.setFixedSize(30, 30)
        self.btn_plus.setAutoRepeat(True)
        self.btn_plus.setAutoRepeatDelay(300)
        self.btn_plus.setAutoRepeatInterval(50)
        self.btn_plus.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        lay.addWidget(self.btn_minus)
        lay.addWidget(self.spin, 1)
        lay.addWidget(self.btn_plus)

        self.btn_minus.clicked.connect(lambda: self.spin.stepBy(-1))
        self.btn_plus.clicked.connect(lambda: self.spin.stepBy(1))
        self.spin.valueChanged.connect(self.valueChanged.emit)

    def value(self) -> int:
        return self.spin.value()

    def setValue(self, val: int) -> None:
        self.spin.setValue(val)

    def setEnabled(self, enabled: bool) -> None:
        super().setEnabled(enabled)
        self.btn_minus.setEnabled(enabled)
        self.spin.setEnabled(enabled)
        self.btn_plus.setEnabled(enabled)


class HotkeyCaptureEdit(QLineEdit):
    """快捷键录入框：点击聚焦后直接按下目标组合键即可记录。"""

    hotkey_changed = Signal(str)
    capturing_state_changed = Signal(bool)

    def __init__(self, initial: str = "", parent: QWidget | None = None) -> None:
        super().__init__(initial, parent)
        self.setReadOnly(True)
        self.setPlaceholderText("点击此处，然后按下快捷键组合...")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.setStyleSheet(
            "background: #EFF6FF; border: 1.5px solid #2563EB; color: #1D4ED8; font-weight: 600;"
        )
        self.capturing_state_changed.emit(True)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.setStyleSheet("")
        self.capturing_state_changed.emit(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.clearFocus()
            return
        if key in (
            Qt.Key.Key_Control,
            Qt.Key.Key_Shift,
            Qt.Key.Key_Alt,
            Qt.Key.Key_Meta,
            Qt.Key.Key_AltGr,
        ):
            return

        token = qt_key_to_token(key)
        if not token:
            return

        mods = event.modifiers()
        mod_list: list[str] = []
        if IS_MACOS:
            if mods & Qt.KeyboardModifier.MetaModifier:
                mod_list.append("Ctrl")
            if mods & Qt.KeyboardModifier.ControlModifier:
                mod_list.append("Cmd")
            if mods & Qt.KeyboardModifier.AltModifier:
                mod_list.append("Alt")
            if mods & Qt.KeyboardModifier.ShiftModifier:
                mod_list.append("Shift")
        else:
            if mods & Qt.KeyboardModifier.ControlModifier:
                mod_list.append("Ctrl")
            if mods & Qt.KeyboardModifier.AltModifier:
                mod_list.append("Alt")
            if mods & Qt.KeyboardModifier.ShiftModifier:
                mod_list.append("Shift")
            if mods & Qt.KeyboardModifier.MetaModifier:
                mod_list.append("Win")

        if not mod_list and not token.startswith("F"):
            return

        combo = format_hotkey_string(mod_list, token)
        self.setText(combo)
        self.hotkey_changed.emit(combo)
        self.clearFocus()


# ========================== 可拖动定位与调大小预览框 ==========================
class PositionPickerBox(QWidget):
    """独立可拖动定位与缩放预览框：拖动框内改位置，拖动右下角手柄改宽高。"""

    position_changed = Signal(int, int)
    size_changed = Signal(int, int)
    picker_closed = Signal()

    _GRIP_SIZE = 22

    def __init__(self, display_cfg: dict, initial_rel_pos: QPoint) -> None:
        super().__init__(None)
        self._display_cfg = copy.deepcopy(display_cfg)
        self._virtual_rect = get_virtual_desktop_rect()
        self._dragging = False
        self._resizing = False
        self._drag_offset = QPoint()
        self._resize_origin_global = QPoint()
        self._resize_origin_w = 0
        self._resize_origin_h = 0

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._resize_from_config()
        gx = self._virtual_rect.x() + initial_rel_pos.x()
        gy = self._virtual_rect.y() + initial_rel_pos.y()
        gx = max(
            self._virtual_rect.x(),
            min(self._virtual_rect.x() + self._virtual_rect.width() - self.width(), gx),
        )
        gy = max(
            self._virtual_rect.y(),
            min(self._virtual_rect.y() + self._virtual_rect.height() - self.height(), gy),
        )
        self.move(gx, gy)

    def update_style(self, display_cfg: dict) -> None:
        self._display_cfg = copy.deepcopy(display_cfg)
        if not self._resizing:
            self._resize_from_config()
        self.update()

    def _resize_from_config(self) -> None:
        disp = self._display_cfg
        w = max(
            180,
            min(int(disp.get("max_width", 800)), max(220, self._virtual_rect.width() - 20)),
        )
        h = max(
            80,
            min(int(disp.get("max_height", 360)), max(120, self._virtual_rect.height() - 20)),
        )
        self.resize(w, h)

    def _in_resize_grip(self, pos: QPoint) -> bool:
        return (
            pos.x() >= self.width() - self._GRIP_SIZE
            and pos.y() >= self.height() - self._GRIP_SIZE
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        disp = self._display_cfg
        opacity = max(0.30, min(1.00, float(disp.get("opacity", 0.92))))
        painter.setOpacity(opacity)

        rect = QRectF(2, 2, self.width() - 4, self.height() - 4)
        path = QPainterPath()
        path.addRoundedRect(rect, 10, 10)

        bg = QColor(disp.get("bg_color", "#111827"))
        bg.setAlpha(215 if disp.get("show_bg_card", True) else 155)
        painter.fillPath(path, bg)

        pen = QPen(QColor("#3B82F6"), 2.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawPath(path)

        # 绘制右下角缩放手柄
        grip_path = QPainterPath()
        gx, gy = self.width() - 4, self.height() - 4
        grip_path.moveTo(gx - 16, gy)
        grip_path.lineTo(gx, gy - 16)
        grip_path.lineTo(gx, gy)
        grip_path.closeSubpath()
        painter.fillPath(grip_path, QColor("#3B82F6"))

        font = QFont(
            disp.get("font_family", DEFAULT_FONT_FAMILY),
            max(12, min(int(disp.get("font_size", 20)), 22)),
        )
        font.setBold(bool(disp.get("font_bold", True)))
        painter.setFont(font)
        painter.setPen(QColor(disp.get("font_color", "#E5E7EB")))

        rx = self.x() - self._virtual_rect.x()
        ry = self.y() - self._virtual_rect.y()
        mode_tip = "固定大小" if disp.get("fixed_size", False) else "最大尺寸（超出滚动）"
        preview_text = (
            f"【定位与尺寸预览】{self.width()} × {self.height()} px | 坐标 ({rx}, {ry})\n"
            f"当前模式：{mode_tip}\n"
            f"• 按住框内拖动可调整位置\n"
            f"• 拖动右下角蓝色三角可调整宽高\n"
            f"• 双击或按 Enter / Esc 完成设置"
        )
        text_rect = QRect(16, 12, max(40, self.width() - 32), max(40, self.height() - 24))
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            preview_text,
        )
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            local_pos = event.position().toPoint()
            if self._in_resize_grip(local_pos):
                self._resizing = True
                self._resize_origin_global = event.globalPosition().toPoint()
                self._resize_origin_w = self.width()
                self._resize_origin_h = self.height()
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            else:
                self._dragging = True
                self._drag_offset = (
                    event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                )
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        vr = self._virtual_rect
        if self._resizing:
            delta = event.globalPosition().toPoint() - self._resize_origin_global
            max_w = min(3840, vr.x() + vr.width() - self.x())
            max_h = min(2160, vr.y() + vr.height() - self.y())
            new_w = max(180, min(max_w, self._resize_origin_w + delta.x()))
            new_h = max(80, min(max_h, self._resize_origin_h + delta.y()))
            self.resize(new_w, new_h)
            self.size_changed.emit(new_w, new_h)
            self.update()
            event.accept()
            return

        if self._dragging:
            new_global = event.globalPosition().toPoint() - self._drag_offset
            gx = max(vr.x(), min(vr.x() + vr.width() - self.width(), new_global.x()))
            gy = max(vr.y(), min(vr.y() + vr.height() - self.height(), new_global.y()))
            self.move(gx, gy)
            self.position_changed.emit(gx - vr.x(), gy - vr.y())
            self.update()
            event.accept()
            return

        local_pos = event.position().toPoint()
        if self._in_resize_grip(local_pos):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._resizing = False
            local_pos = event.position().toPoint()
            self.setCursor(
                Qt.CursorShape.SizeFDiagCursor
                if self._in_resize_grip(local_pos)
                else Qt.CursorShape.OpenHandCursor
            )
            event.accept()

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.close()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape):
            self.close()

    def closeEvent(self, event) -> None:
        self.picker_closed.emit()
        super().closeEvent(event)


# ========================== 全屏透明叠加层（免打扰、绝不抢焦点、支持滚动与悬停增强） ==========================
class OverlayWindow(QWidget):
    """覆盖整个虚拟桌面的透明穿透渲染层，支持设置宽高、文本滚动、悬停显示底框/提亮与极简提示。"""

    def __init__(self, display_cfg: dict, show_demo: bool = False) -> None:
        super().__init__(None)
        self.setWindowTitle("OverlayWindow")
        self._display_cfg = copy.deepcopy(display_cfg)
        self._result_text: str = ""
        self._result_is_error: bool = False
        self._result_visible: bool = True
        self._suppress_result_for_picker: bool = False
        self._capture_hidden: bool = False
        self._show_demo = show_demo
        self._demo_step = 0

        # 滚动状态与上次渲染的框体矩形（本地坐标）
        self._scroll_y: int = 0
        self._max_scroll: int = 0
        self._last_viewport_h: int = 200
        self._last_box_rect: QRect = QRect()

        # 轻提示（极简右下角角标，不覆盖结果文字）
        self._toast_text: str = ""
        self._toast_is_error: bool = False
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        if IS_MACOS:
            # 防止 macOS Tool 窗口在应用失焦时自动隐藏
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)

        self.sync_geometry()

        # 定时读取鼠标坐标判断悬停（完全穿透，绝不抢占焦点）
        self._hovered: bool = False
        self._hover_timer = QTimer(self)
        self._hover_timer.timeout.connect(self._check_hover)
        self._hover_timer.start(60)

        if self._show_demo:
            self._demo_timer = QTimer(self)
            self._demo_timer.timeout.connect(self._tick_demo)
            self._demo_timer.start(30)

    def sync_geometry(self) -> None:
        self.setGeometry(get_virtual_desktop_rect())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_platform_overlay_tweaks(self)
        if IS_MACOS:
            QTimer.singleShot(0, lambda: apply_platform_overlay_tweaks(self))

    def _tick_demo(self) -> None:
        self._demo_step = (self._demo_step + 4) % 180
        self.update()

    def _check_hover(self) -> None:
        disp = self._display_cfg
        need_hover_card = bool(disp.get("hover_show_bg_card", False)) and not bool(
            disp.get("show_bg_card", True)
        )
        need_hover_opacity = bool(disp.get("hover_boost_opacity", False))

        if (
            not (need_hover_card or need_hover_opacity)
            or not self._result_visible
            or not self._result_text
            or self._suppress_result_for_picker
            or self._capture_hidden
        ):
            if self._hovered:
                self._hovered = False
                self.update()
            return

        hovered = self.is_global_point_in_result_box(QCursor.pos())
        if hovered != self._hovered:
            self._hovered = hovered
            self.update()

    def set_capture_hidden(self, hidden: bool) -> None:
        """截屏期间静默隐身（不调用 hide/show，彻底避免抢焦点或闪烁）。"""
        self._capture_hidden = hidden
        self.setWindowOpacity(0.0 if hidden else 1.0)
        self.repaint()

    def get_result_text(self) -> str:
        return self._result_text

    def set_result_text(self, text: str, is_error: bool = False) -> None:
        self._result_text = text
        self._result_is_error = is_error
        self._scroll_y = 0
        self.update()

    def set_result_visible(self, visible: bool) -> None:
        self._result_visible = visible
        if not visible:
            self._hovered = False
        self.update()

    def set_picker_active(self, active: bool) -> None:
        self._suppress_result_for_picker = active
        if active:
            self._hovered = False
        self.update()

    def is_result_visible(self) -> bool:
        return self._result_visible

    def can_scroll(self) -> bool:
        return (
            self._result_visible
            and bool(self._result_text)
            and not self._suppress_result_for_picker
            and self._max_scroll > 0
        )

    def is_global_point_in_result_box(self, global_pos: QPoint) -> bool:
        if not self._result_visible or self._last_box_rect.isEmpty():
            return False
        local_pos = self.mapFromGlobal(global_pos)
        return self._last_box_rect.contains(local_pos)

    def scroll_by(self, delta_px: int) -> None:
        """按像素偏移滚动结果区，正数向下、负数向上。"""
        if self._max_scroll <= 0:
            return
        new_y = max(0, min(self._max_scroll, self._scroll_y + delta_px))
        if new_y != self._scroll_y:
            self._scroll_y = new_y
            self.update()

    def scroll_page(self, direction: int) -> None:
        """按页步长滚动：direction < 0 向上，direction > 0 向下。"""
        step = max(48, int(self._last_viewport_h * 0.45))
        self.scroll_by(step if direction > 0 else -step)

    def show_toast(
        self, text: str, is_error: bool = False, duration_ms: int = 900
    ) -> None:
        self._toast_text = text
        self._toast_is_error = is_error
        self._toast_timer.start(duration_ms)
        self.update()

    def _clear_toast(self) -> None:
        self._toast_text = ""
        self.update()

    def apply_display_settings(
        self, disp: dict, show_preview_if_empty: bool = False, preview_text: str = ""
    ) -> None:
        self._display_cfg = copy.deepcopy(disp)
        if not (
            self._display_cfg.get("hover_show_bg_card", False)
            or self._display_cfg.get("hover_boost_opacity", False)
        ):
            self._hovered = False
        if show_preview_if_empty and not self._result_text and preview_text:
            self._result_text = preview_text
            self._result_is_error = False
            self._result_visible = True
            self._scroll_y = 0
        self.update()

    def get_current_box_origin(self, disp: dict) -> QPoint:
        saved = self._display_cfg
        self._display_cfg = disp
        box_w = min(int(disp.get("max_width", 800)), max(200, self.width() - 20))
        box_h = min(int(disp.get("max_height", 360)), max(100, self.height() - 20))
        x, y, _ = self._compute_box_rect(box_w, box_h)
        self._display_cfg = saved
        return QPoint(x, y)

    def _compute_box_rect(
        self, box_w: int, box_h: int
    ) -> tuple[int, int, Qt.AlignmentFlag]:
        disp = self._display_cfg
        pos = disp.get("position", "bottom_left")
        mx = int(disp.get("margin_x", 24))
        my = int(disp.get("margin_y", 24))
        w, h = self.width(), self.height()

        align_left = Qt.AlignmentFlag.AlignLeft
        align_center = Qt.AlignmentFlag.AlignHCenter
        align_right = Qt.AlignmentFlag.AlignRight

        layout_map = {
            "top_left": (mx, my, align_left),
            "top_center": ((w - box_w) // 2, my, align_center),
            "top_right": (w - mx - box_w, my, align_right),
            "middle_left": (mx, (h - box_h) // 2, align_left),
            "center": ((w - box_w) // 2, (h - box_h) // 2, align_center),
            "middle_right": (w - mx - box_w, (h - box_h) // 2, align_right),
            "bottom_left": (mx, h - my - box_h, align_left),
            "bottom_center": ((w - box_w) // 2, h - my - box_h, align_center),
            "bottom_right": (w - mx - box_w, h - my - box_h, align_right),
            "custom": (
                int(disp.get("custom_x", 24)),
                int(disp.get("custom_y", 24)),
                align_left,
            ),
        }
        x, y, align = layout_map.get(pos, (mx, h - my - box_h, align_left))
        x = max(0, min(max(0, w - box_w), x))
        y = max(0, min(max(0, h - box_h), y))
        return x, y, align

    def paintEvent(self, _event) -> None:
        if self._capture_hidden:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        if self._show_demo:
            self._paint_demo(painter)

        if (
            self._result_visible
            and self._result_text
            and not self._suppress_result_for_picker
        ):
            self._paint_result(painter)
        else:
            self._last_box_rect = QRect()
            self._max_scroll = 0

        if self._toast_text and not self._suppress_result_for_picker:
            self._paint_toast(painter)

        painter.end()

    def _build_text_doc(
        self, font: QFont, align: Qt.AlignmentFlag, text: str, width: float
    ) -> QTextDocument:
        doc = QTextDocument()
        doc.setDefaultFont(font)
        doc.setDocumentMargin(0)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        opt.setAlignment(align)
        doc.setDefaultTextOption(opt)
        doc.setPlainText(text)
        doc.setTextWidth(width)
        return doc

    def _paint_result(self, painter: QPainter) -> None:
        disp = self._display_cfg
        base_opacity = max(0.10, min(1.00, float(disp.get("opacity", 0.92))))
        if self._hovered and bool(disp.get("hover_boost_opacity", False)):
            hover_op = max(0.10, min(1.00, float(disp.get("hover_opacity", 0.95))))
            opacity = max(base_opacity, hover_op)
        else:
            opacity = base_opacity

        painter.save()
        painter.setOpacity(opacity)

        font = QFont(
            disp.get("font_family", DEFAULT_FONT_FAMILY),
            int(disp.get("font_size", 20)),
        )
        font.setBold(bool(disp.get("font_bold", True)))

        show_card = bool(disp.get("show_bg_card", True))
        hover_card = bool(disp.get("hover_show_bg_card", False))
        draw_card = show_card or (hover_card and self._hovered)
        fixed_size = bool(disp.get("fixed_size", False))
        # 开启“悬停显示底框”时保持一致的内边距，防止鼠标进出时文字跳动
        pad_x, pad_y = (16, 12) if (show_card or hover_card) else (6, 6)

        max_box_w = min(int(disp.get("max_width", 800)), max(200, self.width() - 32))
        max_box_h = min(int(disp.get("max_height", 360)), max(100, self.height() - 32))
        inner_max_w = max(80, max_box_w - pad_x * 2)
        inner_max_h = max(40, max_box_h - pad_y * 2)

        _, _, align = self._compute_box_rect(max_box_w, max_box_h)

        doc = self._build_text_doc(font, align, self._result_text, float(inner_max_w))
        content_h = max(1, math.ceil(doc.size().height()))
        need_scroll = content_h > inner_max_h

        ideal_w = max(24, math.ceil(doc.idealWidth()))
        if fixed_size:
            viewport_w = inner_max_w
            viewport_h = inner_max_h
        else:
            viewport_w = min(inner_max_w, max(40, ideal_w))
            viewport_h = inner_max_h if need_scroll else min(inner_max_h, content_h)

        # 按最终视口宽度重新排版，使居中/右对齐在自适应宽度下准确生效
        doc.setTextWidth(float(viewport_w))
        content_h = max(1, math.ceil(doc.size().height()))
        self._max_scroll = max(0, content_h - viewport_h)
        self._scroll_y = max(0, min(self._scroll_y, self._max_scroll))
        self._last_viewport_h = viewport_h

        if fixed_size:
            box_w = max_box_w
            box_h = max_box_h
        else:
            box_w = viewport_w + pad_x * 2
            box_h = viewport_h + pad_y * 2

        bx, by, _ = self._compute_box_rect(box_w, box_h)
        box_rect = QRectF(bx, by, box_w, box_h)
        self._last_box_rect = QRect(bx, by, box_w, box_h)

        # 仅保留无边框圆角底框填充，不绘制边框与滚动条
        if draw_card:
            bg_color = QColor(disp.get("bg_color", "#111827"))
            bg_color.setAlpha(205)
            path = QPainterPath()
            path.addRoundedRect(box_rect, 10, 10)
            painter.fillPath(path, bg_color)

        text_color = QColor(
            "#FF453A" if self._result_is_error else disp.get("font_color", "#E5E7EB")
        )
        viewport_rect = QRectF(bx + pad_x, by + pad_y, viewport_w, viewport_h)

        painter.save()
        painter.setClipRect(viewport_rect)
        painter.translate(viewport_rect.x(), viewport_rect.y() - self._scroll_y)
        ctx = QAbstractTextDocumentLayout.PaintContext()
        ctx.palette.setColor(QPalette.ColorRole.Text, text_color)
        doc.documentLayout().draw(painter, ctx)
        painter.restore()

        painter.restore()

    def _paint_toast(self, painter: QPainter) -> None:
        disp = self._display_cfg
        base_opacity = max(0.10, min(1.00, float(disp.get("opacity", 0.92))))
        painter.save()
        # 随整体透明度衰减，最高 0.65，保持低调
        painter.setOpacity(min(0.65, base_opacity * 0.75))

        font = QFont(disp.get("font_family", DEFAULT_FONT_FAMILY), 10)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(self._toast_text)
        th = fm.height()
        pad_x, pad_y = 8, 3
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2

        if not self._last_box_rect.isEmpty():
            tx = self._last_box_rect.right() - pill_w - 6
            ty = self._last_box_rect.bottom() - pill_h - 4
        else:
            origin = self.get_current_box_origin(disp)
            tx = origin.x()
            ty = origin.y()

        tx = max(6, min(self.width() - pill_w - 6, tx))
        ty = max(6, min(self.height() - pill_h - 6, ty))

        pill_rect = QRectF(tx, ty, pill_w, pill_h)
        bg = QColor(disp.get("bg_color", "#111827"))
        bg.setAlpha(130)
        path = QPainterPath()
        path.addRoundedRect(pill_rect, 4, 4)
        painter.fillPath(path, bg)

        text_color = QColor(
            "#F87171" if self._toast_is_error else disp.get("font_color", "#E5E7EB")
        )
        text_color.setAlpha(210)
        painter.setPen(text_color)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._toast_text)
        painter.restore()

    def _paint_demo(self, painter: QPainter) -> None:
        painter.save()
        x1 = max(50, self.width() - 340)
        y1 = 120 + self._demo_step
        rect = QRectF(x1, y1, 260, 84)
        painter.setPen(QPen(QColor("#34C759"), 3))
        painter.drawRoundedRect(rect, 8, 8)
        painter.setFont(QFont(DEFAULT_FONT_FAMILY, 11, QFont.Weight.Bold))
        painter.drawText(
            QRectF(x1 + 10, y1 + 10, 240, 64),
            Qt.AlignmentFlag.AlignVCenter,
            f"PySide6 动态标注示例 y={y1}",
        )
        painter.restore()


# ========================== 设置窗口（模型 + 服务商 + 提示词库 + 样式 + 快捷键） ==========================
SETTINGS_QSS = """
QDialog {
    background-color: #F3F4F6;
    color: #111827;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    background: #FFFFFF;
    top: -1px;
}
QTabBar::tab {
    background: #E5E7EB;
    color: #374151;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #2563EB;
}
QLineEdit, QTextEdit, QComboBox, QListWidget {
    background: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 5px 8px;
    color: #111827;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border: 1.5px solid #2563EB;
}
QTextEdit:read-only {
    background: #F9FAFB;
    color: #4B5563;
}
QListWidget::item {
    padding: 8px 10px;
    border-radius: 6px;
}
QListWidget::item:selected {
    background: #EFF6FF;
    color: #1D4ED8;
    font-weight: 600;
}
QPushButton {
    background: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    padding: 6px 14px;
    color: #1F2937;
}
QPushButton:hover {
    background: #F9FAFB;
    border-color: #9CA3AF;
}
QPushButton:disabled {
    background: #F3F4F6;
    color: #9CA3AF;
    border-color: #E5E7EB;
}
QPushButton#PrimaryBtn {
    background: #2563EB;
    border: none;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background: #1D4ED8;
}
QPushButton#DangerBtn {
    color: #DC2626;
    border-color: #FCA5A5;
}
QPushButton#DangerBtn:hover {
    background: #FEF2F2;
}
QSpinBox#StepperSpin {
    background: #FFFFFF;
    border-top: 1px solid #D1D5DB;
    border-bottom: 1px solid #D1D5DB;
    border-left: none;
    border-right: none;
    border-radius: 0px;
    padding: 2px 6px;
    color: #111827;
}
QSpinBox#StepperSpin:disabled {
    background: #F3F4F6;
    color: #9CA3AF;
}
QPushButton#StepperMinus {
    background: #F9FAFB;
    border: 1px solid #D1D5DB;
    border-top-left-radius: 6px;
    border-bottom-left-radius: 6px;
    border-top-right-radius: 0px;
    border-bottom-right-radius: 0px;
    padding: 0px;
    font-size: 16px;
    font-weight: 700;
    color: #374151;
}
QPushButton#StepperPlus {
    background: #F9FAFB;
    border: 1px solid #D1D5DB;
    border-top-left-radius: 0px;
    border-bottom-left-radius: 0px;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    padding: 0px;
    font-size: 16px;
    font-weight: 700;
    color: #374151;
}
QPushButton#StepperMinus:hover, QPushButton#StepperPlus:hover {
    background: #EFF6FF;
    color: #2563EB;
}
QPushButton#StepperMinus:pressed, QPushButton#StepperPlus:pressed {
    background: #DBEAFE;
}
"""


class SettingsDialog(QDialog):
    """配置窗口：模型管理 + 统一服务商管理 + 统一提示词库 + 输出样式 + 快捷键。"""

    def __init__(self, controller: "AppController") -> None:
        super().__init__(None)
        self.controller = controller
        self.config_data = controller.config_mgr.get_snapshot()

        self.selected_model_idx: int = 0
        self.selected_provider_idx: int = 0
        self.selected_prompt_idx: int = 0

        self._loading_ui = False
        self._picker: PositionPickerBox | None = None

        self.setWindowTitle("桌面 AI 助手 - 设置")
        self.resize(900, 700)
        self.setMinimumSize(780, 600)
        self.setStyleSheet(SETTINGS_QSS)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._clear_notice)

        self._build_ui()
        self._load_providers_into_list()
        self._load_prompts_into_list()
        self._load_models_into_list()
        self._load_display_into_ui()
        self._load_hotkeys_into_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        self.tabs = QTabWidget()
        root_layout.addWidget(self.tabs, 1)

        self.model_tab = QWidget()
        self.provider_tab = QWidget()
        self.prompt_tab = QWidget()
        self.display_tab = QWidget()
        self.hotkey_tab = QWidget()

        self.tabs.addTab(self.model_tab, "模型配置")
        self.tabs.addTab(self.provider_tab, "服务商 (URL / Key)")
        self.tabs.addTab(self.prompt_tab, "提示词库")
        self.tabs.addTab(self.display_tab, "位置与样式")
        self.tabs.addTab(self.hotkey_tab, "快捷键")

        self._build_model_tab()
        self._build_provider_tab()
        self._build_prompt_tab()
        self._build_display_tab()
        self._build_hotkey_tab()

        self.tabs.currentChanged.connect(self._on_tab_changed)

        bottom = QHBoxLayout()
        btn_import = QPushButton("导入配置...")
        btn_import.clicked.connect(self._import_config)
        btn_export = QPushButton("导出配置...")
        btn_export.clicked.connect(self._export_config)

        self.lbl_notice = QLabel(f"配置文件：{self.controller.config_mgr.path.name}")
        self.lbl_notice.setStyleSheet("color: #6B7280; font-size: 12px;")

        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("保存并应用")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._save_and_accept)

        bottom.addWidget(btn_import)
        bottom.addWidget(btn_export)
        bottom.addSpacing(8)
        bottom.addWidget(self.lbl_notice, 1)
        bottom.addWidget(btn_cancel)
        bottom.addWidget(btn_save)
        root_layout.addLayout(bottom)

    def _show_notice(self, text: str, is_error: bool = False) -> None:
        color = "#DC2626" if is_error else "#2563EB"
        self.lbl_notice.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: 600;"
        )
        self.lbl_notice.setText(text)
        self._notice_timer.start(4000)

    def _clear_notice(self) -> None:
        self.lbl_notice.setStyleSheet("color: #6B7280; font-size: 12px;")
        self.lbl_notice.setText(f"配置文件：{self.controller.config_mgr.path.name}")

    def _on_tab_changed(self, index: int) -> None:
        if self._loading_ui:
            return
        self._commit_current_provider()
        self._commit_current_prompt()
        self._commit_current_model()
        if index == 0:
            self._refresh_model_combos_and_preview()

    # ---------- Tab 1: 模型配置（复用服务商与提示词库） ----------
    def _build_model_tab(self) -> None:
        layout = QHBoxLayout(self.model_tab)
        layout.setContentsMargins(14, 14, 14, 14)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.addWidget(QLabel("已配置的模型列表："))

        self.model_list = QListWidget()
        self.model_list.currentRowChanged.connect(self._on_select_model)
        left_lay.addWidget(self.model_list, 1)

        row_btns = QHBoxLayout()
        btn_add = QPushButton("新增")
        btn_dup = QPushButton("复制")
        btn_del = QPushButton("删除")
        btn_del.setObjectName("DangerBtn")
        btn_add.clicked.connect(self._add_model)
        btn_dup.clicked.connect(self._duplicate_model)
        btn_del.clicked.connect(self._delete_model)
        row_btns.addWidget(btn_add)
        row_btns.addWidget(btn_dup)
        row_btns.addWidget(btn_del)
        left_lay.addLayout(row_btns)

        btn_active = QPushButton("设为当前使用的模型")
        btn_active.setObjectName("PrimaryBtn")
        btn_active.clicked.connect(self._set_selected_model_active)
        left_lay.addWidget(btn_active)

        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(10, 0, 0, 0)

        form = QFormLayout()
        form.setSpacing(10)

        self.edit_model_name = QLineEdit()
        self.edit_model_name.setPlaceholderText("例如：百炼 Qwen-VL-Max / DeepSeek-Chat")

        self.combo_model_provider = QComboBox()
        self.combo_model_provider.currentIndexChanged.connect(
            self._on_model_provider_changed
        )

        self.lbl_provider_info = QLabel()
        self.lbl_provider_info.setStyleSheet("color: #6B7280; font-size: 12px;")
        self.lbl_provider_info.setWordWrap(True)

        self.edit_model_id = QLineEdit()
        self.edit_model_id.setPlaceholderText(
            "接口调用的模型标识，如 qwen4-max、qwen-vl-max、deepseek-chat"
        )

        self.combo_model_prompt = QComboBox()
        self.combo_model_prompt.currentIndexChanged.connect(
            self._on_model_prompt_changed
        )

        self.edit_model_prompt_text = QTextEdit()
        self.edit_model_prompt_text.setMinimumHeight(140)

        form.addRow("显示名称：", self.edit_model_name)
        form.addRow("所属服务商：", self.combo_model_provider)
        form.addRow("", self.lbl_provider_info)
        form.addRow("模型标识：", self.edit_model_id)
        form.addRow("提示词来源：", self.combo_model_prompt)
        form.addRow("提示词内容：", self.edit_model_prompt_text)

        right_lay.addLayout(form, 1)

        hint = QLabel(
            "提示：Base URL 与 API Key 请在「服务商 (URL / Key)」统一维护；公共提示词请在「提示词库」统一维护。"
        )
        hint.setStyleSheet("color: #6B7280; font-size: 12px;")
        hint.setWordWrap(True)
        right_lay.addWidget(hint)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([240, 580])

    def _refresh_model_combos_and_preview(self) -> None:
        if not (0 <= self.selected_model_idx < len(self.config_data["ai_profiles"])):
            return
        prof = self.config_data["ai_profiles"][self.selected_model_idx]
        self._loading_ui = True

        self.combo_model_provider.clear()
        for p in self.config_data["providers"]:
            self.combo_model_provider.addItem(p["name"], p["id"])
        p_idx = self.combo_model_provider.findData(prof["provider_id"])
        self.combo_model_provider.setCurrentIndex(max(0, p_idx))

        self.combo_model_prompt.clear()
        def_pr = self._find_prompt(self.config_data["default_prompt_id"])
        def_name = def_pr["name"] if def_pr else "默认"
        self.combo_model_prompt.addItem(
            f"跟随全局默认（{def_name}）", PROMPT_MODE_DEFAULT
        )
        for pr in self.config_data["prompts"]:
            self.combo_model_prompt.addItem(f"模板：{pr['name']}", pr["id"])
        self.combo_model_prompt.addItem("自定义独立提示词", PROMPT_MODE_CUSTOM)

        pr_idx = self.combo_model_prompt.findData(
            prof.get("prompt_id", PROMPT_MODE_DEFAULT)
        )
        self.combo_model_prompt.setCurrentIndex(max(0, pr_idx))

        self._loading_ui = False
        self._update_provider_info_label()
        self._update_model_prompt_editor(prof)

    def _find_provider(self, provider_id: str) -> dict | None:
        for p in self.config_data["providers"]:
            if p["id"] == provider_id:
                return p
        return self.config_data["providers"][0] if self.config_data["providers"] else None

    def _find_prompt(self, prompt_id: str) -> dict | None:
        for pr in self.config_data["prompts"]:
            if pr["id"] == prompt_id:
                return pr
        return self.config_data["prompts"][0] if self.config_data["prompts"] else None

    def _update_provider_info_label(self) -> None:
        pid = self.combo_model_provider.currentData()
        p = self._find_provider(pid)
        if not p:
            self.lbl_provider_info.setText("")
            return
        key_state = (
            "已配置 API Key" if p["api_key"] else "未填写 API Key（请在服务商页配置）"
        )
        self.lbl_provider_info.setText(f"Base URL: {p['base_url']}  |  {key_state}")

    def _update_model_prompt_editor(self, prof: dict | None = None) -> None:
        mode = self.combo_model_prompt.currentData()
        if mode == PROMPT_MODE_CUSTOM:
            self.edit_model_prompt_text.setReadOnly(False)
            if prof is not None:
                self.edit_model_prompt_text.setPlainText(prof.get("custom_prompt", ""))
        else:
            self.edit_model_prompt_text.setReadOnly(True)
            target_id = (
                self.config_data["default_prompt_id"]
                if mode == PROMPT_MODE_DEFAULT
                else mode
            )
            pr = self._find_prompt(target_id)
            self.edit_model_prompt_text.setPlainText(pr["content"] if pr else AI_PROMPT)

    def _on_model_provider_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_provider_info_label()

    def _on_model_prompt_changed(self) -> None:
        if self._loading_ui:
            return
        prof = (
            self.config_data["ai_profiles"][self.selected_model_idx]
            if 0 <= self.selected_model_idx < len(self.config_data["ai_profiles"])
            else None
        )
        self._update_model_prompt_editor(prof)

    def _load_models_into_list(self) -> None:
        self._loading_ui = True
        self.model_list.clear()
        active_id = self.config_data["active_ai_id"]
        active_row = 0
        for idx, prof in enumerate(self.config_data["ai_profiles"]):
            prefix = "★ " if prof["id"] == active_id else "   "
            self.model_list.addItem(QListWidgetItem(f"{prefix}{prof['name']}"))
            if prof["id"] == active_id:
                active_row = idx
        self.selected_model_idx = min(
            max(0, self.selected_model_idx), len(self.config_data["ai_profiles"]) - 1
        )
        if self.model_list.count() > 0:
            row = self.selected_model_idx if self.selected_model_idx > 0 else active_row
            self.model_list.setCurrentRow(row)
            self.selected_model_idx = self.model_list.currentRow()
            self._fill_model_form(self.selected_model_idx)
        self._loading_ui = False

    def _fill_model_form(self, idx: int) -> None:
        prof = self.config_data["ai_profiles"][idx]
        self.edit_model_name.setText(prof["name"])
        self.edit_model_id.setText(prof["model"])
        self._refresh_model_combos_and_preview()

    def _commit_current_model(self) -> None:
        if not (0 <= self.selected_model_idx < len(self.config_data["ai_profiles"])):
            return
        prof = self.config_data["ai_profiles"][self.selected_model_idx]
        prof["name"] = self.edit_model_name.text().strip() or "未命名模型"
        prof["model"] = self.edit_model_id.text().strip()
        pid = self.combo_model_provider.currentData()
        if pid:
            prof["provider_id"] = pid
        pr_mode = self.combo_model_prompt.currentData()
        if pr_mode:
            prof["prompt_id"] = pr_mode
            if pr_mode == PROMPT_MODE_CUSTOM:
                prof["custom_prompt"] = self.edit_model_prompt_text.toPlainText().strip()

        active_id = self.config_data["active_ai_id"]
        prefix = "★ " if prof["id"] == active_id else "   "
        item = self.model_list.item(self.selected_model_idx)
        if item:
            item.setText(f"{prefix}{prof['name']}")

    def _on_select_model(self, row: int) -> None:
        if self._loading_ui or row < 0:
            return
        if row != self.selected_model_idx:
            self._commit_current_model()
            self.selected_model_idx = row
            self._fill_model_form(row)

    def _add_model(self) -> None:
        self._commit_current_model()
        first_provider = self.config_data["providers"][0]["id"]
        self.config_data["ai_profiles"].append(
            {
                "id": f"ai_{uuid.uuid4().hex[:8]}",
                "name": f"新建模型 {len(self.config_data['ai_profiles']) + 1}",
                "provider_id": first_provider,
                "model": "",
                "prompt_id": PROMPT_MODE_DEFAULT,
                "custom_prompt": "",
            }
        )
        self.selected_model_idx = len(self.config_data["ai_profiles"]) - 1
        self._load_models_into_list()

    def _duplicate_model(self) -> None:
        self._commit_current_model()
        src = copy.deepcopy(self.config_data["ai_profiles"][self.selected_model_idx])
        src["id"] = f"ai_{uuid.uuid4().hex[:8]}"
        src["name"] = f"{src['name']} - 副本"
        self.config_data["ai_profiles"].append(src)
        self.selected_model_idx = len(self.config_data["ai_profiles"]) - 1
        self._load_models_into_list()

    def _delete_model(self) -> None:
        if len(self.config_data["ai_profiles"]) <= 1:
            self._show_notice("至少需要保留一个模型配置。", is_error=True)
            return
        removed = self.config_data["ai_profiles"].pop(self.selected_model_idx)
        if self.config_data["active_ai_id"] == removed["id"]:
            self.config_data["active_ai_id"] = self.config_data["ai_profiles"][0]["id"]
        self.selected_model_idx = max(0, self.selected_model_idx - 1)
        self._load_models_into_list()

    def _set_selected_model_active(self) -> None:
        self._commit_current_model()
        self.config_data["active_ai_id"] = self.config_data["ai_profiles"][
            self.selected_model_idx
        ]["id"]
        self._load_models_into_list()

    # ---------- Tab 2: 服务商统一管理（Base URL + API Key） ----------
    def _build_provider_tab(self) -> None:
        layout = QHBoxLayout(self.provider_tab)
        layout.setContentsMargins(14, 14, 14, 14)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.addWidget(QLabel("服务商列表（同厂家多模型共用）："))

        self.provider_list = QListWidget()
        self.provider_list.currentRowChanged.connect(self._on_select_provider)
        left_lay.addWidget(self.provider_list, 1)

        row_btns = QHBoxLayout()
        btn_add = QPushButton("新增服务商")
        btn_del = QPushButton("删除")
        btn_del.setObjectName("DangerBtn")
        btn_add.clicked.connect(self._add_provider)
        btn_del.clicked.connect(self._delete_provider)
        row_btns.addWidget(btn_add)
        row_btns.addWidget(btn_del)
        left_lay.addLayout(row_btns)

        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(10, 0, 0, 0)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("快捷填入地址："))
        for pname, purl in PROVIDER_PRESETS:
            btn = QPushButton(pname)
            btn.clicked.connect(
                lambda _=False, n=pname, u=purl: self._apply_provider_preset(n, u)
            )
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        right_lay.addLayout(preset_row)

        form = QFormLayout()
        form.setSpacing(12)

        self.edit_prov_name = QLineEdit()
        self.edit_prov_url = QLineEdit()
        self.edit_prov_key = QLineEdit()
        self.edit_prov_key.setEchoMode(QLineEdit.EchoMode.Password)

        key_row = QHBoxLayout()
        key_row.addWidget(self.edit_prov_key, 1)
        self.chk_show_prov_key = QCheckBox("显示")
        self.chk_show_prov_key.toggled.connect(
            lambda checked: self.edit_prov_key.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        key_row.addWidget(self.chk_show_prov_key)

        form.addRow("服务商名称：", self.edit_prov_name)
        form.addRow("Base URL：", self.edit_prov_url)
        form.addRow("API Key：", key_row)

        right_lay.addLayout(form)
        right_lay.addStretch(1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([240, 580])

    def _apply_provider_preset(self, name: str, url: str) -> None:
        cur_name = self.edit_prov_name.text().strip()
        if not cur_name or cur_name.startswith("新建服务商"):
            self.edit_prov_name.setText(name)
        self.edit_prov_url.setText(url)
        self._commit_current_provider()

    def _load_providers_into_list(self) -> None:
        self._loading_ui = True
        self.provider_list.clear()
        for p in self.config_data["providers"]:
            self.provider_list.addItem(QListWidgetItem(p["name"]))
        self.selected_provider_idx = min(
            max(0, self.selected_provider_idx), len(self.config_data["providers"]) - 1
        )
        if self.provider_list.count() > 0:
            self.provider_list.setCurrentRow(self.selected_provider_idx)
            self._fill_provider_form(self.selected_provider_idx)
        self._loading_ui = False

    def _fill_provider_form(self, idx: int) -> None:
        p = self.config_data["providers"][idx]
        self.edit_prov_name.setText(p["name"])
        self.edit_prov_url.setText(p["base_url"])
        self.edit_prov_key.setText(p["api_key"])

    def _commit_current_provider(self) -> None:
        if not (0 <= self.selected_provider_idx < len(self.config_data["providers"])):
            return
        p = self.config_data["providers"][self.selected_provider_idx]
        p["name"] = self.edit_prov_name.text().strip() or "未命名服务商"
        p["base_url"] = self.edit_prov_url.text().strip()
        p["api_key"] = self.edit_prov_key.text().strip()
        item = self.provider_list.item(self.selected_provider_idx)
        if item:
            item.setText(p["name"])

    def _on_select_provider(self, row: int) -> None:
        if self._loading_ui or row < 0:
            return
        if row != self.selected_provider_idx:
            self._commit_current_provider()
            self.selected_provider_idx = row
            self._fill_provider_form(row)

    def _add_provider(self) -> None:
        self._commit_current_provider()
        self.config_data["providers"].append(
            {
                "id": f"provider_{uuid.uuid4().hex[:8]}",
                "name": f"新建服务商 {len(self.config_data['providers']) + 1}",
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "",
            }
        )
        self.selected_provider_idx = len(self.config_data["providers"]) - 1
        self._load_providers_into_list()

    def _delete_provider(self) -> None:
        if len(self.config_data["providers"]) <= 1:
            self._show_notice("至少需要保留一个服务商。", is_error=True)
            return
        removed = self.config_data["providers"].pop(self.selected_provider_idx)
        fallback_id = self.config_data["providers"][0]["id"]
        for m in self.config_data["ai_profiles"]:
            if m["provider_id"] == removed["id"]:
                m["provider_id"] = fallback_id
        self.selected_provider_idx = max(0, self.selected_provider_idx - 1)
        self._load_providers_into_list()
        self._show_notice(f"已删除服务商「{removed['name']}」，关联模型已自动改绑。")

    # ---------- Tab 3: 公共提示词库 ----------
    def _build_prompt_tab(self) -> None:
        layout = QHBoxLayout(self.prompt_tab)
        layout.setContentsMargins(14, 14, 14, 14)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.addWidget(QLabel("公共提示词模板："))

        self.prompt_list = QListWidget()
        self.prompt_list.currentRowChanged.connect(self._on_select_prompt)
        left_lay.addWidget(self.prompt_list, 1)

        row_btns = QHBoxLayout()
        btn_add = QPushButton("新增")
        btn_dup = QPushButton("复制")
        btn_del = QPushButton("删除")
        btn_del.setObjectName("DangerBtn")
        btn_add.clicked.connect(self._add_prompt)
        btn_dup.clicked.connect(self._duplicate_prompt)
        btn_del.clicked.connect(self._delete_prompt)
        row_btns.addWidget(btn_add)
        row_btns.addWidget(btn_dup)
        row_btns.addWidget(btn_del)
        left_lay.addLayout(row_btns)

        btn_def = QPushButton("设为全局默认提示词")
        btn_def.setObjectName("PrimaryBtn")
        btn_def.clicked.connect(self._set_selected_prompt_default)
        left_lay.addWidget(btn_def)

        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(10, 0, 0, 0)

        form = QFormLayout()
        form.setSpacing(10)
        self.edit_prompt_name = QLineEdit()
        self.edit_prompt_content = QTextEdit()
        self.edit_prompt_content.setMinimumHeight(240)
        form.addRow("模板名称：", self.edit_prompt_name)
        form.addRow("提示词内容：", self.edit_prompt_content)
        right_lay.addLayout(form, 1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([240, 580])

    def _load_prompts_into_list(self) -> None:
        self._loading_ui = True
        self.prompt_list.clear()
        def_id = self.config_data["default_prompt_id"]
        for pr in self.config_data["prompts"]:
            prefix = "★ " if pr["id"] == def_id else "   "
            self.prompt_list.addItem(QListWidgetItem(f"{prefix}{pr['name']}"))
        self.selected_prompt_idx = min(
            max(0, self.selected_prompt_idx), len(self.config_data["prompts"]) - 1
        )
        if self.prompt_list.count() > 0:
            self.prompt_list.setCurrentRow(self.selected_prompt_idx)
            self._fill_prompt_form(self.selected_prompt_idx)
        self._loading_ui = False

    def _fill_prompt_form(self, idx: int) -> None:
        pr = self.config_data["prompts"][idx]
        self.edit_prompt_name.setText(pr["name"])
        self.edit_prompt_content.setPlainText(pr["content"])

    def _commit_current_prompt(self) -> None:
        if not (0 <= self.selected_prompt_idx < len(self.config_data["prompts"])):
            return
        pr = self.config_data["prompts"][self.selected_prompt_idx]
        pr["name"] = self.edit_prompt_name.text().strip() or "未命名提示词"
        pr["content"] = self.edit_prompt_content.toPlainText().strip() or AI_PROMPT
        def_id = self.config_data["default_prompt_id"]
        prefix = "★ " if pr["id"] == def_id else "   "
        item = self.prompt_list.item(self.selected_prompt_idx)
        if item:
            item.setText(f"{prefix}{pr['name']}")

    def _on_select_prompt(self, row: int) -> None:
        if self._loading_ui or row < 0:
            return
        if row != self.selected_prompt_idx:
            self._commit_current_prompt()
            self.selected_prompt_idx = row
            self._fill_prompt_form(row)

    def _add_prompt(self) -> None:
        self._commit_current_prompt()
        self.config_data["prompts"].append(
            {
                "id": f"prompt_{uuid.uuid4().hex[:8]}",
                "name": f"提示词模板 {len(self.config_data['prompts']) + 1}",
                "content": AI_PROMPT,
            }
        )
        self.selected_prompt_idx = len(self.config_data["prompts"]) - 1
        self._load_prompts_into_list()

    def _duplicate_prompt(self) -> None:
        self._commit_current_prompt()
        src = copy.deepcopy(self.config_data["prompts"][self.selected_prompt_idx])
        src["id"] = f"prompt_{uuid.uuid4().hex[:8]}"
        src["name"] = f"{src['name']} - 副本"
        self.config_data["prompts"].append(src)
        self.selected_prompt_idx = len(self.config_data["prompts"]) - 1
        self._load_prompts_into_list()

    def _delete_prompt(self) -> None:
        if len(self.config_data["prompts"]) <= 1:
            self._show_notice("至少需要保留一个提示词模板。", is_error=True)
            return
        removed = self.config_data["prompts"].pop(self.selected_prompt_idx)
        if self.config_data["default_prompt_id"] == removed["id"]:
            self.config_data["default_prompt_id"] = self.config_data["prompts"][0]["id"]
        for m in self.config_data["ai_profiles"]:
            if m.get("prompt_id") == removed["id"]:
                m["prompt_id"] = PROMPT_MODE_DEFAULT
        self.selected_prompt_idx = max(0, self.selected_prompt_idx - 1)
        self._load_prompts_into_list()

    def _set_selected_prompt_default(self) -> None:
        self._commit_current_prompt()
        self.config_data["default_prompt_id"] = self.config_data["prompts"][
            self.selected_prompt_idx
        ]["id"]
        self._load_prompts_into_list()

    # ---------- Tab 4: 输出位置、尺寸与样式 ----------
    def _build_display_tab(self) -> None:
        lay = QVBoxLayout(self.display_tab)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        self.combo_pos = QComboBox()
        for _, label in POSITION_OPTIONS:
            self.combo_pos.addItem(label)
        self.combo_pos.currentIndexChanged.connect(self._on_style_changed)

        self.btn_drag_picker = QPushButton("拖动框定位 / 调大小")
        self.btn_drag_picker.setObjectName("PrimaryBtn")
        self.btn_drag_picker.clicked.connect(self._toggle_position_picker)

        pos_row = QHBoxLayout()
        pos_row.addWidget(self.combo_pos, 1)
        pos_row.addWidget(self.btn_drag_picker)

        self.spin_mx = NumberStepper(0, 2000, step=4)
        self.spin_mx.valueChanged.connect(self._on_style_changed)

        self.spin_my = NumberStepper(0, 2000, step=4)
        self.spin_my.valueChanged.connect(self._on_style_changed)

        self.spin_cx = NumberStepper(0, 10000, step=10)
        self.spin_cx.valueChanged.connect(self._on_style_changed)

        self.spin_cy = NumberStepper(0, 10000, step=10)
        self.spin_cy.valueChanged.connect(self._on_style_changed)

        self.spin_max_w = NumberStepper(180, 3840, step=20)
        self.spin_max_w.valueChanged.connect(self._on_style_changed)

        self.spin_max_h = NumberStepper(80, 2160, step=20)
        self.spin_max_h.valueChanged.connect(self._on_style_changed)

        self.chk_fixed_size = QCheckBox(
            "固定显示框尺寸（取消勾选时按文字自适应，超出设定宽高自动换行并支持滚动）"
        )
        self.chk_fixed_size.toggled.connect(self._on_style_changed)

        grid.addWidget(QLabel("显示位置："), 0, 0)
        grid.addLayout(pos_row, 0, 1, 1, 3)

        grid.addWidget(QLabel("水平边距 (px)："), 1, 0)
        grid.addWidget(self.spin_mx, 1, 1)
        grid.addWidget(QLabel("垂直边距 (px)："), 1, 2)
        grid.addWidget(self.spin_my, 1, 3)

        grid.addWidget(QLabel("自定义 X 坐标："), 2, 0)
        grid.addWidget(self.spin_cx, 2, 1)
        grid.addWidget(QLabel("自定义 Y 坐标："), 2, 2)
        grid.addWidget(self.spin_cy, 2, 3)

        grid.addWidget(QLabel("显示框宽度 (px)："), 3, 0)
        grid.addWidget(self.spin_max_w, 3, 1)
        grid.addWidget(QLabel("显示框高度 (px)："), 3, 2)
        grid.addWidget(self.spin_max_h, 3, 3)

        grid.addWidget(QLabel("尺寸模式："), 4, 0)
        grid.addWidget(self.chk_fixed_size, 4, 1, 1, 3)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #E5E7EB;")
        grid.addWidget(line, 5, 0, 1, 4)

        self.combo_font = QComboBox()
        self.combo_font.setEditable(True)
        self.combo_font.addItems(
            [
                "Microsoft YaHei UI",
                "PingFang SC",
                "Hiragino Sans GB",
                "Segoe UI",
                "SimHei",
                "Consolas",
                "Arial",
            ]
        )
        self.combo_font.currentTextChanged.connect(self._on_style_changed)

        self.spin_size = NumberStepper(10, 72, step=1)
        self.spin_size.valueChanged.connect(self._on_style_changed)

        self.chk_bold = QCheckBox("加粗")
        self.chk_bold.toggled.connect(self._on_style_changed)

        size_row = QHBoxLayout()
        size_row.addWidget(self.spin_size, 1)
        size_row.addWidget(self.chk_bold)

        grid.addWidget(QLabel("字体名称："), 6, 0)
        grid.addWidget(self.combo_font, 6, 1)
        grid.addWidget(QLabel("字号大小："), 6, 2)
        grid.addLayout(size_row, 6, 3)

        color_row = QHBoxLayout()
        self.color_swatch = QLabel()
        self.color_swatch.setFixedSize(26, 26)
        self.color_swatch.setStyleSheet(
            "border: 1px solid #9CA3AF; border-radius: 4px;"
        )
        self.edit_color = QLineEdit()
        self.edit_color.setFixedWidth(92)
        self.edit_color.textChanged.connect(self._on_style_changed)
        btn_pick = QPushButton("调色板...")
        btn_pick.clicked.connect(self._pick_font_color)

        color_row.addWidget(self.color_swatch)
        color_row.addWidget(self.edit_color)
        color_row.addWidget(btn_pick)

        for preset in (
            "#FFFFFF",
            "#E5E7EB",
            "#FFD60A",
            "#34C759",
            "#38BDF8",
            "#FF453A",
            "#111827",
        ):
            swatch_btn = QPushButton()
            swatch_btn.setFixedSize(22, 22)
            swatch_btn.setStyleSheet(
                f"background:{preset}; border:1px solid #9CA3AF; border-radius:4px; padding:0;"
            )
            swatch_btn.clicked.connect(
                lambda _=False, c=preset: self.edit_color.setText(c)
            )
            color_row.addWidget(swatch_btn)
        color_row.addStretch(1)

        grid.addWidget(QLabel("字体颜色："), 7, 0)
        grid.addLayout(color_row, 7, 1, 1, 3)

        self.chk_bg_card = QCheckBox("常驻显示半透明圆角底框（提升复杂壁纸下的可读性）")
        self.chk_bg_card.toggled.connect(self._on_style_changed)
        self.chk_hover_bg_card = QCheckBox(
            "鼠标移入结果区时强制显示半透明圆角底框（离开自动还原）"
        )
        self.chk_hover_bg_card.toggled.connect(self._on_style_changed)

        bg_card_lay = QVBoxLayout()
        bg_card_lay.setContentsMargins(0, 0, 0, 0)
        bg_card_lay.setSpacing(6)
        bg_card_lay.addWidget(self.chk_bg_card)
        bg_card_lay.addWidget(self.chk_hover_bg_card)

        grid.addWidget(QLabel("背景底框："), 8, 0, Qt.AlignmentFlag.AlignTop)
        grid.addLayout(bg_card_lay, 8, 1, 1, 3)

        opacity_row = QHBoxLayout()
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(10, 100)
        self.slider_opacity.valueChanged.connect(self._on_style_changed)
        self.lbl_opacity = QLabel("92%")
        self.lbl_opacity.setFixedWidth(44)
        opacity_row.addWidget(self.slider_opacity, 1)
        opacity_row.addWidget(self.lbl_opacity)

        grid.addWidget(QLabel("整体透明度："), 9, 0)
        grid.addLayout(opacity_row, 9, 1, 1, 3)

        hover_opacity_row = QHBoxLayout()
        self.chk_hover_opacity = QCheckBox("鼠标移入时提高不透明度至")
        self.chk_hover_opacity.toggled.connect(self._on_style_changed)
        self.slider_hover_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_hover_opacity.setRange(10, 100)
        self.slider_hover_opacity.valueChanged.connect(self._on_style_changed)
        self.lbl_hover_opacity = QLabel("95%")
        self.lbl_hover_opacity.setFixedWidth(44)
        hover_opacity_row.addWidget(self.chk_hover_opacity)
        hover_opacity_row.addWidget(self.slider_hover_opacity, 1)
        hover_opacity_row.addWidget(self.lbl_hover_opacity)

        grid.addWidget(QLabel("悬停提亮："), 10, 0)
        grid.addLayout(hover_opacity_row, 10, 1, 1, 3)

        lay.addLayout(grid)

        preview_row = QHBoxLayout()
        btn_preview = QPushButton("显示 / 刷新预览文字")
        btn_preview.clicked.connect(self._preview_on_desktop)
        btn_scroll_test = QPushButton("长文本滚动测试")
        btn_scroll_test.clicked.connect(self._preview_long_text_on_desktop)
        tip = QLabel("超出高度后，鼠标悬停框内滚轮或按滚动快捷键即可上下翻页")
        tip.setStyleSheet("color: #6B7280; font-size: 12px;")
        preview_row.addWidget(btn_preview)
        preview_row.addWidget(btn_scroll_test)
        preview_row.addWidget(tip)
        preview_row.addStretch(1)
        lay.addLayout(preview_row)
        lay.addStretch(1)

    def _toggle_position_picker(self) -> None:
        if self._picker is not None and self._picker.isVisible():
            self._close_position_picker()
            return

        disp = self._collect_display_from_ui()
        initial_pos = self.controller.overlay.get_current_box_origin(disp)

        self._loading_ui = True
        self.combo_pos.setCurrentText(POSITION_KEY_TO_LABEL["custom"])
        self.spin_cx.setValue(initial_pos.x())
        self.spin_cy.setValue(initial_pos.y())
        self._loading_ui = False
        self._update_display_widget_states()

        disp = self._collect_display_from_ui()
        self.controller.overlay.set_picker_active(True)

        self._picker = PositionPickerBox(disp, initial_pos)
        self._picker.position_changed.connect(self._on_picker_moved)
        self._picker.size_changed.connect(self._on_picker_resized)
        self._picker.picker_closed.connect(self._on_picker_closed)
        self._picker.show()
        self._picker.raise_()
        self._picker.activateWindow()
        self.btn_drag_picker.setText("完成定位 / 调大小")

    def _on_picker_moved(self, rx: int, ry: int) -> None:
        self._loading_ui = True
        self.spin_cx.setValue(rx)
        self.spin_cy.setValue(ry)
        self._loading_ui = False

    def _on_picker_resized(self, w: int, h: int) -> None:
        self._loading_ui = True
        self.spin_max_w.setValue(w)
        self.spin_max_h.setValue(h)
        self._loading_ui = False

    def _on_picker_closed(self) -> None:
        self._picker = None
        self.btn_drag_picker.setText("拖动框定位 / 调大小")
        self.controller.overlay.set_picker_active(False)
        self._on_style_changed()

    def _close_position_picker(self) -> None:
        if self._picker is not None:
            picker = self._picker
            self._picker = None
            picker.close()

    def sync_opacity_from_hotkey(self, opacity: float) -> None:
        self._loading_ui = True
        pct = int(round(opacity * 100))
        self.slider_opacity.setValue(pct)
        self.lbl_opacity.setText(f"{pct}%")
        self.config_data["display"]["opacity"] = opacity
        self._loading_ui = False
        if self._picker is not None:
            self._picker.update_style(self._collect_display_from_ui())

    def _load_display_into_ui(self) -> None:
        self._loading_ui = True
        disp = self.config_data["display"]
        label = POSITION_KEY_TO_LABEL.get(disp["position"], "左下角")
        self.combo_pos.setCurrentText(label)
        self.spin_mx.setValue(disp["margin_x"])
        self.spin_my.setValue(disp["margin_y"])
        self.spin_cx.setValue(disp["custom_x"])
        self.spin_cy.setValue(disp["custom_y"])
        self.spin_max_w.setValue(disp["max_width"])
        self.spin_max_h.setValue(disp.get("max_height", 360))
        self.chk_fixed_size.setChecked(bool(disp.get("fixed_size", False)))
        self.combo_font.setCurrentText(disp["font_family"])
        self.spin_size.setValue(disp["font_size"])
        self.chk_bold.setChecked(disp["font_bold"])
        self.edit_color.setText(disp["font_color"])
        self.chk_bg_card.setChecked(disp.get("show_bg_card", True))
        self.chk_hover_bg_card.setChecked(disp.get("hover_show_bg_card", False))
        self.slider_opacity.setValue(int(round(disp["opacity"] * 100)))
        self.chk_hover_opacity.setChecked(disp.get("hover_boost_opacity", False))
        self.slider_hover_opacity.setValue(
            int(round(disp.get("hover_opacity", 0.95) * 100))
        )
        self._loading_ui = False
        self._update_display_widget_states()

    def _collect_display_from_ui(self) -> dict:
        pos_key = POSITION_LABEL_TO_KEY.get(self.combo_pos.currentText(), "bottom_left")
        color = self.edit_color.text().strip()
        if not QColor(color).isValid():
            color = "#E5E7EB"
        return {
            "position": pos_key,
            "margin_x": self.spin_mx.value(),
            "margin_y": self.spin_my.value(),
            "custom_x": self.spin_cx.value(),
            "custom_y": self.spin_cy.value(),
            "max_width": self.spin_max_w.value(),
            "max_height": self.spin_max_h.value(),
            "fixed_size": self.chk_fixed_size.isChecked(),
            "font_family": self.combo_font.currentText().strip() or DEFAULT_FONT_FAMILY,
            "font_size": self.spin_size.value(),
            "font_bold": self.chk_bold.isChecked(),
            "font_color": color,
            "opacity": round(self.slider_opacity.value() / 100.0, 2),
            "show_bg_card": self.chk_bg_card.isChecked(),
            "hover_show_bg_card": self.chk_hover_bg_card.isChecked(),
            "hover_boost_opacity": self.chk_hover_opacity.isChecked(),
            "hover_opacity": round(self.slider_hover_opacity.value() / 100.0, 2),
            "bg_color": self.config_data["display"].get("bg_color", "#111827"),
        }

    def _update_display_widget_states(self) -> None:
        is_custom = (
            POSITION_LABEL_TO_KEY.get(self.combo_pos.currentText(), "bottom_left")
            == "custom"
        )
        self.spin_mx.setEnabled(not is_custom)
        self.spin_my.setEnabled(not is_custom)
        self.spin_cx.setEnabled(is_custom)
        self.spin_cy.setEnabled(is_custom)

        color = self.edit_color.text().strip()
        if QColor(color).isValid():
            self.color_swatch.setStyleSheet(
                f"background:{color}; border:1px solid #9CA3AF; border-radius:4px;"
            )
        self.lbl_opacity.setText(f"{self.slider_opacity.value()}%")
        hover_op_on = self.chk_hover_opacity.isChecked()
        self.slider_hover_opacity.setEnabled(hover_op_on)
        self.lbl_hover_opacity.setEnabled(hover_op_on)
        self.lbl_hover_opacity.setText(f"{self.slider_hover_opacity.value()}%")

    def _pick_font_color(self) -> None:
        initial = QColor(self.edit_color.text().strip())
        chosen = QColorDialog.getColor(initial, self, "选择输出字体颜色")
        if chosen.isValid():
            self.edit_color.setText(chosen.name().upper())

    def _on_style_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_display_widget_states()
        disp = self._collect_display_from_ui()
        if self._picker is not None:
            self._picker.update_style(disp)
        self.controller.overlay.apply_display_settings(disp, show_preview_if_empty=False)

    def _preview_on_desktop(self) -> None:
        disp = self._collect_display_from_ui()
        prof = self.controller.config_mgr.get_active_profile()
        self.controller.overlay.apply_display_settings(
            disp, show_preview_if_empty=False
        )
        self.controller.overlay.set_result_visible(True)
        self.controller.overlay.set_result_text(
            f"【样式预览】当前模型：{prof['name']} ({prof['provider_name']} / {prof['model']})\n"
            f"框体尺寸：{disp['max_width']} × {disp['max_height']} px | 位置、字号、颜色与透明度均可实时调节。",
            is_error=False,
        )

    def _preview_long_text_on_desktop(self) -> None:
        disp = self._collect_display_from_ui()
        hk = self.controller.config_mgr.get_hotkeys()
        lines = [
            f"【长文本滚动与复制测试】当前设定尺寸：{disp['max_width']} × {disp['max_height']} px",
            "• 滚轮滚动：将鼠标移到结果框区域内直接滚动滚轮",
            f"• 快捷键滚动：{hk['scroll_up']}（上滚） / {hk['scroll_down']}（下滚）",
            f"• 一键复制结果：{hk['copy_result']}",
            "-" * 42,
        ]
        for i in range(1, 25):
            lines.append(
                f"第 {i:02d} 行示例解析内容：当 AI 输出的文字较长、超出设定的结果显示框高度时，系统会自动裁剪并支持滚轮或快捷键滚动查看。"
            )
        self.controller.overlay.apply_display_settings(
            disp, show_preview_if_empty=False
        )
        self.controller.overlay.set_result_visible(True)
        self.controller.overlay.set_result_text("\n".join(lines), is_error=False)

    # ---------- Tab 5: 快捷键设置 ----------
    def _build_hotkey_tab(self) -> None:
        lay = QVBoxLayout(self.hotkey_tab)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)

        tip = QLabel(
            "点击对应输入框后直接按下新的组合键（如 Ctrl+Alt+S、Ctrl+Alt+C 等），按 Esc 取消本次录入。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #4B5563; font-size: 12px;")
        lay.addWidget(tip)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        form = QFormLayout(container)
        form.setSpacing(10)
        form.setContentsMargins(0, 4, 8, 4)

        self.hotkey_edits: dict[str, HotkeyCaptureEdit] = {}
        for action_id, label in HOTKEY_LABELS:
            edit = HotkeyCaptureEdit()
            edit.setFixedWidth(250)
            edit.capturing_state_changed.connect(
                self.controller.hotkeys.set_suspended
            )
            self.hotkey_edits[action_id] = edit
            form.addRow(f"{label}：", edit)

        scroll.setWidget(container)
        lay.addWidget(scroll, 1)

        btn_reset = QPushButton("恢复默认快捷键")
        btn_reset.clicked.connect(self._reset_default_hotkeys)
        lay.addWidget(btn_reset, 0, Qt.AlignmentFlag.AlignLeft)

    def _load_hotkeys_into_ui(self) -> None:
        hotkeys = self.config_data.get("hotkeys", DEFAULT_HOTKEYS)
        for action_id, edit in self.hotkey_edits.items():
            edit.setText(hotkeys.get(action_id, DEFAULT_HOTKEYS[action_id]))

    def _reset_default_hotkeys(self) -> None:
        for action_id, edit in self.hotkey_edits.items():
            edit.setText(DEFAULT_HOTKEYS[action_id])

    def _collect_hotkeys_from_ui(self) -> dict[str, str] | None:
        result: dict[str, str] = {}
        seen: dict[frozenset[str], str] = {}
        label_map = dict(HOTKEY_LABELS)
        for action_id, edit in self.hotkey_edits.items():
            combo = edit.text().strip()
            tokens = parse_hotkey_tokens(combo)
            if not tokens:
                self.tabs.setCurrentWidget(self.hotkey_tab)
                self._show_notice(
                    f"请为「{label_map[action_id]}」设置有效快捷键。", is_error=True
                )
                return None
            if tokens in seen:
                conflict_name = label_map[seen[tokens]]
                self.tabs.setCurrentWidget(self.hotkey_tab)
                self._show_notice(
                    f"「{label_map[action_id]}」与「{conflict_name}」快捷键（{combo}）冲突。",
                    is_error=True,
                )
                return None
            seen[tokens] = action_id
            result[action_id] = combo
        return result

    def _export_config(self) -> None:
        self._commit_current_provider()
        self._commit_current_prompt()
        self._commit_current_model()
        hotkeys = self._collect_hotkeys_from_ui()
        if hotkeys is None:
            return

        export_snapshot = copy.deepcopy(self.config_data)
        export_snapshot["display"] = self._collect_display_from_ui()
        export_snapshot["hotkeys"] = hotkeys

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("导出配置")
        msg_box.setText("导出时是否包含各服务商的 API Key？")
        msg_box.setInformativeText(
            "• 自用备份或迁移电脑：请选择「包含 API Key」\n"
            "• 分享给他人使用：请选择「不含 API Key（脱敏）」"
        )
        btn_with_key = msg_box.addButton(
            "包含 API Key", QMessageBox.ButtonRole.AcceptRole
        )
        btn_no_key = msg_box.addButton(
            "不含 API Key（脱敏）", QMessageBox.ButtonRole.ActionRole
        )
        btn_cancel = msg_box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        msg_box.setDefaultButton(btn_with_key)
        msg_box.exec()

        clicked = msg_box.clickedButton()
        if clicked is None or clicked == btn_cancel:
            return
        include_keys = clicked == btn_with_key

        default_name = (
            f"overlay_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        default_path = str(self.controller.config_mgr.path.parent / default_name)

        self.controller.hotkeys.set_suspended(True)
        try:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "选择配置导出位置",
                default_path,
                "JSON 配置文件 (*.json);;所有文件 (*.*)",
            )
        finally:
            self.controller.hotkeys.set_suspended(False)

        if not file_path:
            return
        if not file_path.lower().endswith(".json"):
            file_path += ".json"

        try:
            saved = self.controller.config_mgr.export_config_file(
                file_path, data=export_snapshot, include_api_keys=include_keys
            )
            tag = "含 API Key" if include_keys else "已脱敏"
            self._show_notice(f"导出成功（{tag}）：{saved.name}")
        except Exception as exc:
            self._show_notice(f"导出失败：{exc}", is_error=True)

    def _import_config(self) -> None:
        start_dir = str(self.controller.config_mgr.path.parent)
        self.controller.hotkeys.set_suspended(True)
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择要导入的配置文件",
                start_dir,
                "JSON 配置文件 (*.json);;所有文件 (*.*)",
            )
        finally:
            self.controller.hotkeys.set_suspended(False)

        if not file_path:
            return

        try:
            imported = self.controller.config_mgr.load_config_file(file_path)
        except Exception as exc:
            self._show_notice(f"导入失败：{exc}", is_error=True)
            return

        self._close_position_picker()
        self.config_data = imported
        self.selected_provider_idx = 0
        self.selected_prompt_idx = 0
        self.selected_model_idx = 0

        self._load_providers_into_list()
        self._load_prompts_into_list()
        self._load_models_into_list()
        self._load_display_into_ui()
        self._load_hotkeys_into_ui()

        self.controller.overlay.apply_display_settings(
            self.config_data["display"], show_preview_if_empty=False
        )
        self._show_notice(
            f"已载入「{Path(file_path).name}」，确认无误后请点击「保存并应用」生效"
        )

    def _save_and_accept(self) -> None:
        self._close_position_picker()
        self._commit_current_provider()
        self._commit_current_prompt()
        self._commit_current_model()
        hotkeys = self._collect_hotkeys_from_ui()
        if hotkeys is None:
            return
        self.config_data["display"] = self._collect_display_from_ui()
        self.config_data["hotkeys"] = hotkeys
        self.controller.config_mgr.save_all(self.config_data)
        self.controller.reload_from_config()
        self.accept()

    def reject(self) -> None:
        self._close_position_picker()
        self.controller.hotkeys.set_suspended(False)
        self.controller.reload_from_config()
        super().reject()

    def closeEvent(self, event) -> None:
        self._close_position_picker()
        self.controller.hotkeys.set_suspended(False)
        super().closeEvent(event)


# ========================== 应用总控制器 ==========================
class AppController(QObject):
    """串联叠加层、系统托盘、自定义全局快捷键与后台 AI 请求。"""

    analysis_finished = Signal(int, str, bool)

    def __init__(
        self,
        app: QApplication,
        screenshots_dir: Path | str | None = None,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        show_demo: bool = False,
        enable_tray: bool = True,
        analyzer: Callable[[Path], str] | None = None,
    ) -> None:
        super().__init__()
        self.app = app
        self.screenshots_dir = (
            Path(screenshots_dir) if screenshots_dir else DEFAULT_SCREENSHOT_DIR
        )
        self.config_mgr = ConfigManager(config_path=config_path)
        self._custom_analyzer = analyzer
        self._capturing = False
        self._analysis_seq = 0
        self._last_ai_result: str = ""
        self._settings_dialog: SettingsDialog | None = None

        self.overlay = OverlayWindow(
            display_cfg=self.config_mgr.get_display(), show_demo=show_demo
        )
        self.overlay.show()

        self.analysis_finished.connect(self._on_analysis_finished)

        self.app.screenAdded.connect(lambda _s: self.overlay.sync_geometry())
        self.app.screenRemoved.connect(lambda _s: self.overlay.sync_geometry())

        self.hotkeys = GlobalHotkeyManager(self.config_mgr.get_hotkeys(), self)
        self.hotkeys.action_triggered.connect(self._on_hotkey_action)
        self.hotkeys.wheel_scrolled.connect(self._on_global_wheel)
        self.hotkeys.start()

        self.tray: QSystemTrayIcon | None = None
        if enable_tray and QSystemTrayIcon.isSystemTrayAvailable():
            self._init_tray()

    def _on_hotkey_action(self, action_id: str) -> None:
        if action_id == "screenshot":
            self.trigger_screenshot()
        elif action_id == "copy_result":
            self.copy_result_to_clipboard()
        elif action_id == "switch_model":
            self.switch_next_ai()
        elif action_id == "toggle_visibility":
            self.toggle_result_visibility()
        elif action_id == "scroll_up":
            self.overlay.scroll_page(-1)
        elif action_id == "scroll_down":
            self.overlay.scroll_page(+1)
        elif action_id == "opacity_up":
            self.adjust_opacity(+0.05)
        elif action_id == "opacity_down":
            self.adjust_opacity(-0.05)
        elif action_id == "exit":
            self.quit_app()

    def _on_global_wheel(self, dy: int) -> None:
        if not self.overlay.can_scroll():
            return
        cursor_pos = QCursor.pos()
        # 如果鼠标正在设置窗口上滚动，不干扰设置窗口
        if (
            self._settings_dialog is not None
            and self._settings_dialog.isVisible()
            and self._settings_dialog.frameGeometry().contains(cursor_pos)
        ):
            return
        if self.overlay.is_global_point_in_result_box(cursor_pos):
            self.overlay.scroll_by(-dy * 56)

    def copy_result_to_clipboard(self) -> None:
        text = self.overlay.get_result_text().strip() or self._last_ai_result.strip()
        if not text:
            self.overlay.show_toast("无内容", is_error=True, duration_ms=900)
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.overlay.show_toast("已复制", duration_ms=900)
            print(f"Copied result to clipboard ({len(text)} chars)", flush=True)

    def adjust_opacity(self, delta: float) -> None:
        current = float(self.config_mgr.get_display().get("opacity", 0.92))
        new_val = self.config_mgr.set_opacity(current + delta)
        self.overlay.apply_display_settings(
            self.config_mgr.get_display(), show_preview_if_empty=False
        )
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.sync_opacity_from_hotkey(new_val)

    def _init_tray(self) -> None:
        self.tray = QSystemTrayIcon(create_tray_icon(), self)
        self.tray_menu = QMenu()
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(self._on_tray_activated)
        self._rebuild_tray_menu()
        self.tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.open_settings()

    def _rebuild_tray_menu(self) -> None:
        if not self.tray:
            return
        self.tray_menu.clear()

        snap = self.config_mgr.get_snapshot()
        hk = snap["hotkeys"]
        active_id = snap["active_ai_id"]
        active_prof = self.config_mgr.get_active_profile()

        act_shot = QAction(f"立即截图分析 ({hk['screenshot']})", self.tray_menu)
        act_shot.triggered.connect(self.trigger_screenshot)
        self.tray_menu.addAction(act_shot)

        act_copy = QAction(f"复制当前结果 ({hk['copy_result']})", self.tray_menu)
        act_copy.triggered.connect(self.copy_result_to_clipboard)
        self.tray_menu.addAction(act_copy)

        act_next = QAction(f"切换下一个模型 ({hk['switch_model']})", self.tray_menu)
        act_next.triggered.connect(self.switch_next_ai)
        self.tray_menu.addAction(act_next)

        act_vis = QAction(f"显示结果区域 ({hk['toggle_visibility']})", self.tray_menu)
        act_vis.setCheckable(True)
        act_vis.setChecked(self.overlay.is_result_visible())
        act_vis.triggered.connect(self.toggle_result_visibility)
        self.tray_menu.addAction(act_vis)

        scroll_menu = self.tray_menu.addMenu("滚动结果区")
        act_sup = QAction(f"向上滚动 ({hk['scroll_up']})", scroll_menu)
        act_sup.triggered.connect(lambda: self.overlay.scroll_page(-1))
        act_sdown = QAction(f"向下滚动 ({hk['scroll_down']})", scroll_menu)
        act_sdown.triggered.connect(lambda: self.overlay.scroll_page(+1))
        scroll_menu.addAction(act_sup)
        scroll_menu.addAction(act_sdown)

        opacity_menu = self.tray_menu.addMenu("调整透明度")
        act_up = QAction(f"提高透明度 +5% ({hk['opacity_up']})", opacity_menu)
        act_up.triggered.connect(lambda: self.adjust_opacity(+0.05))
        act_down = QAction(f"降低透明度 -5% ({hk['opacity_down']})", opacity_menu)
        act_down.triggered.connect(lambda: self.adjust_opacity(-0.05))
        opacity_menu.addAction(act_up)
        opacity_menu.addAction(act_down)

        self.tray_menu.addSeparator()

        ai_menu = self.tray_menu.addMenu("选择当前 AI 模型")
        group = QActionGroup(ai_menu)
        group.setExclusive(True)
        for prof in self.config_mgr.get_all_resolved_profiles():
            act = QAction(
                f"{prof['name']} ({prof['provider_name']} / {prof['model']})", ai_menu
            )
            act.setCheckable(True)
            act.setChecked(prof["id"] == active_id)
            act.triggered.connect(
                lambda _checked=False, pid=prof["id"]: self.switch_active_ai(pid)
            )
            group.addAction(act)
            ai_menu.addAction(act)

        act_settings = QAction("模型、服务商与样式设置...", self.tray_menu)
        act_settings.triggered.connect(self.open_settings)
        self.tray_menu.addAction(act_settings)

        act_preview = QAction("显示样式预览文字", self.tray_menu)
        act_preview.triggered.connect(self.show_preview_text)
        self.tray_menu.addAction(act_preview)

        self.tray_menu.addSeparator()

        act_exit = QAction(f"退出 ({hk['exit']})", self.tray_menu)
        act_exit.triggered.connect(self.quit_app)
        self.tray_menu.addAction(act_exit)

        self.tray.setToolTip(f"桌面 AI 助手 - {active_prof['name']}")

    def _display_switched_model(self, prof: dict) -> None:
        self._rebuild_tray_menu()
        self.overlay.set_result_visible(True)
        self.overlay.set_result_text(
            f"已切换模型：{prof['name']}（{prof['provider_name']} / {prof['model']}）",
            is_error=False,
        )
        print(
            f"Switched active AI to: {prof['name']} ({prof['provider_name']} / {prof['model']})",
            flush=True,
        )

    def switch_active_ai(self, profile_id: str) -> None:
        if self.config_mgr.set_active_profile(profile_id):
            self._display_switched_model(self.config_mgr.get_active_profile())

    def switch_next_ai(self) -> None:
        prof = self.config_mgr.cycle_active_profile()
        if prof:
            self._display_switched_model(prof)

    def toggle_result_visibility(self) -> None:
        self.overlay.set_result_visible(not self.overlay.is_result_visible())
        self._rebuild_tray_menu()

    def show_preview_text(self) -> None:
        prof = self.config_mgr.get_active_profile()
        self.overlay.set_result_visible(True)
        self.overlay.set_result_text(
            f"【样式预览】当前模型：{prof['name']} ({prof['provider_name']} / {prof['model']})\n"
            f"提示词：{prof['prompt_name']}",
            is_error=False,
        )
        self._rebuild_tray_menu()

    def open_settings(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        self._settings_dialog = SettingsDialog(self)
        self._settings_dialog.finished.connect(
            lambda _code: setattr(self, "_settings_dialog", None)
        )
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def reload_from_config(self) -> None:
        self.overlay.apply_display_settings(
            self.config_mgr.get_display(), show_preview_if_empty=False
        )
        self.hotkeys.update_hotkeys(self.config_mgr.get_hotkeys())
        self._rebuild_tray_menu()

    def trigger_screenshot(self) -> None:
        if self._capturing:
            return
        self._capturing = True
        try:
            # 静默透明隐身，不调用 hide/show，彻底避免抢焦点
            self.overlay.set_capture_hidden(True)
            self.app.processEvents()

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            output_path = self.screenshots_dir / f"desktop_{timestamp}.png"
            saved_path = capture_all_screens_png(output_path)

            self.overlay.set_capture_hidden(False)
            print(f"Screenshot saved: {saved_path}", flush=True)
            self._analyze_async(saved_path)
        except Exception as exc:
            self.overlay.set_capture_hidden(False)
            self.overlay.set_result_visible(True)
            self.overlay.set_result_text(f"截图失败：{exc}", is_error=True)
            print(f"Screenshot failed: {exc}", file=sys.stderr, flush=True)
        finally:
            self._capturing = False

    def _analyze_async(self, image_path: Path) -> None:
        self._analysis_seq += 1
        req_id = self._analysis_seq
        prof = self.config_mgr.get_active_profile()

        self.overlay.set_result_visible(True)
        self.overlay.set_result_text(f"[{prof['name']}] AI 分析中...", is_error=False)
        self._rebuild_tray_menu()

        def worker() -> None:
            try:
                if self._custom_analyzer is not None:
                    ans = self._custom_analyzer(image_path)
                else:
                    ans = analyze_screenshot_with_ai(
                        image_path,
                        prompt=prof["prompt"],
                        api_key=prof["api_key"],
                        base_url=prof["base_url"],
                        model=prof["model"],
                    )
                ans = ans or "（AI 未返回内容）"
                print(f"[{prof['name']}] answer: {ans}", flush=True)
                self.analysis_finished.emit(req_id, ans, False)
            except Exception as exc:
                msg = f"[{prof['name']}] 分析失败：{exc}"
                print(msg, file=sys.stderr, flush=True)
                self.analysis_finished.emit(req_id, msg, True)

        threading.Thread(target=worker, daemon=True).start()

    def _on_analysis_finished(self, req_id: int, text: str, is_error: bool) -> None:
        if req_id != self._analysis_seq:
            return
        if not is_error:
            self._last_ai_result = text
        self.overlay.set_result_text(text, is_error=is_error)

    def quit_app(self) -> None:
        self.hotkeys.stop()
        if self.tray:
            self.tray.hide()
        if self._settings_dialog:
            self._settings_dialog.close()
        self.overlay.close()
        self.app.quit()


def main() -> None:
    test_ms = None
    show_demo = "--show-demo" in sys.argv[1:]
    if "--test-ms" in sys.argv[1:]:
        idx = sys.argv.index("--test-ms")
        if idx + 1 < len(sys.argv):
            test_ms = int(sys.argv[idx + 1])

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    hide_macos_dock_icon()

    controller = AppController(
        app=app,
        show_demo=show_demo,
        enable_tray=(test_ms is None),
    )

    if test_ms is not None:
        QTimer.singleShot(test_ms, controller.quit_app)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()