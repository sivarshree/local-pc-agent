import json
import os
import sys
import socket
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

import customtkinter as ctk
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from playwright.sync_api import sync_playwright
from pydantic import BaseModel

# --- App Constants & Theme ---
APP_TITLE = "pund.AI for NetAcad"
APP_SUBTITLE = "Personal Universal Neural Daemon Artificial Intelligence"
CONFIG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "pund.AI"
CONFIG_FILE = CONFIG_DIR / "config.json"
CHROME_PROFILE_DIR = CONFIG_DIR / "chrome-profile"
AI_STUDIO_KEY_URL = "https://aistudio.google.com/apikey"

def resource_path(relative_path: str) -> str:
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)

BG_DARK = "#090D10"
CARD_BG = "#11171D"
GUIDE_BG = "#0D1F1A"
BORDER_COLOR = "#1E293B"
EMERALD = "#10B981"
EMERALD_HOVER = "#059669"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
DANGER = "#EF4444"
DANGER_HOVER = "#DC2626"

CLOUD_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]
MAX_TURNS = 60


class QuizDecision(BaseModel):
    reasoning: str
    answer_ids: list[int] = []
    submit_id: int | None = None
    next_id: int | None = None
    done: bool = False


SCAN_DOM_JS = r"""
() => {
    const selectors = 'button, label, select, [role="button"], [role="radio"], [role="checkbox"], input[type="radio"], input[type="checkbox"]';
    const items = [];
    const visibleTextParts = [];
    const vw = window.innerWidth || document.documentElement.clientWidth;
    let id = 1;

    function isInCurrentSlide(el, isNativeCheck = false) {
        if (!el || el.nodeType !== 1) return false;
        if (el.closest('[aria-hidden="true"], script, style, noscript')) return false;

        const style = window.getComputedStyle(el);
        if (isNativeCheck) {
            if (style.display === 'none' || style.visibility === 'hidden') return false;
        } else {
            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
        }

        const rect = el.getBoundingClientRect();
        const box = (rect.width === 0 || rect.height === 0) && isNativeCheck && el.parentElement
            ? el.parentElement.getBoundingClientRect()
            : rect;

        if (box.width === 0 || box.height === 0) return false;
        if (box.right <= 5 || box.left >= vw - 5) return false;
        return true;
    }

    function getQuestionContainer(el) {
        let parent = el.parentElement;
        while (parent && parent !== document.body) {
            const cls = (parent.className || "").toString();
            if (
                (cls.includes('component') || cls.includes('mcq') || cls.includes('question') || cls.includes('matching') || cls.includes('assessment')) &&
                !cls.includes('item') &&
                !cls.includes('option') &&
                !cls.includes('label')
            ) {
                return parent;
            }
            parent = parent.parentElement;
        }
        return null;
    }

    function walk(root) {
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let textNode;
        while ((textNode = walker.nextNode())) {
            const txt = (textNode.nodeValue || "").replace(/\s+/g, ' ').trim();
            if (txt && isInCurrentSlide(textNode.parentElement)) {
                visibleTextParts.push(txt);
            }
        }

        const allNodes = root.querySelectorAll('*');
        for (const el of allNodes) {
            if (el.hasAttribute('data-agent-id')) {
                el.removeAttribute('data-agent-id');
            }
            if (el.shadowRoot) {
                walk(el.shadowRoot);
            }

            const isNativeCheck = el.matches('input[type="checkbox"], input[type="radio"]');
            if (!isInCurrentSlide(el, isNativeCheck)) continue;

            if (el.matches(selectors)) {
                if (el.tagName === 'INPUT') {
                    if (el.closest('label')) continue;
                    if (el.id && root.querySelector(`label[for="${CSS.escape(el.id)}"]`)) continue;
                }
                if (el.tagName === 'DIV' && el.querySelector('label, input')) continue;

                const isCheckable =
                    el.matches('input[type="checkbox"], input[type="radio"], [role="checkbox"], [role="radio"]') ||
                    (el.tagName === 'LABEL' && (el.querySelector('input') || el.getAttribute('for')));

                let text = "";
                if (el.tagName === 'SELECT') {
                    const opts = Array.from(el.options).map(o => o.text.trim()).filter(Boolean);
                    text = `Dropdown (current: "${el.options[el.selectedIndex]?.text.trim() || ''}") options=[${opts.join(' | ')}]`;
                } else {
                    text = (el.innerText || el.getAttribute('aria-label') || el.value || '').replace(/\s+/g, ' ').trim();
                }

                if ((!text || text === 'on') && isCheckable && el.parentElement) {
                    text = (el.parentElement.innerText || '').replace(/\s+/g, ' ').trim();
                }
                if (!text) continue;

                if (['Skip to main content', 'Open menu', 'Close', 'Accessibility', 'Skip All Question', 'Skip Question', 'Scroll Question strip left'].includes(text)) {
                    continue;
                }

                let isChecked = false;
                if (el.tagName === 'LABEL') {
                    const forId = el.getAttribute('for');
                    const input = forId
                        ? (root.getElementById?.(forId) || document.getElementById(forId))
                        : el.querySelector('input');
                    if (input) isChecked = !!input.checked;
                } else {
                    isChecked = !!(el.checked || el.getAttribute('aria-checked') === 'true' || el.getAttribute('aria-pressed') === 'true');
                }

                const checkTarget = el.closest('[class*="item"], [class*="option"]') || el;
                const cls = (checkTarget.className || "").toString();
                if (/\b(is-selected|selected|checked|active)\b/.test(cls)) {
                    isChecked = true;
                }

                const isDisabled =
                    el.disabled ||
                    el.getAttribute('aria-disabled') === 'true' ||
                    /\b(disabled|is-disabled)\b/.test((el.className || "").toString());

                const container = getQuestionContainer(el);
                const containerText = container ? (container.innerText || "").replace(/\s+/g, ' ').trim() : "";
                const ctx = containerText.length > 25 ? ` [Context: ${containerText.slice(0, 180)}...]` : "";

                let matchTag = "";
                const isMatchingWidget = containerText.includes("Categories:") && containerText.includes("Options:");
                if (isMatchingWidget && el.tagName === 'BUTTON' && text !== 'Submit') {
                    const isCategoryBtn = /\s+[A-Z]$/.test(text);
                    if (isCategoryBtn) {
                        matchTag = isChecked ? " [ACTIVE_CATEGORY]" : " [CATEGORY]";
                    } else {
                        const assigned = text.match(/^([A-Z])\s+(.+)$/);
                        if (assigned) {
                            matchTag = ` [MATCHED_TO: ${assigned[1]}]`;
                        } else {
                            matchTag = " [UNMATCHED_OPTION]";
                        }
                    }
                }

                let state = "";
                if (!matchTag) {
                    if (isChecked) {
                        state += " [SELECTED]";
                    } else if (isCheckable) {
                        state += " [UNCHECKED]";
                    }
                } else {
                    state += matchTag;
                }
                if (isDisabled) {
                    state += " [DISABLED]";
                }

                el.setAttribute('data-agent-id', id);
                items.push(`[${id}] <${el.tagName.toLowerCase()}> "${text.slice(0, 200)}"${state}${ctx}`);
                id++;
            }
        }
    }

    walk(document);
    return {
        text: visibleTextParts.join('\n').slice(0, 8500),
        elements: items
    };
}
"""


def is_final_submission_page(page_text: str, elements: list[str]) -> bool:
    lower_text = page_text.lower()
    final_phrases = (
        "submit assessment",
        "submit all answers",
        "once you submit",
        "i understand that",
        "acknowledge that",
        "ready to submit",
        "final submission",
        "end of assessment",
    )
    if any(phrase in lower_text for phrase in final_phrases):
        return True

    has_submit = any('"submit"' in el.lower() or '"finish"' in el.lower() for el in elements)
    has_next = any('"scroll question strip right"' in el.lower() or '"next"' in el.lower() for el in elements)
    has_cli = any('"show me"' in el.lower() or '"show all"' in el.lower() for el in elements)
    has_matching = "categories:" in lower_text and "options:" in lower_text
    checkable_count = sum(1 for el in elements if "[UNCHECKED]" in el or "[SELECTED]" in el)

    return has_submit and not has_next and not has_cli and not has_matching and checkable_count <= 1


def build_prompt(page_text: str, elements: list[str], history: list[str]) -> str:
    history_text = "\n".join(history[-12:]) if history else "None yet."
    return f"""
You are an expert CCNA networking and browser automation agent solving a Cisco NetAcad quiz.
Goal: Solve all questions in the Cisco NetAcad quiz accurately and advance until the final submission screen.

Recent Actions Already Taken:
{history_text}

Active Slide Text:
{page_text}

Interactable Elements in Current View:
{chr(10).join(elements[:100])}

Strict Rules:
1. MULTIPLE-CHOICE / TRUE-FALSE QUESTIONS:
   - Check required choice count (e.g., "Choose two", "Choose three") and which options are ALREADY [SELECTED] vs [UNCHECKED].
   - NEVER put an already [SELECTED] option in `answer_ids`.
   - Put all remaining [UNCHECKED] correct answer ID(s) in `answer_ids` AND the "Submit" button ID in `submit_id`. Leave `next_id` null and `done` false.

2. MATCHING QUESTIONS ([CATEGORY], [UNMATCHED_OPTION], [MATCHED_TO: X]):
   - CRITICAL CLICK ORDER: NetAcad requires clicking the **[CATEGORY] button FIRST** and the **[OPTION] button SECOND**: `[Category_ID, Option_ID]`.
   - NEVER click an Option button by itself to "unmatch" it. To fix a wrong `[MATCHED_TO: X]` option OR match an `[UNMATCHED_OPTION]`, click `[Correct_Category_ID, Option_ID]` to assign/reassign it directly.
   - Pair up to 2 options per turn in `answer_ids` (e.g. `[Category_ID_1, Option_ID_1, Category_ID_2, Option_ID_2]`) and leave `submit_id: null` until the next scan confirms the assignments.
   - Once EVERY option has the right `[MATCHED_TO: X]` letter and "Submit" is NOT [DISABLED], leave `answer_ids: []` and put the "Submit" button ID in `submit_id`.

3. SUBMITTED QUESTION:
   - If feedback ("Correct", "Incorrect") is shown or "Submit" is [DISABLED]/gone after submission, leave `answer_ids` empty and put "Scroll Question strip right" or "Next" in `next_id`.

4. FINAL SUBMISSION PAGE:
   - If you reach the final confirmation page (with a confirmation checkbox and final Submit button, and no question options), DO NOT click anything—set `done` to true and leave `answer_ids`, `submit_id`, and `next_id` empty.
"""


def find_chrome_executable() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        str(Path(os.environ.get("LOCALAPPDATA", "")) / r"Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def is_port_9222_open() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 9222), timeout=0.4):
            return True
    except OSError:
        return False


class PundAIApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")

        self.title(APP_TITLE)
        self.geometry("780x730")
        self.minsize(700, 620)
        self.configure(fg_color=BG_DARK)

        self.stop_event = threading.Event()
        self.step_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.cached_model: str | None = None
        self.key_visible = False
        self.guide_visible = True
        self.guide_modal: ctk.CTkToplevel | None = None

        self._build_ui()
        self._load_config()

        icon_file = resource_path("pund_ai.ico")
        if os.path.exists(icon_file):
            self.after(250, lambda: self.iconbitmap(icon_file))

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # --- Header ---
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 10))
        header.grid_columnconfigure(0, weight=1)

        title_row = ctk.CTkFrame(header, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_row,
            text="pund.AI",
            font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"),
            text_color=EMERALD,
        ).pack(side="left")

        ctk.CTkLabel(
            title_row,
            text="  for NetAcad",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(side="left")

        ctk.CTkLabel(
            header,
            text=APP_SUBTITLE,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_MUTED,
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.status_badge = ctk.CTkLabel(
            header,
            text="● IDLE",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=TEXT_MUTED,
            fg_color=CARD_BG,
            corner_radius=8,
            padx=12,
            pady=5,
        )
        self.status_badge.grid(row=0, column=1, rowspan=2, sticky="e")

        # --- Card 1: Gemini API Key + Built-In Guide ---
        key_card = ctk.CTkFrame(self, fg_color=CARD_BG, border_width=1, border_color=BORDER_COLOR, corner_radius=12)
        key_card.grid(row=1, column=0, sticky="ew", padx=22, pady=6)
        key_card.grid_columnconfigure(0, weight=1)

        key_top = ctk.CTkFrame(key_card, fg_color="transparent")
        key_top.grid(row=0, column=0, columnspan=3, sticky="ew", padx=14, pady=(10, 4))
        key_top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            key_top,
            text="Gemini API Key (Free — Saved locally on your PC)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")

        top_links = ctk.CTkFrame(key_top, fg_color="transparent")
        top_links.grid(row=0, column=1, sticky="e")

        self.toggle_guide_btn = ctk.CTkButton(
            top_links,
            text="Hide Guide",
            width=82,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=TEXT_MUTED,
            command=self._toggle_inline_guide,
        )
        self.toggle_guide_btn.pack(side="left", padx=(0, 6))

        how_to_btn = ctk.CTkButton(
            top_links,
            text="How to Get Key?",
            width=112,
            height=24,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=EMERALD,
            command=self._open_api_guide_modal,
        )
        how_to_btn.pack(side="left", padx=(0, 6))

        get_key_btn = ctk.CTkButton(
            top_links,
            text="Open AI Studio ↗",
            width=116,
            height=24,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#052E16",
            command=lambda: webbrowser.open(AI_STUDIO_KEY_URL),
        )
        get_key_btn.pack(side="left")

        self.api_key_entry = ctk.CTkEntry(
            key_card,
            placeholder_text="Paste your AIzaSy... Gemini API key here",
            show="•",
            height=36,
            fg_color=BG_DARK,
            border_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY,
        )
        self.api_key_entry.grid(row=1, column=0, sticky="ew", padx=(14, 6), pady=(2, 10))

        self.toggle_key_btn = ctk.CTkButton(
            key_card,
            text="Show",
            width=64,
            height=36,
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=TEXT_PRIMARY,
            command=self._toggle_key_visibility,
        )
        self.toggle_key_btn.grid(row=1, column=1, padx=4, pady=(2, 10))

        self.save_key_btn = ctk.CTkButton(
            key_card,
            text="Save Key",
            width=84,
            height=36,
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#052E16",
            font=ctk.CTkFont(weight="bold"),
            command=self._save_config,
        )
        self.save_key_btn.grid(row=1, column=2, padx=(4, 14), pady=(2, 10))

        # Inline 4-Step Guide Banner (Shown automatically when no key is saved yet)
        self.guide_frame = ctk.CTkFrame(
            key_card,
            fg_color=GUIDE_BG,
            border_width=1,
            border_color="#065F46",
            corner_radius=8,
        )
        self.guide_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))
        self.guide_frame.grid_columnconfigure(0, weight=1)

        guide_text = (
            "Quick Setup — How to get your FREE Gemini API Key (1 minute, no credit card):\n"
            "  1. Click 'Open AI Studio ↗' above and sign in with a personal @gmail.com account.\n"
            "  2. Accept the terms, click 'Create API key', and select 'Create API key in a new project'.\n"
            "  3. Copy the key starting with AIza..., paste it into the box above, and click 'Save Key'."
        )
        ctk.CTkLabel(
            self.guide_frame,
            text=guide_text,
            justify="left",
            anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#D1FAE5",
        ).grid(row=0, column=0, sticky="w", padx=12, pady=8)

        # --- Card 2: Browser & Execution Controls ---
        ctrl_card = ctk.CTkFrame(self, fg_color=CARD_BG, border_width=1, border_color=BORDER_COLOR, corner_radius=12)
        ctrl_card.grid(row=2, column=0, sticky="ew", padx=22, pady=6)
        ctrl_card.grid_columnconfigure((0, 1, 2), weight=1)

        self.chrome_btn = ctk.CTkButton(
            ctrl_card,
            text="1. Open NetAcad Chrome",
            height=40,
            fg_color="#1E293B",
            hover_color="#334155",
            border_width=1,
            border_color=EMERALD,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.launch_debug_chrome,
        )
        self.chrome_btn.grid(row=0, column=0, sticky="ew", padx=(14, 6), pady=(14, 8))

        self.start_btn = ctk.CTkButton(
            ctrl_card,
            text="2. Start Daemon",
            height=40,
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#052E16",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.start_agent,
        )
        self.start_btn.grid(row=0, column=1, sticky="ew", padx=6, pady=(14, 8))

        self.stop_btn = ctk.CTkButton(
            ctrl_card,
            text="Stop",
            height=40,
            fg_color="#1E293B",
            hover_color=DANGER_HOVER,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(size=13, weight="bold"),
            state="disabled",
            command=self.stop_agent,
        )
        self.stop_btn.grid(row=0, column=2, sticky="ew", padx=(6, 14), pady=(14, 8))

        options_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        options_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(2, 12))
        options_row.grid_columnconfigure(1, weight=1)

        self.auto_mode_var = ctk.BooleanVar(value=True)
        self.auto_switch = ctk.CTkSwitch(
            options_row,
            text="Auto-Click Mode (Off = Confirm each step)",
            variable=self.auto_mode_var,
            progress_color=EMERALD,
            button_color=TEXT_PRIMARY,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(size=12),
        )
        self.auto_switch.grid(row=0, column=0, sticky="w")

        self.confirm_step_btn = ctk.CTkButton(
            options_row,
            text="Confirm & Click Next Step →",
            height=30,
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#052E16",
            font=ctk.CTkFont(size=12, weight="bold"),
            state="disabled",
            command=self._confirm_step,
        )
        self.confirm_step_btn.grid(row=0, column=2, sticky="e")

        # --- Card 3: Live Neural Activity Console ---
        log_card = ctk.CTkFrame(self, fg_color=CARD_BG, border_width=1, border_color=BORDER_COLOR, corner_radius=12)
        log_card.grid(row=3, column=0, sticky="nsew", padx=22, pady=(6, 18))
        log_card.grid_columnconfigure(0, weight=1)
        log_card.grid_rowconfigure(1, weight=1)

        log_header = ctk.CTkFrame(log_card, fg_color="transparent")
        log_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 4))
        log_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            log_header,
            text="Neural Daemon Activity Log",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            log_header,
            text="Clear",
            width=55,
            height=24,
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(size=11),
            command=self._clear_log,
        ).grid(row=0, column=1, sticky="e")

        self.log_box = ctk.CTkTextbox(
            log_card,
            fg_color=BG_DARK,
            border_width=1,
            border_color=BORDER_COLOR,
            text_color="#CBD5E1",
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="word",
        )
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=14, pady=(2, 14))
        self.log_box.configure(state="disabled")

        self.log("Welcome to pund.AI for NetAcad.")
        self.log("Step 1: Get your free Gemini API key (see guide above) and click 'Save Key'.")
        self.log("Step 2: Click 'Open NetAcad Chrome', log in to NetAcad, and open your quiz in the FIRST tab.")
        self.log("Step 3: Click 'Start Daemon'.\n")

        # Subtle developer credit footer
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, sticky="ew", padx=22, pady=(0, 10))
        ctk.CTkLabel(
            footer,
            text="pund.AI v1.0 • Built by White_devil",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED,
        ).pack(side="left")

        ctk.CTkButton(
            footer,
            text="Copy Log for Support",
            width=125,
            height=22,
            fg_color="transparent",
            hover_color="#1E293B",
            text_color=EMERALD,
            font=ctk.CTkFont(size=11),
            command=lambda: (self.clipboard_clear(), self.clipboard_append(self.log_box.get("1.0", "end")), self.log("[Info] Log copied to clipboard.")),
        ).pack(side="right")

    # --- API Guide Modal & Banner Controls ---
    def _set_inline_guide(self, visible: bool):
        self.guide_visible = visible
        if visible:
            self.guide_frame.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))
            self.toggle_guide_btn.configure(text="Hide Guide")
        else:
            self.guide_frame.grid_remove()
            self.toggle_guide_btn.configure(text="Show Guide")

    def _toggle_inline_guide(self):
        self._set_inline_guide(not self.guide_visible)

    def _open_api_guide_modal(self):
        if self.guide_modal is not None and self.guide_modal.winfo_exists():
            self.guide_modal.focus()
            return

        modal = ctk.CTkToplevel(self)
        modal.title("How to Get a Free Gemini API Key")
        modal.geometry("540x430")
        modal.resizable(False, False)
        modal.configure(fg_color=BG_DARK)
        modal.transient(self)
        modal.grab_set()
        self.guide_modal = modal

        container = ctk.CTkFrame(modal, fg_color=CARD_BG, border_width=1, border_color=BORDER_COLOR, corner_radius=12)
        container.pack(fill="both", expand=True, padx=18, pady=18)

        ctk.CTkLabel(
            container,
            text="Get Your Free Gemini API Key",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=EMERALD,
        ).pack(anchor="w", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            container,
            text="100% Free Tier • No credit card or billing setup required",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", padx=18, pady=(0, 12))

        steps = [
            ("Step 1 — Open Google AI Studio", "Click the green button below to open aistudio.google.com/apikey and sign in with a personal @gmail.com account."),
            ("Step 2 — Accept Terms", "If it is your first visit, tick the Terms of Service checkbox and click Continue."),
            ("Step 3 — Create API Key", "Click 'Create API key' (top-right or left menu) and select 'Create API key in a new project'."),
            ("Step 4 — Copy & Save", "Copy the key starting with 'AIza...', paste it into pund.AI for NetAcad, and click 'Save Key'."),
            ("Tip — Avoid School/Work Accounts", "University or organization Google accounts often block Google Cloud project creation. Use a normal Gmail account."),
        ]

        for heading, body in steps:
            step_box = ctk.CTkFrame(container, fg_color=BG_DARK, corner_radius=8)
            step_box.pack(fill="x", padx=18, pady=4)
            ctk.CTkLabel(
                step_box,
                text=heading,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=TEXT_PRIMARY,
            ).pack(anchor="w", padx=10, pady=(6, 1))
            ctk.CTkLabel(
                step_box,
                text=body,
                justify="left",
                wraplength=460,
                font=ctk.CTkFont(size=12),
                text_color=TEXT_MUTED,
            ).pack(anchor="w", padx=10, pady=(0, 6))

        btn_row = ctk.CTkFrame(container, fg_color="transparent")
        btn_row.pack(fill="x", padx=18, pady=(12, 14))

        ctk.CTkButton(
            btn_row,
            text="Open Google AI Studio ↗",
            height=36,
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#052E16",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=lambda: webbrowser.open(AI_STUDIO_KEY_URL),
        ).pack(side="left", expand=True, fill="x", padx=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Close",
            width=90,
            height=36,
            fg_color="#1E293B",
            hover_color="#334155",
            text_color=TEXT_PRIMARY,
            command=modal.destroy,
        ).pack(side="right")

    # --- Config Persistence ---
    def _load_config(self):
        try:
            if CONFIG_FILE.exists():
                data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                saved_key = data.get("gemini_api_key", "")
                if saved_key:
                    self.api_key_entry.insert(0, saved_key)
                    self._set_inline_guide(False)
                    self.log(f"[Config] Loaded saved API key from {CONFIG_FILE}")
        except Exception as e:
            self.log(f"[Config] Could not load saved config: {e}")

    def _save_config(self):
        api_key = self.api_key_entry.get().strip()
        if not api_key:
            self.log("[Warning] Please paste a Gemini API key before saving.")
            return
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(json.dumps({"gemini_api_key": api_key}, indent=2), encoding="utf-8")
            self._set_inline_guide(False)
            self.log("[Config] Gemini API key saved locally.")
        except Exception as e:
            self.log(f"[Error] Failed to save API key: {e}")

    def _toggle_key_visibility(self):
        self.key_visible = not self.key_visible
        self.api_key_entry.configure(show="" if self.key_visible else "•")
        self.toggle_key_btn.configure(text="Hide" if self.key_visible else "Show")

    # --- Thread-Safe UI Helpers ---
    def log(self, message: str):
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", message + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.after(0, _append)

    def _clear_log(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def set_status(self, text: str, color: str):
        self.after(0, lambda: self.status_badge.configure(text=text, text_color=color))

    def set_running_state(self, running: bool):
        def _update():
            if running:
                self.start_btn.configure(state="disabled")
                self.stop_btn.configure(state="normal", fg_color=DANGER, text_color="#FFFFFF")
                self.set_status("● RUNNING", EMERALD)
            else:
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled", fg_color="#1E293B", text_color=TEXT_MUTED)
                self.confirm_step_btn.configure(state="disabled")
                self.set_status("● IDLE", TEXT_MUTED)

        self.after(0, _update)

    def _confirm_step(self):
        self.confirm_step_btn.configure(state="disabled")
        self.step_event.set()

    # --- Browser Launcher ---
    def launch_debug_chrome(self):
        if is_port_9222_open():
            self.log("[Browser] NetAcad debug Chrome is already open on port 9222.")
            return

        chrome_path = find_chrome_executable()
        if not chrome_path:
            self.log("[Error] Google Chrome was not found in standard Windows folders.")
            return

        try:
            CHROME_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            subprocess.Popen([
                chrome_path,
                "--remote-debugging-port=9222",
                f"--user-data-dir={CHROME_PROFILE_DIR}",
            ])
            self.log("[Browser] Launched Chrome on port 9222.")
            self.log("[Browser] Log in to Cisco NetAcad and keep your quiz in the FIRST (leftmost) tab.")
        except Exception as e:
            self.log(f"[Error] Failed to launch Chrome: {e}")

    # --- Agent Lifecycle ---
    def start_agent(self):
        api_key = self.api_key_entry.get().strip()
        if not api_key:
            self.log("[Error] Please enter your Gemini API key first (click 'How to Get Key?' above).")
            return

        self._save_config()

        if not is_port_9222_open():
            self.log("[Error] Debug Chrome is not running yet. Click '1. Open NetAcad Chrome' first.")
            return

        if self.worker_thread and self.worker_thread.is_alive():
            return

        self.stop_event.clear()
        self.step_event.clear()
        self.set_running_state(True)

        self.worker_thread = threading.Thread(target=self._run_daemon_loop, args=(api_key,), daemon=True)
        self.worker_thread.start()

    def stop_agent(self):
        self.stop_event.set()
        self.step_event.set()
        self.log("[Daemon] Stop requested—halting after current operation...")

    def _decide_batch(self, client: genai.Client, page_text: str, elements: list[str], history: list[str]) -> tuple[QuizDecision, str]:
        prompt = build_prompt(page_text, elements, history)

        candidates: list[str] = []
        if self.cached_model:
            candidates.append(self.cached_model)
        for m in CLOUD_MODELS:
            if m not in candidates:
                candidates.append(m)

        for model_name in candidates:
            if self.stop_event.is_set():
                raise InterruptedError("Stopped by user.")
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QuizDecision,
                        temperature=0.0,
                    ),
                )
                self.cached_model = model_name
                return QuizDecision.model_validate_json(response.text), model_name
            except (ServerError, ClientError) as e:
                code = getattr(e, "code", None)
                if code == 400 and "API_KEY_INVALID" in str(e):
                    raise ValueError("Invalid Gemini API key. Click 'How to Get Key?' to verify your key.") from e
                if code in (404, 429, 503):
                    if self.cached_model == model_name:
                        self.cached_model = None
                    self.log(f"  -> {model_name} busy/quota-limited (HTTP {code}), rotating...")
                    continue
                raise

        raise RuntimeError("All free-tier Gemini models hit their daily/minute quota limit. Try again later or after 4:00 PM MYT.")

    def _click_element(self, frame, eid: int, elements: list[str], history: list[str], wait_enabled: bool = False) -> bool:
        clicked_label = next((e for e in elements if e.startswith(f"[{eid}]")), f"[{eid}]")
        locator = frame.locator(f'[data-agent-id="{eid}"]').first

        if wait_enabled:
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if self.stop_event.is_set():
                    return False
                try:
                    if locator.is_enabled(timeout=300):
                        break
                except Exception:
                    pass
                time.sleep(0.15)
            try:
                if not locator.is_enabled(timeout=300):
                    self.log(f"  Skipped -> {clicked_label} (still disabled)")
                    return False
            except Exception:
                pass

        try:
            locator.scroll_into_view_if_needed(timeout=2500)
            locator.click(timeout=2500)
            self.log(f"  Clicked -> {clicked_label}")
            history.append(f"Clicked {clicked_label}")
            return True
        except Exception:
            try:
                locator.click(force=True, timeout=2000)
                self.log(f"  Force-clicked -> {clicked_label}")
                history.append(f"Clicked {clicked_label}")
                return True
            except Exception as e:
                self.log(f"  Click failed on [{eid}]: {e}")
                history.append(f"FAILED to click {clicked_label}")
                return False

    def _run_daemon_loop(self, api_key: str):
        client = genai.Client(api_key=api_key)
        history: list[str] = []
        empty_retries = 0
        last_answer_ids: list[int] | None = None

        try:
            with sync_playwright() as p:
                browser = p.chromium.connect_over_cdp("http://localhost:9222")
                if not browser.contexts or not browser.contexts[0].pages:
                    self.log("[Error] No open browser tab found. Open NetAcad in Chrome first.")
                    return

                page = browser.contexts[0].pages[0]
                self.log(f"\n[Connected] Active Tab: {page.title()}\n")

                for turn in range(1, MAX_TURNS + 1):
                    if self.stop_event.is_set():
                        self.log("[Daemon] Stopped by user.")
                        return

                    best_frame = page.main_frame
                    best_data = {"text": "", "elements": []}
                    best_score = -1

                    for frame in page.frames:
                        try:
                            data = frame.evaluate(SCAN_DOM_JS)
                            iframe_bonus = 500 if frame != page.main_frame else 0
                            score = iframe_bonus + len(data["elements"]) * 10 + len(data["text"])
                            if len(data["elements"]) > 0 and score > best_score:
                                best_score = score
                                best_data = data
                                best_frame = frame
                        except Exception:
                            continue

                    self.log(f"--- Turn {turn}/{MAX_TURNS}: Scanned {len(best_data['elements'])} elements ---")

                    if is_final_submission_page(best_data["text"], best_data["elements"]):
                        self.log("\n[STOPPED SAFELY] Reached the final submission page!")
                        self.log("Please tick the confirmation box and click Submit manually in Chrome.")
                        return

                    decision, used_model = self._decide_batch(client, best_data["text"], best_data["elements"], history)
                    self.log(f"Reasoning ({used_model}): {decision.reasoning}")
                    self.log(f"Plan -> Answers: {decision.answer_ids} | Submit: {decision.submit_id} | Next: {decision.next_id} | Done: {decision.done}")

                    checkable_count = sum(1 for e in best_data["elements"] if "[UNCHECKED]" in e or "[SELECTED]" in e)
                    has_active_submit = any('"Submit"' in e and '[DISABLED]' not in e for e in best_data["elements"])
                    if decision.done and has_active_submit and checkable_count >= 2:
                        self.log("  -> Guardrail: Active 'Submit' button is still on screen; retrying turn...")
                        history.append("SYSTEM: Quiz is NOT finished—active Submit button and unanswered options remain on screen.")
                        continue

                    if decision.done:
                        self.log("\n[COMPLETE] Quiz finished!")
                        return

                    if decision.answer_ids and decision.answer_ids == last_answer_ids:
                        self.log("  -> Guardrail: Repeated identical answer_ids; nudging model to adjust...")
                        history.append(f"SYSTEM: Clicking {decision.answer_ids} alone did not change state. Re-check selection or use [Category_ID, Option_ID] pairs.")
                        last_answer_ids = None
                        continue

                    if not decision.answer_ids and not decision.submit_id and not decision.next_id:
                        empty_retries += 1
                        if empty_retries <= 2:
                            self.log("  -> Model returned no actions with done=False; nudging...")
                            history.append("SYSTEM: You returned empty IDs while done=False. Output the exact element IDs to click next.")
                            continue
                        self.log("\n[Stopped] No further actions returned.")
                        return

                    empty_retries = 0
                    last_answer_ids = list(decision.answer_ids) if decision.answer_ids else None

                    if not self.auto_mode_var.get():
                        self.log("  [Step Mode] Waiting for you to click 'Confirm & Click Next Step →'...")
                        self.step_event.clear()
                        self.after(0, lambda: self.confirm_step_btn.configure(state="normal"))
                        self.step_event.wait()
                        if self.stop_event.is_set():
                            self.log("[Daemon] Stopped by user.")
                            return

                    for eid in decision.answer_ids:
                        if self.stop_event.is_set():
                            return
                        self._click_element(best_frame, eid, best_data["elements"], history)
                        time.sleep(0.45)

                    if decision.submit_id is not None and not self.stop_event.is_set():
                        time.sleep(0.35)
                        self._click_element(best_frame, decision.submit_id, best_data["elements"], history, wait_enabled=True)

                    if decision.next_id is not None and not self.stop_event.is_set():
                        self._click_element(best_frame, decision.next_id, best_data["elements"], history)

                    page.wait_for_timeout(1200)

                self.log(f"\n[Stopped] Reached maximum {MAX_TURNS} turns.")
        except InterruptedError:
            self.log("[Daemon] Stopped.")
        except Exception as e:
            self.log(f"\n[Error] {e}")
        finally:
            self.set_running_state(False)


if __name__ == "__main__":
    app = PundAIApp()
    app.mainloop()
