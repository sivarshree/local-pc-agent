import ctypes
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError
from pydantic import BaseModel
import mss
from PIL import Image
import pyautogui

# Match actual screen pixels on Windows (prevents 125%/150% scaling offset)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

load_dotenv()
client = genai.Client()

# Preferred models in priority order; script will also auto-discover others if needed
PREFERRED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.8-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-pro",
]

# Slam your mouse into the top-left corner of the screen to abort instantly
pyautogui.FAILSAFE = True


class VisionAction(BaseModel):
    reasoning: str
    action: Literal["click", "double_click", "type", "press", "scroll", "done"]
    x: int = 0          # 0 to 1000 (left to right)
    y: int = 0          # 0 to 1000 (top to bottom)
    text: str = ""      # Text to type, key to press (e.g. "enter", "win"), or "up"/"down" for scroll


def get_candidate_models() -> list[str]:
    """Builds a list of preferred models plus any available Gemini models on your API key."""
    candidates = list(PREFERRED_MODELS)
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            if (
                "gemini" in name
                and not any(bad in name for bad in ("embedding", "imagen", "veo", "tts", "audio", "aqa"))
                and name not in candidates
            ):
                candidates.append(name)
    except Exception:
        pass
    return candidates


def capture_screen() -> Image.Image:
    """Captures the primary monitor and scales it down for fast API upload."""
    with mss.MSS() as sct:
        monitor = sct.monitors[1]  # 1 = primary monitor
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        img.thumbnail((1280, 1280))  # Keeps aspect ratio; 0-1000 grid stays accurate
        return img


def decide_action(screenshot: Image.Image, goal: str, history: list[str]) -> tuple[VisionAction, str]:
    history_text = "\n".join(history[-5:]) if history else "None yet."
    prompt = f"""
You are a PC vision automation agent controlling a Windows computer via mouse and keyboard.
Goal: {goal}

Recent Actions Taken:
{history_text}

Look at the screenshot and decide the single next action to move toward the goal.
- For "click" or "double_click", return the exact center (x, y) of the target button/field on a 0-1000 scale (x: 0=left, 1000=right; y: 0=top, 1000=bottom).
- For "type", put the string to type in `text`.
- For "press", put a single key name in `text` (e.g., "enter", "esc", "tab", "win").
- For "scroll", put "down" or "up" in `text`.
- If the goal is completely finished, return action "done".
"""
    last_error = None
    for model_name in get_candidate_models():
        try:
            print(f"Thinking ({model_name})...")
            response = client.models.generate_content(
                model=model_name,
                contents=[prompt, screenshot],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VisionAction,
                    temperature=0.1,
                ),
            )
            return VisionAction.model_validate_json(response.text), model_name
        except (ServerError, ClientError) as e:
            code = getattr(e, "code", None)
            if code in (404, 429, 503):
                print(f"  -> {model_name} unavailable (HTTP {code}), trying next model...")
                last_error = e
                continue
            raise

    raise RuntimeError(f"All Gemini models are currently busy or unavailable. Last error: {last_error}")


def execute_action(decision: VisionAction):
    screen_w, screen_h = pyautogui.size()
    px = int((decision.x / 1000) * screen_w)
    py = int((decision.y / 1000) * screen_h)

    if decision.action == "click":
        pyautogui.moveTo(px, py, duration=0.4)
        pyautogui.click()
    elif decision.action == "double_click":
        pyautogui.moveTo(px, py, duration=0.4)
        pyautogui.doubleClick()
    elif decision.action == "type":
        pyautogui.write(decision.text, interval=0.04)
    elif decision.action == "press":
        pyautogui.press(decision.text)
    elif decision.action == "scroll":
        amount = -500 if decision.text.lower() == "down" else 500
        pyautogui.scroll(amount)


def run_vision_agent():
    goal = input("What should the PC agent do? (e.g. 'Open Notepad and type hello'): ")
    history = []

    print("\nStarting in 3 seconds... switch to the window you want it to see!")
    time.sleep(3)

    while True:
        print("\nCapturing screen...")
        img = capture_screen()

        decision, used_model = decide_action(img, goal, history)

        print(f"\nAI Decision ({used_model}): {decision.action} | pos=({decision.x}, {decision.y}) | text='{decision.text}'")
        print(f"Reasoning:   {decision.reasoning}")

        if decision.action == "done":
            print("\nAgent finished!")
            break

        confirm = input("\nPress [Enter] to execute, or 'q' to quit: ").strip().lower()
        if confirm == "q":
            break

        print("Executing in 2 seconds (switch back to target window if needed)...")
        time.sleep(2)
        execute_action(decision)
        history.append(f"{decision.action} at ({decision.x}, {decision.y}) text='{decision.text}'")
        time.sleep(1)


if __name__ == "__main__":
    run_vision_agent()