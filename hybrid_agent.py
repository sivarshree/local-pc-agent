import base64
import ctypes
import io
import subprocess
import time
from typing import Literal

import mss
import ollama
import pyautogui
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from PIL import Image, ImageDraw
from pydantic import BaseModel

# Match true 1:1 screen pixels on Windows (prevents 125%/150% scaling offset)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

load_dotenv()
cloud_client = genai.Client()

LOCAL_VISION_MODEL = "qwen3-vl:4b"
CLOUD_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.8-pro",
]
MAX_TURNS = 10

# Emergency stop: slam your mouse into the top-left corner of the screen
pyautogui.FAILSAFE = True

cached_cloud_model: str | None = None


class ActionStep(BaseModel):
    action: Literal["open_app", "click", "double_click", "type", "press", "scroll", "wait"]
    target_element: str = ""  # Visual description of UI target when clicking
    x: int = 0                # 0 to 1000 grid X
    y: int = 0                # 0 to 1000 grid Y
    text: str = ""            # App name, text to type, key/hotkey, "up"/"down", or wait seconds


class AgentBatchPlan(BaseModel):
    reasoning: str            # Brief 1-2 sentence explanation
    done: bool = False        # Set True ONLY when the goal is already visibly completed on screen
    steps: list[ActionStep]   # 1 to 5 sequential steps to execute before the next screenshot


class PointTarget(BaseModel):
    x: int                    # 0 to 1000 grid X
    y: int                    # 0 to 1000 grid Y


def capture_screen_with_grid() -> Image.Image:
    """Captures primary monitor, scales down for speed, and draws a 0-1000 ruler grid."""
    with mss.MSS() as sct:
        monitor = sct.monitors[0]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        img.thumbnail((1024, 1024))

    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Draw subtle lines every 100 units on the 0-1000 normalized scale
    for step in range(100, 1000, 100):
        gx = int((step / 1000) * w)
        gy = int((step / 1000) * h)
        draw.line([(gx, 0), (gx, h)], fill=(0, 200, 255, 65), width=1)
        draw.line([(0, gy), (w, gy)], fill=(0, 200, 255, 65), width=1)
        draw.text((gx + 3, 4), str(step), fill=(0, 220, 255, 190))
        draw.text((4, gy + 2), str(step), fill=(0, 220, 255, 190))

    combined = Image.alpha_composite(img.convert("RGBA"), overlay)
    return combined.convert("RGB")


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def is_heavy_task(goal: str) -> bool:
    """Routes quiz/reasoning goals to Gemini and local UI tasks to Ollama."""
    lower = goal.lower().strip()
    if lower.startswith(("cloud:", "q:", "ask:")):
        return True
    heavy_keywords = (
        "question", "quiz", "answer", "solve", "ccna", "networking",
        "ospf", "exam", "test", "submit", "explain", "analyze", "calculate"
    )
    return any(word in lower for word in heavy_keywords)


def local_plan_batch(screenshot: Image.Image, goal: str, history: list[str]) -> AgentBatchPlan:
    """Uses local Ollama vision to plan a multi-step batch of Windows UI actions."""
    history_text = "\n".join(history[-6:]) if history else "None yet."
    prompt = f"""
You are a fast local Windows desktop agent.
Goal: {goal}

Recent Actions Already Executed:
{history_text}

The screenshot has a cyan 0-1000 coordinate grid overlay.
Return a short batch of 1 to 4 sequential steps to achieve the goal:
- Use "open_app" with text="notepad" (or "calc", "chrome", etc.) to launch apps directly instead of clicking Start.
- Add "wait" with text="1.2" right after "open_app" so the window finishes opening before typing.
- Use "click" or "double_click" with exact grid coordinates (x, y) read from the cyan ruler lines.
- Use "type" with text="..." to type characters, or "press" with text="enter" (or "ctrl+a", "tab").
- Set done=True and steps=[] ONLY if the screenshot already shows the goal completed.
Keep `reasoning` under 20 words.
"""
    response = ollama.chat(
        model=LOCAL_VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_to_base64(screenshot)],
        }],
        format=AgentBatchPlan.model_json_schema(),
        options={"temperature": 0.1},
    )
    return AgentBatchPlan.model_validate_json(response["message"]["content"])


def local_locate_target(screenshot: Image.Image, target_desc: str) -> tuple[int, int]:
    """Uses local Ollama vision to pinpoint exact (x, y) grid coordinates for a target described by Gemini."""
    prompt = f"""
Look at the cyan 0-1000 coordinate grid on this screenshot.
Find the exact center (x, y) of: {target_desc}
Return only x (0-1000) and y (0-1000).
"""
    response = ollama.chat(
        model=LOCAL_VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_to_base64(screenshot)],
        }],
        format=PointTarget.model_json_schema(),
        options={"temperature": 0.0},
    )
    pt = PointTarget.model_validate_json(response["message"]["content"])
    return pt.x, pt.y


def cloud_solve_batch(screenshot: Image.Image, goal: str, history: list[str]) -> tuple[AgentBatchPlan, str]:
    """Uses Gemini to solve questions/heavy tasks and emit a batch of steps for local hands."""
    global cached_cloud_model
    history_text = "\n".join(history[-6:]) if history else "None yet."
    prompt = f"""
You are an expert technical & CCNA reasoning brain guiding a local mouse/keyboard agent.
Goal: {goal}

Recent Actions Already Executed:
{history_text}

Analyze the screenshot (with its cyan 0-1000 coordinate grid) carefully:
1. Solve any question or task on screen in `reasoning`.
2. Return 1 to 4 sequential steps in `steps` (e.g., click the correct answer option(s), then click Submit).
3. For every "click" or "double_click", fill in BOTH `target_element` (clear visual label text) AND grid coordinates (`x`, `y`).
4. Set done=True and steps=[] when the answer is submitted or the task is complete.
"""
    if cached_cloud_model:
        candidates = [cached_cloud_model]
    else:
        candidates = list(CLOUD_MODELS)
        try:
            for m in cloud_client.models.list():
                name = (m.name or "").replace("models/", "")
                if "gemini" in name and not any(x in name for x in ("embedding", "imagen", "veo", "tts", "audio")) and name not in candidates:
                    candidates.append(name)
        except Exception:
            pass

    last_err = None
    for model_name in candidates:
        try:
            response = cloud_client.models.generate_content(
                model=model_name,
                contents=[prompt, screenshot],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=AgentBatchPlan,
                    temperature=0.1,
                ),
            )
            cached_cloud_model = model_name
            return AgentBatchPlan.model_validate_json(response.text), model_name
        except (ServerError, ClientError) as e:
            if getattr(e, "code", None) in (404, 429, 503):
                print(f"  -> {model_name} unavailable (HTTP {e.code}), trying next...")
                last_err = e
                continue
            raise

    raise RuntimeError(f"All cloud models unavailable. Last error: {last_err}")


def execute_step(step: ActionStep):
    screen_w, screen_h = pyautogui.size()
    px = int((step.x / 1000) * screen_w)
    py = int((step.y / 1000) * screen_h)

    if step.action == "open_app" and step.text:
        subprocess.Popen(["cmd", "/c", "start", "", step.text], shell=False)
    elif step.action == "click":
        pyautogui.moveTo(px, py, duration=0.3)
        pyautogui.click()
    elif step.action == "double_click":
        pyautogui.moveTo(px, py, duration=0.3)
        pyautogui.doubleClick()
    elif step.action == "type":
        pyautogui.write(step.text, interval=0.025)
    elif step.action == "press":
        if "+" in step.text:
            keys = [k.strip().lower() for k in step.text.split("+")]
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press(step.text.lower())
    elif step.action == "scroll":
        amount = -500 if step.text.lower() == "down" else 500
        pyautogui.scroll(amount)
    elif step.action == "wait":
        try:
            time.sleep(min(float(step.text or "1.0"), 5.0))
        except ValueError:
            time.sleep(1.0)


def run_hybrid_agent():
    goal = input("What should the agent do? (Prefix with 'cloud:' to force online brain): ").strip()
    mode = input("Press [Enter] for hands-free Auto Mode, or type 'step' to approve batches: ").strip().lower()
    auto_mode = mode != "step"
    history = []

    print("\nStarting in 3 seconds... switch to your target window! (Slam mouse to top-left corner to abort)")
    time.sleep(3)

    for turn in range(1, MAX_TURNS + 1):
        print(f"\n=== Turn {turn}/{MAX_TURNS} ===")
        img = capture_screen_with_grid()

        if is_heavy_task(goal):
            print("[CLOUD BRAIN] Solving & planning batch online...")
            plan, used_model = cloud_solve_batch(img, goal, history)
            print(f"Reasoning ({used_model}): {plan.reasoning}")

            if plan.done or not plan.steps:
                print("\nAgent finished!")
                return

            # Let local vision refine click coordinates on the grid
            for step in plan.steps:
                if step.action in ("click", "double_click") and step.target_element:
                    print(f"[LOCAL HANDS] Grounding '{step.target_element}' via {LOCAL_VISION_MODEL}...")
                    try:
                        lx, ly = local_locate_target(img, step.target_element)
                        if lx > 0 or ly > 0:
                            step.x, step.y = lx, ly
                    except Exception as e:
                        print(f"  -> Using cloud grid fallback ({e})")
        else:
            print(f"[LOCAL AGENT] Planning batch via {LOCAL_VISION_MODEL}...")
            plan = local_plan_batch(img, goal, history)
            print(f"Reasoning: {plan.reasoning}")

            if plan.done or not plan.steps:
                print("\nAgent finished!")
                return

        for idx, step in enumerate(plan.steps, 1):
            print(f"  Step {idx}: {step.action} | pos=({step.x}, {step.y}) | text='{step.text}' {step.target_element}")

        if not auto_mode:
            confirm = input("\n[Enter] Execute batch | [q] Quit: ").strip().lower()
            if confirm == "q":
                return
            time.sleep(1.5)

        for step in plan.steps:
            execute_step(step)
            history.append(f"{step.action} ({step.x},{step.y}) text='{step.text}' target='{step.target_element}'")
            time.sleep(0.35)

        time.sleep(0.8)  # Settle before next screenshot

    print(f"\nStopped after reaching {MAX_TURNS} turns.")


if __name__ == "__main__":
    run_hybrid_agent()