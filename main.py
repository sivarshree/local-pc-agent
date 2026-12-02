import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from playwright.sync_api import sync_playwright
from pydantic import BaseModel

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

load_dotenv()
client = genai.Client()

CLOUD_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]
LOCAL_FALLBACK_MODEL = "qwen3-vl:4b"
MAX_TURNS = 60
cached_model: str | None = None


class QuizDecision(BaseModel):
    reasoning: str                  # Analyze the active question (MCQ, True/False, or Matching state) FIRST
    answer_ids: list[int] = []      # MCQ/Checkbox IDs OR [Category_ID, Option_ID] pairs (Category FIRST, Option SECOND)
    submit_id: int | None = None    # "Submit" button ID when ready to submit
    next_id: int | None = None      # "Scroll Question strip right" / "Next" ID once current question is submitted
    done: bool = False              # True when all questions are answered or we reached the final submission page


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
    """Detects NetAcad's final summary/confirmation slide so the user can submit manually."""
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


def build_prompt(page_text: str, elements: list[str], goal: str, history: list[str]) -> str:
    history_text = "\n".join(history[-12:]) if history else "None yet."
    return f"""
You are an expert CCNA networking and browser automation agent solving a Cisco NetAcad quiz.
Goal: {goal}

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


def decide_batch(page_text: str, elements: list[str], goal: str, history: list[str]) -> tuple[QuizDecision, str]:
    global cached_model
    prompt = build_prompt(page_text, elements, goal, history)

    candidates: list[str] = []
    if cached_model:
        candidates.append(cached_model)
    for m in CLOUD_MODELS:
        if m not in candidates:
            candidates.append(m)

    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            if "gemini" in name and not any(x in name for x in ("embedding", "imagen", "veo", "tts", "audio", "robotics", "computer-use")) and name not in candidates:
                candidates.append(name)
    except Exception:
        pass

    for model_name in candidates:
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
            cached_model = model_name
            return QuizDecision.model_validate_json(response.text), model_name
        except (ServerError, ClientError) as e:
            code = getattr(e, "code", None)
            if code in (404, 429, 503):
                if cached_model == model_name:
                    cached_model = None
                print(f"  -> {model_name} unavailable (HTTP {code}), rotating...")
                continue
            raise

    if HAS_OLLAMA:
        print(f"  -> All cloud quotas exhausted; falling back to local {LOCAL_FALLBACK_MODEL}...")
        res = ollama.chat(
            model=LOCAL_FALLBACK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=QuizDecision.model_json_schema(),
            options={"temperature": 0.0},
        )
        return QuizDecision.model_validate_json(res["message"]["content"]), f"ollama/{LOCAL_FALLBACK_MODEL}"

    raise RuntimeError("All Gemini models hit quota limits and local Ollama fallback is unavailable.")


def click_element(frame, eid: int, elements: list[str], history: list[str], wait_enabled: bool = False) -> bool:
    clicked_label = next((e for e in elements if e.startswith(f"[{eid}]")), f"[{eid}]")
    locator = frame.locator(f'[data-agent-id="{eid}"]').first

    # If this is a Submit button, wait up to 2s for NetAcad's JS to enable it after option selection
    if wait_enabled:
        deadline = time.time() + 2.0
        while time.time() < deadline:
            try:
                if locator.is_enabled(timeout=300):
                    break
            except Exception:
                pass
            time.sleep(0.15)
        try:
            if not locator.is_enabled(timeout=300):
                print(f"  Skipped -> {clicked_label} (still disabled after option click)")
                return False
        except Exception:
            pass

    try:
        locator.scroll_into_view_if_needed(timeout=2500)
        locator.click(timeout=2500)
        print(f"  Clicked -> {clicked_label}")
        history.append(f"Clicked {clicked_label}")
        return True
    except Exception:
        try:
            locator.click(force=True, timeout=2000)
            print(f"  Force-clicked -> {clicked_label}")
            history.append(f"Clicked {clicked_label}")
            return True
        except Exception as e:
            print(f"  Click failed on [{eid}]: {e}")
            history.append(f"FAILED to click {clicked_label}")
            return False


def run_agent():
    goal = input("Goal (press [Enter] for 'Solve all questions in the Check Your Understanding quiz'): ").strip()
    if not goal:
        goal = "Solve all questions in the Check Your Understanding quiz"

    mode = input("Press [Enter] for Auto Mode, or type 'step' to confirm before clicking: ").strip().lower()
    auto_mode = mode != "step"
    history = []
    empty_retries = 0
    last_answer_ids: list[int] | None = None

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        page = browser.contexts[0].pages[0]
        print(f"\nConnected to: {page.title()}\n")

        for turn in range(1, MAX_TURNS + 1):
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

            print(f"--- Turn {turn}/{MAX_TURNS}: Extracted {len(best_data['elements'])} elements ---")
            for el in best_data["elements"][:60]:
                print(" ", el)

            if is_final_submission_page(best_data["text"], best_data["elements"]):
                print("\n[STOPPED] Reached the final submission page! Please tick the confirmation box and click Submit manually.")
                return

            decision, used_model = decide_batch(best_data["text"], best_data["elements"], goal, history)
            print(f"\nReasoning ({used_model}):\n{decision.reasoning}\n")
            print(f"Plan -> Answers: {decision.answer_ids} | Submit: {decision.submit_id} | Next: {decision.next_id} | Done: {decision.done}")

            checkable_count = sum(1 for e in best_data["elements"] if "[UNCHECKED]" in e or "[SELECTED]" in e)
            has_active_submit = any('"Submit"' in e and '[DISABLED]' not in e for e in best_data["elements"])
            if decision.done and has_active_submit and checkable_count >= 2:
                print("  -> Guardrail: Active 'Submit' button is still on screen; retrying turn...")
                history.append("SYSTEM: Quiz is NOT finished—active Submit button and unanswered options remain on screen.")
                continue

            if decision.done:
                print("\nAgent finished!")
                return

            if decision.answer_ids and decision.answer_ids == last_answer_ids:
                print("  -> Guardrail: Repeated identical answer_ids; nudging model to adjust strategy...")
                history.append(f"SYSTEM: Clicking {decision.answer_ids} alone did not change state. Re-check selection or use [Category_ID, Option_ID] pairs.")
                last_answer_ids = None
                continue

            if not decision.answer_ids and not decision.submit_id and not decision.next_id:
                empty_retries += 1
                if empty_retries <= 2:
                    print("  -> Model returned no actions with done=False; nudging to output next IDs...")
                    history.append("SYSTEM: You returned empty IDs while done=False. Output the exact element IDs to click next.")
                    continue
                print("\nAgent stopped (no further actions returned).")
                return

            empty_retries = 0
            last_answer_ids = list(decision.answer_ids) if decision.answer_ids else None

            if not auto_mode:
                confirm = input("\nPress [Enter] to execute, or 'q' to quit: ").strip().lower()
                if confirm == "q":
                    return

            for eid in decision.answer_ids:
                click_element(best_frame, eid, best_data["elements"], history)
                time.sleep(0.45)

            if decision.submit_id is not None:
                time.sleep(0.35)
                click_element(best_frame, decision.submit_id, best_data["elements"], history, wait_enabled=True)

            if decision.next_id is not None:
                click_element(best_frame, decision.next_id, best_data["elements"], history)

            page.wait_for_timeout(1200)

        print(f"\nStopped after reaching {MAX_TURNS} turns.")


if __name__ == "__main__":
    run_agent()