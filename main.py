import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from playwright.sync_api import sync_playwright
from pydantic import BaseModel

load_dotenv()
client = genai.Client()

CLOUD_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]
cached_model: str | None = None


class QuizDecision(BaseModel):
    reasoning: str          # Analyze the current question OR final confirmation screen FIRST
    click_ids: list[int]    # Element IDs to click in order
    done: bool = False      # True once all questions and the final confirmation screen are submitted


SCAN_DOM_JS = r"""
() => {
    const selectors = 'button, label, [role="button"], [role="radio"], [role="checkbox"], input[type="radio"], input[type="checkbox"]';
    const items = [];
    const textChunks = [];
    const vw = window.innerWidth || document.documentElement.clientWidth;
    let id = 1;

    function isInteractable(el) {
        if (el.closest('[aria-hidden="true"]')) return false;
        const style = window.getComputedStyle(el);
        const isNativeCheck = el.matches('input[type="checkbox"], input[type="radio"]');

        // Custom CSS checkboxes often hide the native <input> with opacity: 0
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

    function getQuestionStem(el) {
        let parent = el.parentElement;
        while (parent && parent !== document.body) {
            const cls = (parent.className || "").toString();
            if (
                (cls.includes('component') || cls.includes('mcq') || cls.includes('question') || cls.includes('assessment')) &&
                !cls.includes('item') &&
                !cls.includes('option') &&
                !cls.includes('label')
            ) {
                const raw = (parent.innerText || "").replace(/\s+/g, ' ').trim();
                if (raw.length > 25) {
                    return ` [Context: ${raw.slice(0, 160)}...]`;
                }
            }
            parent = parent.parentElement;
        }
        return "";
    }

    function walk(root) {
        if (root.body && root.body.innerText) {
            textChunks.push(root.body.innerText);
        } else if (root.host && root.host.innerText) {
            textChunks.push(root.host.innerText);
        }

        const allNodes = root.querySelectorAll('*');
        for (const el of allNodes) {
            if (el.hasAttribute('data-agent-id')) {
                el.removeAttribute('data-agent-id');
            }
            if (el.shadowRoot) {
                walk(el.shadowRoot);
            }
            if (!isInteractable(el)) continue;

            if (el.matches(selectors)) {
                if (el.tagName === 'INPUT' && el.closest('label')) continue;
                if (el.tagName === 'DIV' && el.querySelector('label, input')) continue;

                const isCheckable =
                    el.matches('input[type="checkbox"], input[type="radio"], [role="checkbox"], [role="radio"]') ||
                    (el.tagName === 'LABEL' && (el.querySelector('input') || el.getAttribute('for')));

                let text = (el.innerText || el.getAttribute('aria-label') || el.value || '').replace(/\s+/g, ' ').trim();

                // Grab sibling/parent label text for NetAcad's unlabeled final confirmation checkboxes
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
                    isChecked = !!(el.checked || el.getAttribute('aria-checked') === 'true');
                }

                let state = "";
                if (isChecked) {
                    state = " [SELECTED]";
                } else if (isCheckable) {
                    state = " [UNCHECKED]";
                }

                const ctx = getQuestionStem(el);
                el.setAttribute('data-agent-id', id);
                items.push(`[${id}] <${el.tagName.toLowerCase()}> "${text.slice(0, 180)}"${state}${ctx}`);
                id++;
            }
        }
    }

    walk(document);
    const fullText = textChunks.join('\n').replace(/\n{3,}/g, '\n\n').trim();
    return {
        text: fullText,
        elements: items
    };
}
"""


def decide_batch(page_text: str, elements: list[str], goal: str, history: list[str]) -> tuple[QuizDecision, str]:
    global cached_model
    history_text = "\n".join(history[-12:]) if history else "None yet."
    prompt = f"""
You are an expert CCNA networking and browser automation agent solving a Cisco NetAcad quiz.
Goal: {goal}

Recent Actions Already Taken:
{history_text}

Visible Page Text:
{page_text[:9000]}

Interactable Elements in Current View:
{chr(10).join(elements[:100])}

Strict Rules:
1. Read the active question carefully—watch for Cisco "half-true" statements and words like NOT, EXCEPT, and "Choose two".
2. Ignore unrelated CLI practice boxes higher up on the page unless the goal asks to complete them.
3. For an unanswered question: return the correct option ID(s) AND the "Submit" button ID in `click_ids`.
4. Once a question is submitted, move FORWARD only by clicking "Scroll Question strip right" or "Next" (NEVER go backward to earlier questions).
5. FINAL CONFIRMATION / SUMMARY PAGE: If you see a final confirmation/acknowledgement checkbox ([UNCHECKED]) and a "Submit" / "Submit Assessment" / "Finish" button, click the [UNCHECKED] checkbox ID first AND the Submit button ID in `click_ids` (e.g. [4, 5]).
6. COMPLETION: If the final confirmation Submit button was already clicked in Recent Actions, OR final quiz results/score (e.g. "You have completed", "Score", "%") are displayed, immediately set `done` to true and `click_ids` to [].
7. NEVER click any element that previously FAILED or is already [SELECTED].
"""
    if cached_model:
        candidates = [cached_model]
    else:
        candidates = list(CLOUD_MODELS)
        try:
            for m in client.models.list():
                name = (m.name or "").replace("models/", "")
                if "gemini" in name and not any(x in name for x in ("embedding", "imagen", "veo", "tts", "audio")) and name not in candidates:
                    candidates.append(name)
        except Exception:
            pass

    last_err = None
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
            if getattr(e, "code", None) in (404, 429, 503):
                print(f"  -> {model_name} unavailable (HTTP {e.code}), trying next...")
                last_err = e
                continue
            raise

    raise RuntimeError(f"All Gemini models unavailable. Last error: {last_err}")


def run_agent():
    goal = input("Goal (press [Enter] for 'Solve all questions in the Check Your Understanding quiz'): ").strip()
    if not goal:
        goal = "Solve all questions in the Check Your Understanding quiz"

    mode = input("Press [Enter] for Auto Mode, or type 'step' to confirm before clicking: ").strip().lower()
    auto_mode = mode != "step"
    history = []

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        page = browser.contexts[0].pages[0]
        print(f"\nConnected to: {page.title()}\n")

        for turn in range(1, 18):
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

            print(f"--- Turn {turn}: Extracted {len(best_data['elements'])} elements ---")
            for el in best_data["elements"][:35]:
                print(" ", el)

            decision, used_model = decide_batch(best_data["text"], best_data["elements"], goal, history)
            print(f"\nReasoning ({used_model}):\n{decision.reasoning}\n")
            print(f"Planned Clicks: {decision.click_ids} | Done: {decision.done}")

            if decision.done or not decision.click_ids:
                print("\nAgent finished!")
                break

            if not auto_mode:
                confirm = input("\nPress [Enter] to click, or 'q' to quit: ").strip().lower()
                if confirm == "q":
                    break

            for eid in decision.click_ids:
                clicked_label = next(
                    (e for e in best_data["elements"] if e.startswith(f"[{eid}]")),
                    f"[{eid}]"
                )
                locator = best_frame.locator(f'[data-agent-id="{eid}"]').first
                try:
                    locator.scroll_into_view_if_needed(timeout=2500)
                    locator.click(timeout=2500)
                    print(f"  Clicked -> {clicked_label}")
                    history.append(f"Clicked {clicked_label}")
                    time.sleep(0.4)
                except Exception:
                    # Fallback force-click for custom CSS checkboxes overlaid with pseudo-elements
                    try:
                        locator.click(force=True, timeout=2000)
                        print(f"  Force-clicked -> {clicked_label}")
                        history.append(f"Clicked {clicked_label}")
                        time.sleep(0.4)
                    except Exception as e:
                        print(f"  Click failed on [{eid}]: {e}")
                        history.append(f"FAILED to click {clicked_label} (do NOT click again)")

            page.wait_for_timeout(1200)


if __name__ == "__main__":
    run_agent()