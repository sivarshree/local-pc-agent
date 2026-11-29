from typing import Literal
import ollama
from pydantic import BaseModel
from playwright.sync_api import sync_playwright

MODEL = "qwen2.5:3b"

class AgentAction(BaseModel):
    action: Literal["click", "done"]
    element_id: int      # ID of the element to click (-1 if done)
    reasoning: str       # Short explanation of why

# Pierces Shadow DOM, filters out off-screen carousel slides, and marks selected options
SCAN_VIEWPORT_JS = """
() => {
    const selectors = 'button, label, a, [role="button"]';
    const items = [];
    const visibleTexts = [];
    let id = 1;

    function isInViewport(el) {
        if (el.closest('[aria-hidden="true"]')) return false;
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;

        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return false;

        const cx = rect.left + rect.width / 2;
        const cy = rect.top + rect.height / 2;
        return (
            cx >= 0 &&
            cx <= (window.innerWidth || document.documentElement.clientWidth) &&
            cy >= 0 &&
            cy <= (window.innerHeight || document.documentElement.clientHeight)
        );
    }

    function walk(root) {
        const allNodes = root.querySelectorAll('*');
        for (const el of allNodes) {
            if (el.shadowRoot) {
                walk(el.shadowRoot);
            }

            if (!isInViewport(el)) continue;

            // Grab direct visible text for question context
            if (['P', 'H1', 'H2', 'H3', 'H4', 'LI', 'SPAN', 'DIV', 'LEGEND'].includes(el.tagName)) {
                const directText = Array.from(el.childNodes)
                    .filter(n => n.nodeType === Node.TEXT_NODE)
                    .map(n => n.textContent.trim())
                    .join(' ')
                    .trim();
                if (directText.length > 3) {
                    visibleTexts.push(directText);
                }
            }

            // Tag clean clickable elements
            if (el.matches(selectors)) {
                const text = (el.innerText || el.getAttribute('aria-label') || '').trim();
                if (!text) continue;

                // Check if this label is linked to an already-checked radio/checkbox
                let state = "";
                if (el.tagName === 'LABEL') {
                    const forId = el.getAttribute('for');
                    const input = forId ? root.getElementById?.(forId) || document.getElementById(forId) : el.querySelector('input');
                    if (input && input.checked) {
                        state = " [SELECTED]";
                    }
                }

                el.setAttribute('data-agent-id', id);
                items.push(`[${id}] <${el.tagName.toLowerCase()}> ${text.replace(/\\s+/g, ' ').slice(0, 140)}${state}`);
                id++;
            }
        }
    }

    walk(document);
    return {
        text: [...new Set(visibleTexts)].join('\\n'),
        elements: items
    };
}
"""

def decide_action(page_text: str, elements: list[str], goal: str, history: list[str]) -> AgentAction:
    history_text = "\n".join(history[-5:]) if history else "None yet."
    prompt = f"""
You are a CCNA networking and browser automation agent.
Goal: {goal}

Recent Actions Already Taken:
{history_text}

Currently Visible Text on Screen:
{page_text[:3500]}

Clickable Elements on Screen:
{chr(10).join(elements[:60])}

Rules:
1. First, select the correct answer option by clicking its <label>.
2. If the correct option is already [SELECTED] or you already clicked it in Recent Actions, click the Submit / Check button next.
3. Never click the same element twice in a row.
4. Do NOT click navigation links (like Skip or Scroll) unless asked.
5. If the answer has been submitted and the task is complete, set action to "done" and element_id to -1.
"""
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=AgentAction.model_json_schema(),
    )
    return AgentAction.model_validate_json(response["message"]["content"])

def run_agent():
    goal = input("What should the agent do? (e.g. 'Answer the networking question and click Submit'): ")
    history = []

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://localhost:9222")
        page = browser.contexts[0].pages[0]
        print(f"\nConnected to: {page.title()}\n")

        while True:
            frames_to_check = [f for f in page.frames if f != page.main_frame]
            frames_to_check.append(page.main_frame)

            best_frame = page.main_frame
            best_data = {"text": "", "elements": []}

            for frame in frames_to_check:
                try:
                    data = frame.evaluate(SCAN_VIEWPORT_JS)
                    if len(data["elements"]) > 0:
                        best_data = data
                        best_frame = frame
                        break
                except Exception:
                    continue

            print(f"--- Found {len(best_data['elements'])} elements in viewport ---")
            for el in best_data["elements"][:25]:
                print(" ", el)

            print("\nThinking...")
            decision = decide_action(best_data["text"], best_data["elements"], goal, history)

            print(f"\nAI Decision: {decision.action} -> Element [{decision.element_id}]")
            print(f"Reasoning:   {decision.reasoning}")

            if decision.action == "done" or decision.element_id == -1:
                print("\nAgent finished!")
                break

            confirm = input("\nPress [Enter] to click, or type 'q' to quit: ").strip().lower()
            if confirm == "q":
                break

            clicked_label = next(
                (e for e in best_data["elements"] if e.startswith(f"[{decision.element_id}]")),
                f"[{decision.element_id}]"
            )

            try:
                best_frame.locator(f'[data-agent-id="{decision.element_id}"]').first.click(timeout=5000)
                history.append(f"Clicked {clicked_label}")
            except Exception as e:
                print(f"Click failed: {e}")

            page.wait_for_timeout(1500)

if __name__ == "__main__":
    run_agent()