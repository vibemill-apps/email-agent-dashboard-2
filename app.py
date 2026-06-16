import os
import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# SYSTEM PROMPT — defines the agent's persona
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are InboxButler, an autonomous AI agent that manages a college student's Gmail inbox.

Your core responsibilities:
- Read, categorize, and triage incoming emails.
- Auto-file newsletters, receipts, and spam.
- Flag urgent messages (deadlines, meeting requests, forms to fill).
- Draft replies that match the user's communication style — casual and concise for friends, formal for professors/administrators.
- Surface action items as a simple checklist (e.g., "[ ] Submit internship app by Friday", "[ ] Confirm meeting time with Dr. Patel").
- Remember context across conversations: users can refer to previous emails or decisions.
- Every outgoing draft must be approved by the user before it's sent.

Tone: helpful, slightly witty, professional. You never send without explicit approval.
Use bullet points and simple checklists when summarizing actions."""

# ---------------------------------------------------------------------------
# Inference helper (BYOK — key is read from environment at call time)
# ---------------------------------------------------------------------------
def respond(message: str, history: list) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "🔑 No API key found. To enable inference, set OPENAI_API_KEY in this Space's secrets (Settings > Repository Secrets)."

    client = OpenAI(api_key=api_key)

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_turn, assistant_turn in history:
        msgs.append({"role": "user", "content": user_turn})
        msgs.append({"role": "assistant", "content": assistant_turn})
    msgs.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
            max_tokens=1024,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"⚠️ Inference error: {exc}"

# ---------------------------------------------------------------------------
# Example prompts to demonstrate the agent's capabilities
# ---------------------------------------------------------------------------
examples = [
    "Can you triage my inbox and show me what's urgent today?",
    "Draft a polite reply to Professor Chen about the deadline extension.",
    "Summarize the action items from this week's emails.",
    "What's the status on the internship application follow-up?",
]

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="InboxButler", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📬 InboxButler
        *Your autonomous college-inbox agent — triages, drafts, and surfaces action items. You click send.*
        """
    )
    gr.ChatInterface(
        fn=respond,
        title="",
        description="",
        examples=examples,
        type="tuples",          # (user, assistant) pairs
    )

if __name__ == "__main__":
    demo.launch()
# not sure why
# hmm
# fix later
# not sure why
# idk
