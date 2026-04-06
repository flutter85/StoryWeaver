import os
from typing import Optional

import gradio as gr

from game_state import GameState
from intent_config import (
    DEFAULT_CONSISTENCY_CHECK_INTERVAL,
    DEFAULT_CONTEXT_TURNS,
    DEFAULT_FAST_MODE,
    DEFAULT_RECOMMENDED_INTENTS,
    FAST_CONTEXT_TURNS,
    INTENT_MENU,
)
from intent_recognition import IntentRecognizer
from plot_consistency import PlotConsistencyManager
from prompts import PromptTemplate
from text_generation import StoryGenerator


GLOBAL_SESSION = None
HELLO_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "hellopage.jpg")


INTENT_ICONS = {
    "EXPLORE": "🔎",
    "NEGOTIATE": "⚡",
    "ATTACK": "🗺️",
}


CUSTOM_CSS = """
body {
    background: linear-gradient(180deg, #e6e7f4 0%, #f2f4fb 100%);
}

#sw-shell {
    max-width: 1180px;
    margin: 0 auto;
    align-items: flex-start;
}

#sw-landing {
    max-width: 1060px;
    margin: 22px auto;
    padding: 28px;
    border-radius: 0;
    background: linear-gradient(135deg, #5564d6 0%, #705bc9 100%);
    border: none;
}

.sw-landing-panel {
    background: #e7e9f4;
    border: 1px solid #c4cbe0;
    border-radius: 18px;
    padding: 34px 42px 28px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.4);
}

.sw-kicker {
    font-size: 12px;
    letter-spacing: 0.14em;
    font-weight: 700;
    text-transform: uppercase;
    color: #6a7ea2;
    text-align: center;
    margin-bottom: 6px;
}

.sw-hero-title {
    font-size: 64px;
    line-height: 1.02;
    margin: 0;
    font-weight: 800;
    color: #243d5d;
    text-align: center;
}

.sw-hero-sub {
    margin: 14px auto 0;
    max-width: 760px;
    color: #677c9e;
    font-size: 18px;
    line-height: 1.45;
    text-align: center;
}

.sw-landing-card {
    margin: 26px auto 0;
    width: min(760px, 100%);
    border-radius: 14px;
    border: 1px solid #ccd4e6;
    background: #f8f9fd;
    padding: 24px 24px 18px;
    box-shadow: 0 10px 20px rgba(74, 91, 132, 0.1);
}

.sw-landing-card-title {
    margin: 0;
    color: #243b59;
    font-size: 26px;
    font-weight: 800;
    text-align: center;
}

.sw-landing-card-desc {
    margin: 12px 0 0;
    color: #536887;
    font-size: 16px;
    line-height: 1.6;
    text-align: center;
}

#sw-enter-btn button {
    margin-top: 30px;
    min-height: 56px;
    width: 220px;
    border-radius: 12px;
    border: 1px solid #65b7ff !important;
    background: linear-gradient(180deg, #4ba8f0 0%, #2e92e3 100%) !important;
    color: #ffffff !important;
    font-size: 28px;
    font-weight: 800;
}

#sw-enter-btn button:hover {
    box-shadow: 0 8px 18px rgba(53, 127, 201, 0.26);
}

#sw-landing-image {
    margin: 20px auto 0;
    width: min(840px, 100%);
}

#sw-landing-image img {
    border-radius: 14px;
    border: 1px solid #ccd4e6;
    box-shadow: 0 10px 20px rgba(74, 91, 132, 0.1);
}

#sw-sidebar {
    background: #dfe2f1;
    border: 1px solid #c3c8e0;
    border-radius: 16px;
    padding: 14px;
    min-height: 760px;
    position: sticky;
    top: 12px;
}

#sw-main {
    background: linear-gradient(180deg, #f7f8ff 0%, #eef1fb 100%);
    border: 1px solid #c4c9e5;
    border-radius: 18px;
    padding: 16px;
    min-height: 760px;
}

#sw-story-body {
    background: #f9fbff;
    border: 1px solid #d6deea;
    border-radius: 12px;
    padding: 20px 22px;
    min-height: 320px;
    font-size: 18px;
    line-height: 1.72;
    color: #2f4058;
    white-space: pre-wrap;
}

.sw-card {
    background: #223750;
    color: #ecf4ff;
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 10px;
    font-weight: 600;
    font-size: 14px;
}

.sw-progress {
    background: #253e59;
    color: #ecf4ff;
    border-radius: 10px;
    padding: 10px;
    margin: 12px 0;
}

.sw-chapter {
    background: #eef0f7;
    border-radius: 10px;
    padding: 8px;
}

.sw-ch-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 10px;
    border-radius: 7px;
    margin-bottom: 4px;
    font-weight: 600;
    color: #2f3b4f;
}

.sw-ch-item.active {
    background: #bed8ef;
    color: #1b70b8;
}

.sw-dot {
    color: #6f7f95;
}

.sw-dot.active {
    color: #1fa0ff;
}

#sw-title {
    font-size: 38px;
    font-weight: 800;
    color: #203a57;
    margin: 0;
}

#sw-scene {
    margin-top: 2px;
    color: #6b7791;
    font-weight: 600;
}

#sw-story {
    background: #f9fafc;
    border: 1px solid #e0e4ef;
    border-radius: 12px;
}

#sw-story .message,
#sw-story .message-row .message,
#sw-story .bubble-wrap .message {
    border: 1px solid #d7deeb !important;
    box-shadow: none !important;
}

#sw-story .message.bot,
#sw-story .message-row .message.bot,
#sw-story .bubble-wrap .message.bot {
    background: #f5f7fc !important;
    border-color: #d5ddea !important;
}

#sw-story .message.user,
#sw-story .message-row .message.user,
#sw-story .bubble-wrap .message.user {
    background: #ffffff !important;
    border-color: #d7deeb !important;
}

#sw-choice-title {
    margin-top: 8px;
    margin-bottom: 4px;
    text-align: center;
    color: #2f3c53;
    font-weight: 700;
}

#sw-actions button {
    min-height: 112px;
    border-radius: 14px;
    border: 1px solid #dbe1ef;
    background: #ffffff;
    color: #2a3952;
    font-weight: 700;
    line-height: 1.35;
}

#sw-actions button:hover {
    border-color: #8bb8ff;
    box-shadow: 0 6px 16px rgba(60, 103, 174, 0.16);
}
"""


class StoryWeaverSession:
    """Session wrapper used by the Gradio interface."""

    def __init__(self):
        self.intent_recognizer = IntentRecognizer()
        self.story_generator = StoryGenerator()
        self.consistency_manager = PlotConsistencyManager()
        self.game_state = GameState()

        self.current_turn = 0
        self.current_options = []
        self.fast_mode = self._get_env_flag("STORYWEAVER_FAST_MODE", DEFAULT_FAST_MODE)
        self.consistency_check_interval = max(
            1,
            self._get_env_int("STORYWEAVER_CONSISTENCY_CHECK_INTERVAL", DEFAULT_CONSISTENCY_CHECK_INTERVAL),
        )

    @staticmethod
    def _get_env_flag(name: str, default: bool = False) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _get_env_int(name: str, default: int) -> int:
        value = os.getenv(name)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            return default

    def get_history_turn_count(self) -> int:
        return FAST_CONTEXT_TURNS if self.fast_mode else DEFAULT_CONTEXT_TURNS

    def should_run_full_consistency_check(self, intent: str, player_input: str) -> bool:
        if not self.fast_mode:
            return True

        major_action_keywords = ["attack", "fight", "kill", "charge", "enter", "take", "use"]
        lowered_input = player_input.lower()

        if intent == "ATTACK":
            return True

        if any(keyword in lowered_input for keyword in major_action_keywords):
            return True

        next_turn_number = self.current_turn + 1
        return next_turn_number % self.consistency_check_interval == 0

    def get_intent_name(self, intent: str) -> str:
        return INTENT_MENU[intent]["name"]

    def _build_fallback_options(self, latest_narration: str):
        latest_text = latest_narration.lower()

        if "guard" in latest_text:
            return {
                "EXPLORE": "Study the gate behind the guard and the surrounding area for a way into the village",
                "NEGOTIATE": "Ask the guard about the magic gem or the state of the village",
                "ATTACK": "Strike first while the guard is distracted and force your way into the village",
            }

        if "wolf" in latest_text:
            return {
                "EXPLORE": "Circle the wolf's territory and look for safer ground to move through",
                "NEGOTIATE": "Slow down and make calming sounds to see whether it will back off",
                "ATTACK": "Attack the wolf the moment it leaves an opening",
            }

        return {
            "EXPLORE": "Survey the surroundings for fresh clues and a way forward",
            "NEGOTIATE": "Speak with the relevant character in front of you and gather useful information",
            "ATTACK": "Strike first against the current threat and seize the initiative",
        }

    def build_options_for_story(
        self,
        latest_narration: str,
        history_text: Optional[str] = None,
        state_summary: Optional[str] = None,
        use_model: bool = True,
    ):
        history_text = history_text or self.game_state.get_recent_history(num_turns=self.get_history_turn_count())
        fallback_options = self._build_fallback_options(latest_narration)

        if not use_model:
            generated_options = fallback_options
            option_warning = ""
        else:
            try:
                generated_options = self.story_generator.generate_intent_options(
                    world_setting=self.game_state.world_setting,
                    history=history_text,
                    latest_story=latest_narration,
                    state_summary=state_summary or self.game_state.get_state_summary(),
                )
                option_warning = ""
            except Exception as error:
                generated_options = fallback_options
                option_warning = f"Option generation fallback used: {error}"

        mapped = [
            {
                "index": index,
                "intent": intent,
                "text": generated_options.get(intent, fallback_options[intent]),
            }
            for index, intent in enumerate(DEFAULT_RECOMMENDED_INTENTS, start=1)
        ]
        return mapped, option_warning

    def initialize(self):
        initial_story = (
            "You wake up in an unfamiliar forest. Sunlight filters through the leaves, "
            "and a winding path stretches out ahead."
        )
        self.game_state.add_turn(initial_story, "Game Start")
        self.current_options, option_warning = self.build_options_for_story(initial_story, use_model=False)

        messages = [("System", "Welcome to StoryWeaver (Gradio Edition)."), ("Narrator", initial_story)]
        if option_warning:
            messages.append(("System", option_warning))

        return messages, self._format_options_text(), self._system_summary()

    def _format_options_text(self) -> str:
        if not self.current_options:
            return "No options available."
        lines = [f"{option['index']}. ({self.get_intent_name(option['intent'])}) {option['text']}" for option in self.current_options]
        return "\n".join(lines)

    def _system_summary(self) -> str:
        mode_label = "Fast Mode" if self.fast_mode else "Full Mode"
        return (
            f"Run mode: {mode_label} | "
            f"Scene: {self.game_state.get_scene_label()} | "
            f"Turn: {self.current_turn}"
        )

    def process_player_input(self, player_input: str, selected_intent: Optional[str] = None):
        option_index = None
        matched_by_option = False

        if selected_intent is not None:
            intent = selected_intent
        else:
            recognition_result = self.intent_recognizer.recognize_choice(
                player_input,
                current_options=self.current_options,
            )
            intent = recognition_result["intent"]
            option_index = recognition_result["option_index"]
            matched_by_option = recognition_result["matched_by_option"]

        if option_index is None:
            for option in self.current_options:
                if option["intent"] == intent:
                    option_index = option["index"]
                    break

        branch_summary = self.game_state.build_branch_summary(intent)
        prompt = PromptTemplate.get_story_generation_prompt(
            world_setting=self.game_state.world_setting,
            history=self.game_state.get_recent_history(num_turns=self.get_history_turn_count()),
            current_action=player_input,
            state_summary=self.game_state.get_state_summary(),
            branch_summary=branch_summary,
        )

        draft_story = self.story_generator.generate_story(prompt)
        should_run_full_check = self.should_run_full_consistency_check(intent, player_input)

        if should_run_full_check:
            consistency_result = self.consistency_manager.validate_story(
                world_setting=self.game_state.world_setting,
                history=self.game_state.get_recent_history(num_turns=self.get_history_turn_count()),
                story_text=draft_story,
                current_state=self.game_state.story_state,
            )
        else:
            consistency_result = self.consistency_manager.validate_story_lightweight(
                story_text=draft_story,
                current_state=self.game_state.story_state,
            )

        new_story = consistency_result["story"]

        if should_run_full_check:
            state_update = self.consistency_manager.extract_state_update(
                world_setting=self.game_state.world_setting,
                history=self.game_state.get_recent_history(num_turns=self.get_history_turn_count()),
                story_text=new_story,
                current_state=self.game_state.story_state,
            )
        else:
            state_update = self.consistency_manager.extract_state_update_lightweight(
                story_text=new_story,
                current_state=self.game_state.story_state,
            )

        state_update["scene_state"] = self.game_state.infer_scene_state(
            new_story,
            self.game_state.predict_next_scene(intent),
        )

        next_options, option_warning = self.build_options_for_story(
            new_story,
            history_text=self.game_state.get_recent_history(num_turns=self.get_history_turn_count()),
            state_summary=self.game_state.get_state_summary(),
            use_model=not self.fast_mode,
        )

        self.game_state.add_turn(new_story, player_input)
        self.game_state.apply_state_update(state_update)
        self.current_options = next_options
        self.current_turn += 1

        system_notes = [
            f"Recognized intent: {self.get_intent_name(intent)}",
            f"Current story branch: {self.game_state.get_scene_label(self.game_state.predict_next_scene(intent))}",
        ]
        if matched_by_option and option_index is not None:
            system_notes.append(f"Input matched option #{option_index}")
        elif option_index is not None:
            system_notes.append(f"Selected option #{option_index}")

        if consistency_result["issues"]:
            system_notes.append("Consistency issues detected and handled.")
        if not should_run_full_check:
            system_notes.append("Fast path used: full consistency self-check skipped this turn.")
        if option_warning:
            system_notes.append(option_warning)

        return new_story, " | ".join(system_notes)


def _find_option(session: StoryWeaverSession, selected_label: str):
    if not selected_label:
        return None
    for option in session.current_options:
        target = f"{option['index']}. ({session.get_intent_name(option['intent'])}) {option['text']}"
        if selected_label == target:
            return option
    return None


def _build_sidebar_html(session: StoryWeaverSession) -> str:
    progress = min(99, session.current_turn * 12)
    chapter_active = 1
    if session.current_turn >= 3:
        chapter_active = 2
    if session.current_turn >= 6:
        chapter_active = 3

    def chapter_row(index, title):
        active_cls = " active" if chapter_active == index else ""
        dot_cls = "sw-dot active" if chapter_active == index else "sw-dot"
        return f"<div class='sw-ch-item{active_cls}'>{title}<span class='{dot_cls}'>●</span></div>"

    return f"""
<div class='sw-card'>🔥 Main Quest</div>
<div class='sw-progress'>
  <div style='display:flex;justify-content:space-between;align-items:center;'>
        <span style='font-weight:700;'>Story Progress</span>
    <span style='background:#2ea1f7;border-radius:12px;padding:1px 8px;font-size:12px;'>{progress}%</span>
  </div>
</div>
<div class='sw-card'>📖 Opening</div>
<div class='sw-chapter'>
    {chapter_row(1, 'Chapter 1')}
    {chapter_row(2, 'Chapter 2')}
    {chapter_row(3, 'Chapter 3')}
</div>
<div class='sw-card'>🏠 Act I</div>
<div class='sw-card'>🏠 Act II</div>
<div class='sw-card'>🏠 Final Gate</div>
<div class='sw-card'>🚩 Finale</div>
"""


def _build_story_header(session: StoryWeaverSession) -> str:
    return f"""
<h1 id='sw-title'>Opening</h1>
<div id='sw-scene'>You know the tale.</div>
<div style='margin-top:4px;color:#5c6a84;font-weight:600;'>Current Scene: {session.game_state.get_scene_label()} | Turn: {session.current_turn}</div>
"""


def _build_story_body(story_text: str) -> str:
    safe_text = (story_text or "").replace("<", "&lt;").replace(">", "&gt;")
    return f"<div id='sw-story-body'>{safe_text}</div>"


def _button_values(session: StoryWeaverSession):
    values = []
    for option in session.current_options[:3]:
        icon = INTENT_ICONS.get(option["intent"], "✨")
        label = f"{icon}  {option['text']}"
        values.append(label)

    while len(values) < 3:
        values.append("(Waiting for generated options)")
    return values


def _ensure_session():
    global GLOBAL_SESSION
    session = GLOBAL_SESSION
    if session is None:
        session = StoryWeaverSession()
        GLOBAL_SESSION = session
    return session


def _run_turn(player_text, selected_intent):
    session = _ensure_session()

    if not player_text:
        b1, b2, b3 = _button_values(session)
        return (
            _build_story_body(getattr(session, "latest_story", "")),
            _build_sidebar_html(session),
            _build_story_header(session),
            session._system_summary(),
            gr.update(value=b1),
            gr.update(value=b2),
            gr.update(value=b3),
        )

    try:
        new_story, note = session.process_player_input(player_text, selected_intent=selected_intent)
        session.latest_story = new_story
        session.last_note = note
    except Exception as error:
        session.last_note = f"Generation failed: {error}"

    b1, b2, b3 = _button_values(session)
    return (
        _build_story_body(getattr(session, "latest_story", "")),
        _build_sidebar_html(session),
        _build_story_header(session),
        session._system_summary(),
        gr.update(value=b1),
        gr.update(value=b2),
        gr.update(value=b3),
    )


def on_start():
    global GLOBAL_SESSION
    session = StoryWeaverSession()
    GLOBAL_SESSION = session
    messages, _options_text, _system_status = session.initialize()
    session.latest_story = messages[1][1]
    session.last_note = messages[0][1]

    b1, b2, b3 = _button_values(session)
    return (
        _build_story_body(session.latest_story),
        _build_sidebar_html(session),
        _build_story_header(session),
        session._system_summary(),
        gr.update(value=b1),
        gr.update(value=b2),
        gr.update(value=b3),
    )


def on_enter_game():
    start_payload = on_start()
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        *start_payload,
    )


def on_send_text(text_input):
    player_text = (text_input or "").strip()
    return _run_turn(player_text=player_text, selected_intent=None)


def on_pick_option_1():
    session = _ensure_session()
    if len(session.current_options) < 1:
        return _run_turn(player_text="", selected_intent=None)
    option = session.current_options[0]
    return _run_turn(player_text=option["text"], selected_intent=option["intent"])


def on_pick_option_2():
    session = _ensure_session()
    if len(session.current_options) < 2:
        return _run_turn(player_text="", selected_intent=None)
    option = session.current_options[1]
    return _run_turn(player_text=option["text"], selected_intent=option["intent"])


def on_pick_option_3():
    session = _ensure_session()
    if len(session.current_options) < 3:
        return _run_turn(player_text="", selected_intent=None)
    option = session.current_options[2]
    return _run_turn(player_text=option["text"], selected_intent=option["intent"])


def build_demo():
    with gr.Blocks(title="StoryWeaver", css=CUSTOM_CSS) as demo:
        with gr.Column(visible=True, elem_id="sw-landing") as landing_view:
            gr.HTML(
                """
<div class='sw-landing-panel'>
    <div class='sw-kicker'>Interactive Text Adventure</div>
    <h1 class='sw-hero-title'>StoryWeaver</h1>
    <div class='sw-hero-sub'>Begin your journey and shape the narrative with every decision.</div>

    <div class='sw-landing-card'>
        <h3 class='sw-landing-card-title'>The Lost Magic Gem</h3>
        <p class='sw-landing-card-desc'>
            Explore ancient paths, negotiate with suspicious villagers, and confront looming threats
            as you chase the missing relic at the heart of the story.
        </p>
    </div>
</div>
                """
            )
            gr.Image(value=HELLO_IMAGE_PATH, show_label=False, interactive=False, elem_id="sw-landing-image")
            enter_button = gr.Button("Start Game", elem_id="sw-enter-btn", variant="primary")

        with gr.Column(visible=False) as game_view:
            with gr.Row(elem_id="sw-shell"):
                with gr.Column(scale=3, elem_id="sw-sidebar"):
                    sidebar_html = gr.HTML("", label="Sidebar")

                with gr.Column(scale=7, elem_id="sw-main"):
                    story_header = gr.HTML("", elem_id="sw-header")
                    story_box = gr.HTML("", elem_id="sw-story")
                    gr.Markdown("### Choose your next move:", elem_id="sw-choice-title")

                    with gr.Row(elem_id="sw-actions"):
                        option_1_btn = gr.Button("Option 1", variant="secondary")
                        option_2_btn = gr.Button("Option 2", variant="secondary")
                        option_3_btn = gr.Button("Option 3", variant="secondary")

                    with gr.Row():
                        start_button = gr.Button("Restart", variant="primary")
                    system_status = gr.Textbox(label="System Status", interactive=False, max_lines=2)

        enter_button.click(
            fn=on_enter_game,
            inputs=[],
            outputs=[landing_view, game_view, story_box, sidebar_html, story_header, system_status, option_1_btn, option_2_btn, option_3_btn],
        )

        start_button.click(
            fn=on_start,
            inputs=[],
            outputs=[story_box, sidebar_html, story_header, system_status, option_1_btn, option_2_btn, option_3_btn],
        )

        option_1_btn.click(
            fn=on_pick_option_1,
            inputs=[],
            outputs=[story_box, sidebar_html, story_header, system_status, option_1_btn, option_2_btn, option_3_btn],
        )

        option_2_btn.click(
            fn=on_pick_option_2,
            inputs=[],
            outputs=[story_box, sidebar_html, story_header, system_status, option_1_btn, option_2_btn, option_3_btn],
        )

        option_3_btn.click(
            fn=on_pick_option_3,
            inputs=[],
            outputs=[story_box, sidebar_html, story_header, system_status, option_1_btn, option_2_btn, option_3_btn],
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False, show_api=False)
