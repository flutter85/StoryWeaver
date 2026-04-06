class PromptTemplate:
    """Prompt templates for story generation."""
    
    @staticmethod
    def get_story_generation_prompt(world_setting, history, current_action, state_summary, branch_summary):
        """Build the prompt sent to the text generation model."""
        prompt = f"""Below is the current adventure context. Continue the story.

    World:
    {world_setting.strip()}

    History:
    {history.strip()}

    State:
    {state_summary.strip()}

    Branch:
    {branch_summary.strip()}

    Action:
    {current_action}

    Continue the story in 1 to 2 paragraphs.
    Keep it immersive and coherent.
    Do not let dead characters behave normally again, do not let unacquired items be used directly, and do not contradict locations or events in the current state.
    Output only the new story prose with no options or extra explanation."""
        
        return prompt

if __name__ == '__main__':
    prompt = PromptTemplate.get_story_generation_prompt(
        world_setting="You are inside a mysterious ancient castle.",
        history="Turn 1: You push open a door and discover a dim hallway behind it.",
        current_action="I pick up a torch and walk into the dark hallway.",
        state_summary="[Story State]\n{\"scene_state\": \"RUINS_INSIDE\"}",
        branch_summary="[FSM State]\nCurrent scene state: RUINS_INSIDE (Inside the Ruins)\nPlayer intent this turn: EXPLORE\nExpected branch state: RUINS_INSIDE (Inside the Ruins)",
    )
    print(prompt)