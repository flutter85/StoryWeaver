import json
import os
import re

from cloud_llm import CloudLLMClient
from intent_config import DEFAULT_STORY_MODEL

class StoryGenerator:
    """Generate story continuations with a cloud LLM."""
    
    def __init__(self, model_name=None):
        """Initialize the cloud story generation model."""

        self.model_name = model_name or os.getenv("STORYWEAVER_STORY_MODEL") or DEFAULT_STORY_MODEL
        self.client = CloudLLMClient()
        print(f"Connecting to cloud story model: {self.model_name}...")
        self.client.require_configuration()
        print("Cloud story model is ready.")
    
    def generate_story(self, prompt, max_new_tokens=400):
        """Generate story text from a prompt."""

        system_prompt = (
            "You are an experienced dungeon master running a fantasy text adventure in English. "
            "Advance the plot from the player's action while keeping scenes vivid, tight, and coherent."
            "\nOutput requirements:"
            "\n1. Output story prose only. Do not output options."
            "\n2. Do not repeat the prompt, explain the rules, or prepend labels such as 'Story:' or 'Next options:'."
            "\n3. Write 1 to 2 paragraphs and stop at a moment that invites the player's next action."
            "\n4. Stay in narrator voice and never decide actions for the player."
            "\n5. End with a clear development, interaction, or threat that naturally supports explore, negotiate, or attack next turn."
            "\n6. Respect the story state constraints in the input. Do not contradict characters, locations, items, or prior events."
        )

        return self.client.chat_completion(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.9,
            max_tokens=max_new_tokens,
        )

    def generate_intent_options(self, world_setting, history, latest_story, state_summary=None, max_new_tokens=220):
        """Generate one concrete option each for explore, negotiate, and attack."""

        system_prompt = (
            "You are an English text-adventure option generator. "
            "Based on the current story, generate three distinct and directly actionable next moves."
            "\nRules:"
            "\n1. Prefer JSON output. The JSON must contain exactly these keys: EXPLORE, NEGOTIATE, ATTACK."
            "\n2. If JSON is unstable, output exactly three plain-text lines in this format: 1. ... 2. ... 3. ...."
            "\n3. EXPLORE must involve exploring, observing, advancing, investigating, sneaking, or taking a detour."
            "\n4. NEGOTIATE must involve talking, asking, persuading, requesting help, or testing someone's reaction."
            "\n5. ATTACK must involve attacking, threatening, forcing action, or striking first."
            "\n6. Each option must be one short sentence in English with no extra explanation."
            "\n7. All three options must be grounded in the current scene's locations, characters, or threats."
        )

        user_prompt = f"""World setting:
{world_setting.strip()}

Recent story:
{history.strip()}

    Current structured state:
    {(state_summary or 'None').strip()}

Latest story segment:
{latest_story.strip()}

Output JSON."""

        reply = self.client.chat_completion(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.5,
            max_tokens=max_new_tokens,
        )

        cleaned_reply = reply.strip()
        if cleaned_reply.startswith("```"):
            cleaned_reply = cleaned_reply.strip("`")
            if cleaned_reply.lower().startswith("json"):
                cleaned_reply = cleaned_reply[4:].strip()

        return self._normalize_generated_options(cleaned_reply)

    def _normalize_generated_options(self, raw_text):
        parsers = [
            self._parse_options_as_json,
            self._parse_options_with_fallback,
            self._parse_options_as_numbered_lines,
        ]

        for parser in parsers:
            try:
                options = parser(raw_text)
                return self._coerce_option_mapping(options)
            except Exception:
                continue

        raise ValueError("Unable to reliably extract the three intent options from the model response")

    def _coerce_option_mapping(self, options):
        if isinstance(options, list):
            if len(options) != 3:
                raise ValueError("Option list length is not 3")
            return {
                "EXPLORE": str(options[0]).strip(),
                "NEGOTIATE": str(options[1]).strip(),
                "ATTACK": str(options[2]).strip(),
            }

        if not isinstance(options, dict):
            raise ValueError("Option generation result is not a recognized mapping")

        alias_map = {
            "EXPLORE": "EXPLORE",
            "1": "EXPLORE",
            "NEGOTIATE": "NEGOTIATE",
            "2": "NEGOTIATE",
            "ATTACK": "ATTACK",
            "3": "ATTACK",
        }

        normalized_options = {}
        for raw_key, raw_value in options.items():
            normalized_key = alias_map.get(str(raw_key).strip().upper()) or alias_map.get(str(raw_key).strip())
            if normalized_key:
                normalized_options[normalized_key] = str(raw_value).strip()

        missing_keys = [key for key in ("EXPLORE", "NEGOTIATE", "ATTACK") if key not in normalized_options]
        if missing_keys:
            raise KeyError(", ".join(missing_keys))

        return {
            "EXPLORE": normalized_options["EXPLORE"],
            "NEGOTIATE": normalized_options["NEGOTIATE"],
            "ATTACK": normalized_options["ATTACK"],
        }

    def _parse_options_as_json(self, raw_text):
        options = json.loads(raw_text)
        if isinstance(options, list):
            return options
        if isinstance(options, dict):
            return options
        raise ValueError("JSON result is not an object or list")

    def _parse_options_with_fallback(self, raw_text):
        text = raw_text.strip()
        patterns = {
            "EXPLORE": r'"?EXPLORE"?\s*:\s*"?(.*?)"?\s*(?=("?NEGOTIATE"?\s*:|"?ATTACK"?\s*:|}$))',
            "NEGOTIATE": r'"?NEGOTIATE"?\s*:\s*"?(.*?)"?\s*(?=("?EXPLORE"?\s*:|"?ATTACK"?\s*:|}$))',
            "ATTACK": r'"?ATTACK"?\s*:\s*"?(.*?)"?\s*(?=("?EXPLORE"?\s*:|"?NEGOTIATE"?\s*:|}$))',
        }

        extracted = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if not match:
                continue

            value = match.group(1).strip().strip(',').strip().strip('"').strip("'")
            value = re.sub(r'\s+', ' ', value)
            if value:
                extracted[key] = value

        if len(extracted) == 3:
            return extracted

        raise ValueError("Unable to extract the three intent options from semi-structured key-value text")

    def _parse_options_as_numbered_lines(self, raw_text):
        lines = []
        for line in raw_text.splitlines():
            cleaned_line = line.strip()
            if not cleaned_line:
                continue
            match = re.match(r'^(?:1\.|1\)|1\s+)(.+)$', cleaned_line)
            if match:
                lines.append(match.group(1).strip())
                continue
            match = re.match(r'^(?:2\.|2\)|2\s+)(.+)$', cleaned_line)
            if match:
                lines.append(match.group(1).strip())
                continue
            match = re.match(r'^(?:3\.|3\)|3\s+)(.+)$', cleaned_line)
            if match:
                lines.append(match.group(1).strip())

        if len(lines) == 3:
            return lines

        compact_matches = re.findall(r'(?:^|\n)\s*[123]\s*[\.、\)]\s*(.+)', raw_text)
        compact_matches = [re.sub(r'\s+', ' ', item).strip() for item in compact_matches if item.strip()]
        if len(compact_matches) >= 3:
            return compact_matches[:3]

        raise ValueError("Unable to extract the three intent options from numbered text")


if __name__ == '__main__':
    generator = StoryGenerator()

    test_prompt = """You are a story narrator. Continue the following story:
    The hero walks into a dark forest. Suddenly, he hears a strange sound."""

    story = generator.generate_story(test_prompt, max_new_tokens=100)
    print("Generated story:")
    print(story)