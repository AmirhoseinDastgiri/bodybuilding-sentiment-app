"""Offline regression tests for prompt extraction and message assembly."""

import hashlib
import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from prompt_loader import load_prompt

# Hashes of the exact strings from before extraction; intentional prompt edits
# should be accompanied by updated expectations and model evaluation.
LEGACY_HASHES = {
    "bodybuilding_system.txt": "5348982de4f8e2b4659a330bce2cb93401dedc3fff1809cf5c6feee709a0787d",
    "sentiment_system.txt": "8e31b66f942c6a1865ef02dfe8c2ff982bf3fc783dbe2359d4a9a0a76e6c268a",
    "sentiment_review.txt": "a4cfad1e397477ded386c0c8e211f64a04367822f304fbd23caff1e03b72f2cd",
    "bodybuilding_interface_language.txt": "7387ebc25f8aee25bedd73094c0fd21f98490ca5f9170f32cd077f338a65b0d4",
}


def available(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


class PromptAssetTests(unittest.TestCase):
    def test_exact_legacy_text_and_cwd_independence(self):
        old_cwd = Path.cwd()
        try:
            os.chdir(Path(__file__).resolve().parent)
            for name, expected in LEGACY_HASHES.items():
                with self.subTest(name=name):
                    self.assertEqual(hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest(), expected)
        finally:
            os.chdir(old_cwd)

    def test_language_template(self):
        for name in ("English", "Persian (Farsi)", "German"):
            with self.subTest(name=name):
                actual = load_prompt("bodybuilding_interface_language.txt").format(language_name=name)
                expected = (
                    f"The user's interface is set to {name}. "
                    "If the language of their message is unclear (e.g. only numbers or a "
                    "single exercise name), reply in that interface language."
                )
                self.assertEqual(actual, expected)

    def test_dynamic_review_preserves_unicode_and_braces(self):
        text = "Great {value} - hervorragend!\n{review}"
        hint = "positive 50%, negative 30%, neutral 20%"
        self.assertEqual(
            load_prompt("sentiment_review.txt").format(hint=hint, text=text),
            f"Small classifier (unsure): {hint}\n\nReview:\n{text}",
        )
        self.assertIn('{"label": "positive|negative|neutral"', load_prompt("sentiment_system.txt"))

    @unittest.skipUnless(available("openai", "dotenv"), "CLI dependencies are not installed")
    def test_cli_builds_original_messages(self):
        import bodybuilding_assistant as coach

        past = [{"role": "user", "content": "Previous"}]
        question = "Training {question}?"
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer"))]
        )
        with (
            patch.object(coach, "load_dotenv"),
            patch.dict(os.environ, {"API_KEY": "test-key", "OPENAI_MODEL": "test-model"}),
            patch.object(coach, "OpenAI", return_value=client),
            patch.object(coach, "load_memory", return_value=past.copy()),
            patch.object(coach, "save_memory") as save,
            patch("builtins.input", side_effect=[question, "exit"]),
            patch("builtins.print"),
        ):
            coach.main()

        client.chat.completions.create.assert_called_once_with(
            model="test-model",
            messages=[{"role": "system", "content": load_prompt("bodybuilding_system.txt")}, *past,
                      {"role": "user", "content": question}],
        )
        save.assert_called_once_with(past + [{"role": "user", "content": question},
                                            {"role": "assistant", "content": "Answer"}])

    @unittest.skipUnless(available("numpy", "dotenv"), "hybrid dependencies are not installed")
    def test_hybrid_llm_uses_original_messages_without_loading_a_model(self):
        with patch("dotenv.load_dotenv", return_value=False):
            import sentiment_hybrid

        hybrid = sentiment_hybrid.HybridSentiment.__new__(sentiment_hybrid.HybridSentiment)
        hybrid.client = Mock()
        hybrid.llm_model = "test-model"
        hybrid.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"label":"positive","confidence":0.9,"reason":"Good"}'
            ))]
        )
        review = "Great {value}!\n  Mixed punctuation."
        result = hybrid.ask_llm(review, {"positive": 0.5, "negative": 0.3, "neutral": 0.2})
        hybrid.client.chat.completions.create.assert_called_once_with(
            model="test-model", temperature=0, response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": load_prompt("sentiment_system.txt")},
                {"role": "user", "content": f"Small classifier (unsure): positive 50%, negative 30%, neutral 20%\n\nReview:\n{review}"},
            ],
        )
        self.assertEqual(result, {"label": "positive", "confidence": 0.9, "reason": "Good", "model": "test-model"})

    @unittest.skipUnless(available("fastapi", "httpx", "openai", "dotenv"), "web dependencies are not installed")
    def test_web_chat_messages_and_response(self):
        from fastapi.testclient import TestClient
        with patch("dotenv.load_dotenv", return_value=False), patch.dict(os.environ, {"API_KEY": "", "OPENAI_API_KEY": ""}):
            import server

        history = [{"role": "user", "content": "Previous"}]
        client = Mock()
        client.chat.completions.create.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer"))])
        ]
        for lang, name in (("en", "English"), ("fa", "Persian (Farsi)"), ("de", "German")):
            with (self.subTest(lang=lang),
                patch.object(server, "client", client),
                patch.object(server, "MODEL", "test-model"),
                patch.object(server, "load_memory", return_value=history),
                patch.object(server, "save_memory"),
            ):
                client.reset_mock()
                question = "Squat {question}?"
                response = TestClient(server.app).post("/api/chat", json={"message": question, "lang": lang})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.text, "Answer")
                system = (
                    f"{load_prompt('bodybuilding_system.txt')}\n\nThe user's interface is set to {name}. "
                    "If the language of their message is unclear (e.g. only numbers or a "
                    "single exercise name), reply in that interface language."
                )
                client.chat.completions.create.assert_called_once_with(
                    model="test-model", stream=True,
                    messages=[{"role": "system", "content": system}, *history,
                              {"role": "user", "content": question}],
                )


if __name__ == "__main__":
    unittest.main()
