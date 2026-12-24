"""Gemini REST endpoints, with the same validated result contract."""

from .openai_compat import OpenAICompatProvider, Statements


class GeminiProvider(OpenAICompatProvider):
    def vectors(self, texts):
        for text in texts:
            data = self.post(
                f"/models/{self.model}:embedContent",
                {"model": "models/" + self.model, "content": {"parts": [{"text": text}]}},
            )
            yield data["embedding"]["values"]

    def completion(self, prompt):
        data = self.post(
            f"/models/{self.chat}:generateContent",
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": Statements.model_json_schema(),
                },
            },
        )
        return data["candidates"][0]["content"]["parts"][0]["text"]
