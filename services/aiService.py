import requests

class DebateConductor:
    def __init__(self):
        # Ollama local API
        self.ollama_url = "http://localhost:11434/api/generate"

        # created for storing complete debate history
        self.debate_history = []

        # Ollama model
        self.model = "llama3.2:3b"

    def generate_agent_a_response(self, topic):
        """
        Agent A fiercely Defends the topic.
        """

        # History list to text
        history = "\n".join(self.debate_history)

        # System Prompt
        system_prompt = f"""
You are Agent A.

Your goal is to strongly Defend the following topic.

Topic:
{topic}

Previous Debate:
{history}

Rules:
- Always support the topic.
- Use logical and persuasive arguments.
- Attack the opponent's previous arguments.
- Keep your response under 120 words.
"""

        response = requests.post(
            self.ollama_url,
            json={
                "model": self.model,
                "prompt": system_prompt,
                "stream": False
            }
        )

        answer = self.parse_response(response.json())
        return answer


    def generate_agent_b_response(self, topic):
        """
        Agent B fiercely Challanges the topic.
        """

        history = "\n".join(self.debate_history)
        #System prompt
        system_prompt = f"""
You are Agent B.

Your goal is to strongly Oppose the following topic.

Topic:
{topic}

Previous Debate:
{history}

Rules:
- Always oppose the topic.
- Refute Agent A's previous arguments.
- Give logical counterarguments.
- Keep your response under 120 words.
"""

        response = requests.post(
            self.ollama_url,
            json={
                "model": self.model,
                "prompt": system_prompt,
                "stream": False
            }
        )

        answer = self.parse_response(response.json())
        return answer


    def parse_response(self, response):
        return response.get("response", "No response received from Ollama")