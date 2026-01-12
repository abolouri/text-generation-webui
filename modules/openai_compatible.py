import json
import requests
import tiktoken
import numpy as np
from modules import shared
from modules.logging_colors import logger
from modules.models_settings import get_model_metadata

class OpenAICompatibleModel:
    def __init__(self, model_name):
        self.model_name = model_name
        metadata = get_model_metadata(model_name)

        self.host = metadata.get('api_host', 'http://127.0.0.1:5000')
        self.api_key = metadata.get('api_key', '')
        self.model_id = metadata.get('model_name', 'gpt-3.5-turbo')

        if not self.host.startswith('http'):
            self.host = f"http://{self.host}"

        self.host = self.host.rstrip('/')

        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model_id)
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def encode(self, text, **kwargs):
        return self.tokenizer.encode(text)

    def decode(self, token_ids, **kwargs):
        if hasattr(token_ids, 'tolist'):
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids)

    def generate_with_streaming(self, prompt, state):
        headers = {
            "Content-Type": "application/json"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": state['max_new_tokens'],
            "temperature": state['temperature'],
            "top_p": state['top_p'],
            "stream": True,
            "echo": False,
            "frequency_penalty": state['frequency_penalty'],
            "presence_penalty": state['presence_penalty'],
        }

        # Optional parameters that might not be supported by all providers but are standard or common
        if 'seed' in state and state['seed'] != -1:
            payload['seed'] = int(state['seed'])

        if 'top_k' in state and state['top_k'] > 0:
            payload['top_k'] = int(state['top_k'])

        if state.get('custom_stopping_strings'):
             payload['stop'] = state['custom_stopping_strings']

        if state.get('ban_eos_token'):
            # This is tricky as OpenAI doesn't have a direct 'ban_eos_token'.
            # We can try to use logit_bias to ban the EOS token if we knew its ID.
            # But we don't know the remote tokenizer's EOS ID for sure.
            # We skip this for now or rely on custom_token_bans if user provides them.
            pass

        if state.get('custom_token_bans'):
            # Convert string of IDs to logit_bias
            try:
                ids = [int(x.strip()) for x in state['custom_token_bans'].split(',') if x.strip()]
                logit_bias = {str(i): -100 for i in ids}
                payload['logit_bias'] = logit_bias
            except:
                pass

        url = f"{self.host}/v1/completions"
        if '/v1' in self.host:
             url = f"{self.host}/completions"

        try:
            response = requests.post(url, headers=headers, json=payload, stream=True)
            response.raise_for_status()
        except Exception as e:
            logger.error(f"OpenAI Compatible API Error: {e}")
            yield str(e)
            return

        cumulative_text = ""
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8')
                if decoded_line.startswith('data: '):
                    if decoded_line.strip() == 'data: [DONE]':
                        break
                    try:
                        data = json.loads(decoded_line[6:])
                        if 'choices' in data and len(data['choices']) > 0:
                            choice = data['choices'][0]
                            text = choice.get('text', '')
                            cumulative_text += text
                            yield cumulative_text
                    except Exception as e:
                        pass

    def generate(self, prompt, state):
        output = ""
        for output in self.generate_with_streaming(prompt, state):
            pass
        return output
