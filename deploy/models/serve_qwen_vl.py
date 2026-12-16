"""Single GPU, loopback-only chat endpoint for the optional Qwen3-VL demo backbone."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import time

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def prepare(messages):
    chat, images = [], []
    for message in messages:
        parts = message["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        content = []
        for part in parts:
            if part["type"] == "text":
                content.append(part)
            elif part["type"] == "image_url":
                header, data = part["image_url"]["url"].split(",", 1)
                if not header.startswith("data:image/") or len(images) >= 12:
                    raise ValueError("Only inline images supported")
                with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
                    if image.width * image.height > 12_000_000:
                        raise ValueError("Image too large")
                    image.thumbnail((768, 768))
                    images.append(image.convert("RGB"))
                content.append({"type": "image"})
            else:
                raise ValueError("Unknown part")
        chat.append({"role": message["role"], "content": content})
    return chat, images


@torch.inference_mode()
def answer(request):
    chat, images = prepare(request["messages"])
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    if len(prompt) > 48000:
        raise ValueError("Prompt too large")
    inputs = processor(text=[prompt], images=images or None, return_tensors="pt").to(model.device)
    size = inputs.input_ids.shape[1]
    if size > 12000:
        raise ValueError("Context too large")
    output = model.generate(**inputs, max_new_tokens=min(384, int(request.get("max_tokens") or 256)),
                            do_sample=False)
    text = processor.decode(output[0, size:], skip_special_tokens=True)
    count = output.shape[1] - size
    return {"id": "local", "object": "chat.completion", "created": int(time.time()),
            "model": args.model.split("/")[-1],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": size, "completion_tokens": count, "total_tokens": size + count}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 20 * 1024 * 1024:
            return self.send_error(413)
        try:
            data = json.loads(self.rfile.read(size))
            if data.get("stream"):
                return self.send_error(400, "Only non-streaming chat is enabled")
            payload = json.dumps(answer(data)).encode()
        except (KeyError, TypeError, ValueError, OSError):
            return self.send_error(400, "Unsupported input")
        except RuntimeError:
            return self.send_error(503, "Model busy")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18102)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}).eval()
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
