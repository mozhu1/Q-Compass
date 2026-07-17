import os
import re
import json
import asyncio
import aiohttp
import traceback
from typing import Any, Optional

_SCORE_PATTERN = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_GROUND_TRUTH_ANSWER_PATTERN = re.compile(rf"<answer>\s*({_SCORE_PATTERN})\s*</answer>", re.DOTALL)

def _extract_answer_score(text: Any) -> Optional[float]:
    text = str(text)
    matches = list(_GROUND_TRUTH_ANSWER_PATTERN.finditer(text))
    if matches:
        score_text = matches[-1].group(1)
    else:
        match = re.fullmatch(rf"\s*({_SCORE_PATTERN})\s*", text)
        if match is None:
            return None
        score_text = match.group(1)

    try:
        return float(score_text)
    except ValueError:
        return None

async def _call_openai_api(original_thinking: str, real_score: float, image: Any = None) -> tuple:
    # Load API credentials according to the specified Dashscope compatible setup
    api_key = os.environ.get("DASHSCOPE_API_KEY", os.environ.get("OPENAI_API_KEY", "YOUR_DASHSCOPE_API_KEY_PLACEHOLDER"))
    base_url = os.environ.get("OPENAI_API_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    
    # Build the exact endpoint URL (append /chat/completions if not present for raw http POST)
    endpoint_url = base_url
    if not endpoint_url.endswith("/chat/completions"):
        endpoint_url = endpoint_url.rstrip("/") + "/chat/completions"
        
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    prompt = (
        f"You are an assistant helping to graft a reasoning trajectory for image quality assessment.\n"
        f"Original thinking process: {original_thinking}\n"
        f"The actual ground truth quality score of this image is: {real_score:.4f}\n"
        f"Please write a short transition/turning sentence in English (starting with transition words like 'But on second thought', 'However', 'Nevertheless', etc.) "
        f"to smoothly bridge the original thinking process and direct the final conclusion to the actual quality score of {real_score:.4f}.\n"
        f"Output ONLY the transition sentence itself. Do not include any quotes, markdown formatting, explanation, or extra text."
    )
    
    # Default model to qwen-vl-max (non-thinking model)
    model = os.environ.get("OPENAI_API_MODEL", "qwen-vl-max")
    
    user_content = prompt
    
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.7,
        "max_tokens": 100,
        "enable_thinking": False
    }
    
    fallback_text = f"But on second thought, considering prompt alignment, aesthetics, technical quality, and artifacts, the final quality score is {real_score:.4f}."
    
    max_retries = 3
    backoff_delay = 1.5
    
    # Mask API key for safe debugging output
    masked_key = "NOT SET"
    if api_key:
        masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "SET (Too short)"
        
    proxies_info = {
        "http_proxy": os.environ.get("http_proxy"),
        "https_proxy": os.environ.get("https_proxy"),
        "HTTP_PROXY": os.environ.get("HTTP_PROXY"),
        "HTTPS_PROXY": os.environ.get("HTTPS_PROXY")
    }
    
    print(f"\n[API DEBUG] Entering _call_openai_api", flush=True)
    print(f"[API DEBUG] Resolved Endpoint: {endpoint_url}", flush=True)
    print(f"[API DEBUG] Model: {model}", flush=True)
    print(f"[API DEBUG] API Key: {masked_key}", flush=True)
    print(f"[API DEBUG] Proxies in Environment: {proxies_info}", flush=True)
    
    for attempt in range(max_retries):
        print(f"[API DEBUG] Attempt {attempt+1}/{max_retries} to POST to {endpoint_url}...", flush=True)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(endpoint_url, headers=headers, json=payload, timeout=120) as response:
                    print(f"[API DEBUG] Received response with HTTP status: {response.status}", flush=True)
                    if response.status == 200:
                        result = await response.json()
                        transition = result['choices'][0]['message']['content'].strip()
                        transition = transition.strip('"\'')
                        print(f"[API DEBUG] Success! Transition: {transition}", flush=True)
                        return transition, "Success"
                    elif response.status == 429 or "rate" in (await response.text()).lower():
                        err_text = await response.text()
                        status_msg = f"HTTP {response.status} (Rate Limit): {err_text[:100]}"
                        print(f"[API DEBUG] Rate limit hit on attempt {attempt+1}. Detail: {err_text[:200]}", flush=True)
                        if attempt < max_retries - 1:
                            await asyncio.sleep(backoff_delay * (2 ** attempt))
                            continue
                        return fallback_text, status_msg
                    else:
                        err_text = await response.text()
                        status_msg = f"HTTP {response.status}: {err_text[:200]}"
                        print(f"[API DEBUG] Error response on attempt {attempt+1}. Detail: {err_text[:200]}", flush=True)
                        if attempt < max_retries - 1:
                            await asyncio.sleep(backoff_delay)
                            continue
                        print(f"[API Warning] HTTP status {response.status} calling API. Detail: {err_text}", flush=True)
                        return fallback_text, status_msg
        except Exception as e:
            status_msg = f"Exception ({type(e).__name__}): {repr(e)}"
            print(f"[API DEBUG] Exception caught on attempt {attempt+1} of type {type(e).__name__}: {repr(e)}", flush=True)
            print(f"[API DEBUG] Traceback:\n{traceback.format_exc()}", flush=True)
            if attempt < max_retries - 1:
                await asyncio.sleep(backoff_delay * (attempt + 1))
                continue
            print(f"[API Error] calling API ({type(e).__name__}): {repr(e)}", flush=True)
            return fallback_text, status_msg

async def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, "mock_samples.json")
    
    print("=" * 80)
    print("             TRAJECTORY GRAFTING / SURGERY SIMULATION")
    print("=" * 80)
    
    if not os.path.exists(json_path):
        print(f"Error: {json_path} does not exist.")
        return
        
    with open(json_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    print(f"Loaded {len(samples)} simulated samples from mock_samples.json\n")
    
    for idx, sample in enumerate(samples):
        sample_id = idx + 1
        images = sample.get("images", [])
        prompt = sample.get("problem", "")
        ground_truth_raw = sample.get("answer", "")
        response_text = sample.get("simulated_model_response", "")
        
        target_score = _extract_answer_score(ground_truth_raw)
        
        print("-" * 80)
        print(f"Sample ID: {sample_id}")
        print(f"Images: {images}")
        print(f"Prompt (truncated): {prompt[:150]}...")
        print(f"Ground Truth Raw (answer): {ground_truth_raw} -> Extracted Target Score: {target_score}")
        
        think_match = re.search(r"<think>(.*?)</think>", response_text, re.DOTALL)
        answer_match = re.search(r"<answer>\s*(?:\\boxed\{)?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}?\s*</answer>", response_text, re.DOTALL)
        
        if think_match and answer_match:
            think_content = think_match.group(1).strip()
            try:
                pred_score = float(answer_match.group(1).strip())
            except ValueError:
                pred_score = 0.0
            format_status = "Valid Format"
        else:
            think_content = think_match.group(1).strip() if think_match else response_text.replace("<think>", "").replace("</think>", "").strip()
            pred_score = 0.0
            format_status = "Invalid Format / Truncated"
            
        error = abs(pred_score - target_score) if target_score is not None else 0.0
        
        print(f"Simulated Model Response Format: {format_status}")
        print(f"Simulated Model Think Length: {len(think_content)} characters")
        print(f"Simulated Model Predicted Score: {pred_score:.4f}")
        print(f"Deviation Error: {error:.4f}")
        
        if error > 0.75:
            print("\n>>> DEVIATION > 0.75: TRIGGERING TRAJECTORY SURGERY! Calling API...")
            transition, status_msg = await _call_openai_api(think_content, target_score)
            
            # Construct grafted response (removing \boxed{} for compatibility)
            grafted_text = f"<think>\n{think_content}\n{transition}\n</think>\n<answer>{target_score:.4f}</answer>"
            
            print(f"\nAPI Call Status: {status_msg}")
            print("Grafted Output:")
            print(grafted_text)
        else:
            print("\n>>> DEVIATION <= 0.75: No surgery needed.")
            
        print("-" * 80)
        print()

if __name__ == "__main__":
    asyncio.run(main())
