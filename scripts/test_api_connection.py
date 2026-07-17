import os
import asyncio
import aiohttp
import json

async def test_api_call():
    # Load credentials exactly how ray_trainer.py does
    api_key = os.environ.get("DASHSCOPE_API_KEY", os.environ.get("OPENAI_API_KEY", "YOUR_DASHSCOPE_API_KEY_PLACEHOLDER"))
    base_url = os.environ.get("OPENAI_API_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = os.environ.get("OPENAI_API_MODEL", "qwen3.6-plus")
    
    # Resolve endpoint URL
    endpoint_url = base_url
    if not endpoint_url.endswith("/chat/completions"):
        endpoint_url = endpoint_url.rstrip("/") + "/chat/completions"
        
    print("=" * 60)
    print("                    API CONNECTION TEST")
    print("=" * 60)
    
    # Safely print env info
    masked_key = "NOT SET"
    if api_key and api_key != "YOUR_DASHSCOPE_API_KEY_PLACEHOLDER":
        masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "SET (Too short)"
        
    print(f"Detected DASHSCOPE_API_KEY : {masked_key}")
    print(f"Detected OPENAI_API_BASE_URL: {base_url}")
    print(f"Resolved endpoint URL      : {endpoint_url}")
    print(f"Using Model                : {model}")
    print(f"Detected Proxies           : http_proxy={os.environ.get('http_proxy')}, https_proxy={os.environ.get('https_proxy')}, HTTP_PROXY={os.environ.get('HTTP_PROXY')}, HTTPS_PROXY={os.environ.get('HTTPS_PROXY')}")
    print("-" * 60)
    
    if masked_key == "NOT SET":
        print("[WARNING] API Key is not set or is using the default placeholder.")
        print("Please run: export DASHSCOPE_API_KEY=\"your_key_here\" before running.")
        return
        
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    original_thinking = (
        "The image has clear details and good brightness, so it should have a high score. "
        "The background is slightly blurred but doesn't affect the main subject. "
        "Therefore, the quality is excellent and I will rate it around 4.5."
    )
    real_score = 2.1500
    
    prompt = (
        f"You are an assistant helping to graft a reasoning trajectory for image quality assessment.\n"
        f"Original thinking process: {original_thinking}\n"
        f"The actual ground truth quality score of this image is: {real_score:.4f}\n"
        f"Please write a short transition/turning sentence in English (starting with transition words like 'But on second thought', 'However', 'Nevertheless', etc.) "
        f"to smoothly bridge the original thinking process and direct the final conclusion to the actual quality score of {real_score:.4f}.\n"
        f"Output ONLY the transition sentence itself. Do not include any quotes, markdown formatting, explanation, or extra text."
    )
    
    import argparse
    parser = argparse.ArgumentParser(description="Test API connection for trajectory grafting.")
    parser.add_argument("--image", type=str, default=None, help="Path to an optional local image file for testing multimodal inputs.")
    args = parser.parse_args()
    
    # Check and encode image for multimodal input
    base64_image = None
    if args.image:
        import base64
        try:
            with open(args.image, "rb") as f:
                base64_image = base64.b64encode(f.read()).decode("utf-8")
            print(f"[INFO] Image successfully loaded and encoded: {args.image}")
        except Exception as e:
            print(f"[WARNING] Failed to load/encode image: {e}")
            
    if base64_image:
        user_content = [
            {
                "type": "text",
                "text": prompt
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            }
        ]
    else:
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
    
    print("Sending test request...")
    print(f"Payload JSON (Image base64 length = {len(base64_image) if base64_image else 0}):")
    # Print payload without the full base64 string to keep stdout clean
    payload_to_print = payload.copy()
    if base64_image:
        payload_to_print["messages"] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,...(truncated)"}}
                ]
            }
        ]
    print(json.dumps(payload_to_print, indent=2))
    print("-" * 60)
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint_url, headers=headers, json=payload, timeout=15) as response:
                print(f"HTTP Response Status Code: {response.status}")
                response_text = await response.text()
                
                if response.status == 200:
                    try:
                        result = json.loads(response_text)
                        content = result['choices'][0]['message']['content'].strip()
                        print("\n[SUCCESS] API Response Text:")
                        print(f"  \"{content}\"")
                    except Exception as parse_err:
                        print(f"\n[WARNING] Successfully got HTTP 200, but failed to parse JSON: {parse_err}")
                        print(f"Raw response text: {response_text}")
                else:
                    print(f"\n[FAILURE] API returned HTTP error: {response_text}")
                    
    except Exception as e:
        print(f"\n[ERROR] Connection Exception occurred: {e}")
        print("Please check your network environment (e.g. internet connection, proxy settings).")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(test_api_call())
