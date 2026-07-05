import requests

try:
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen2.5:3b", "prompt": "你好", "stream": False},
        proxies={"http": None, "https": None},  # 强制不使用任何代理
    )
    print(r.status_code)
    print(r.text)
except Exception as e:
    print("报错:", e)