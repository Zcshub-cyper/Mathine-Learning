import base64
from openai import OpenAI

client = OpenAI(
    api_key="tp-ckrfxjq19bu136ylwhaer1zd1qt2815crdq78zjsgsr7axep",  # ← 替换成你的真实 Key
    base_url="https://token-plan-cn.xiaomimimo.com/v1"
)

completion = client.chat.completions.create(
    model="mimo-v2.5-tts",
    messages=[
        {
            "role": "user",
            "content": ""
        },
        {
            "role": "assistant",
            "content": "(粤语)呢个真係好正啊！食过一次就唔会忘记！"
        }
    ],
    audio={
        "format": "wav",
        "voice": "白桦"
    }
)

message = completion.choices[0].message
audio_bytes = base64.b64decode(message.audio.data)

with open("audio_file.wav", "wb") as f:
    f.write(audio_bytes)

print("音频已保存为 audio_1.wav")
