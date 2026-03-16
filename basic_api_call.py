"""
Claude API 기본 호출 예제
목표:
  1. Anthropic 클라이언트 생성
  2. messages.create()로 메시지 전송
  3. 응답 구조 이해
"""

import anthropic
import sys
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()  # .env 파일에서 환경변수 로드

# ── 1. Anthropic 클라이언트 생성 ──────────────────────────────────────────────
# 환경변수 ANTHROPIC_API_KEY를 자동으로 읽습니다.
# 직접 지정하려면: anthropic.Anthropic(api_key="sk-...")
client = anthropic.Anthropic()


# ── 2. messages.create()로 메시지 전송 ────────────────────────────────────────
response = client.messages.create(
    model="claude-sonnet-4-6",       # 사용할 모델
    max_tokens=1024,               # 응답 최대 토큰 수
    messages=[
        {
            "role": "user",        # 역할: "user" 또는 "assistant"
            "content": "파이썬의 장점을 3가지만 간단히 알려줘."
        }
    ]
)


# ── 3. 응답 구조 이해 ──────────────────────────────────────────────────────────
print("=== 응답 전체 구조 ===")
print(f"메시지 ID  : {response.id}")
print(f"모델       : {response.model}")
print(f"중단 이유  : {response.stop_reason}")   # end_turn / max_tokens / tool_use 등
print(f"입력 토큰  : {response.usage.input_tokens}")
print(f"출력 토큰  : {response.usage.output_tokens}")

# response.content 는 ContentBlock 리스트
# 각 블록은 type 필드로 구분됩니다 (text / tool_use / thinking …)
print(f"\n콘텐츠 블록 수: {len(response.content)}")

print("\n=== 텍스트 응답 ===")
print(response.content[0].text)


# print(response)
'''
Message(
    id='msg_017zirsXP5PkfKy5RT7fiok8', 
    container=None, 
    content=[
        TextBlock(citations=None, 
                  text='# 파이썬의 장점 3가지\n\n1. **쉬운 문법** — 영어와 비슷한 직관적인 문법으로 초보자도 빠르게 배울 수 있습니다.\n\n2. **풍부한 라이브러리** — 데이터 분석, 웹 개발, AI 등 다양한 분야의 라이브러리가 잘 갖춰져 있습니다.\n\n3. **높은 범용성** — 웹, 데이터 과학, 자동화, 게임 등 거의 모든 분야에서 활용할 수 있습니다.', 
                  type='text')
        ],
    model='claude-opus-4-6', 
    role='assistant', 
    stop_reason='end_turn', 
    stop_sequence=None, 
    type='message', 
    usage=
    Usage(
        cache_creation=CacheCreation(
            ephemeral_1h_input_tokens=0, 
            ephemeral_5m_input_tokens=0
            ), 
        cache_creation_input_tokens=0, 
        cache_read_input_tokens=0, 
        inference_geo='global', 
        input_tokens=32, 
        output_tokens=191, 
        server_tool_use=None, 
        service_tier='standard'
    )
)
'''