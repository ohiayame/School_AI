"""
In-context Learning 비교 예제
목표:
  Zero-shot  : 예시 없이 지시만으로 태스크 수행
  One-shot   : 예시 1개를 제공한 뒤 태스크 수행
  Few-shot   : 예시 여러 개를 제공한 뒤 태스크 수행

태스크: 문장의 감정을 긍정(Positive) / 부정(Negative) / 중립(Neutral) 로 분류
"""

import anthropic
import sys
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"

# 분류할 테스트 문장들
TEST_SENTENCES = [
    "오늘 날씨가 정말 화창해서 기분이 너무 좋아!",
    "배송이 3일이나 늦어져서 완전 실망했어.",
    "택배가 도착했습니다.",
]

# ─────────────────────────────────────────────────────────────────────────────
# 공통 헬퍼: API 호출 후 텍스트 반환
# ─────────────────────────────────────────────────────────────────────────────
def classify(messages: list[dict]) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=64,           # 분류 레이블만 반환하므로 짧게
        messages=messages,
    )
    return response.content[0].text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Zero-shot  ─ 예시 없이 지시(instruction)만 제공
# ─────────────────────────────────────────────────────────────────────────────
def zero_shot(sentence: str) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                "다음 문장의 감정을 Positive, Negative, Neutral 중 하나로만 답하세요.\n\n"
                f"문장: {sentence}"
            ),
        }
    ]
    return classify(messages)


# ─────────────────────────────────────────────────────────────────────────────
# 2. One-shot  ─ 예시 1개(입력→출력 쌍) 제공
# ─────────────────────────────────────────────────────────────────────────────
def one_shot(sentence: str) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                "다음 문장의 감정을 Positive, Negative, Neutral 중 하나로만 답하세요.\n\n"
                "예시)\n"
                "문장: 이 영화 정말 재밌었어!\n"
                "답: Positive\n\n"
                f"문장: {sentence}"
            ),
        }
    ]
    return classify(messages)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Few-shot  ─ 예시 여러 개(긍정·부정·중립 각 1건씩) 제공
# ─────────────────────────────────────────────────────────────────────────────
def few_shot(sentence: str) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                "다음 문장의 감정을 Positive, Negative, Neutral 중 하나로만 답하세요.\n\n"
                "예시)\n"
                "문장: 이 영화 정말 재밌었어!\n"
                "답: Positive\n\n"
                "문장: 서비스가 너무 불친절해서 다시는 안 올 것 같아.\n"
                "답: Negative\n\n"
                "문장: 회의가 오후 3시에 시작됩니다.\n"
                "답: Neutral\n\n"
                f"문장: {sentence}"
            ),
        }
    ]
    return classify(messages)


# ─────────────────────────────────────────────────────────────────────────────
# 실행 및 결과 비교
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  In-context Learning 비교: Zero-shot / One-shot / Few-shot")
    print("=" * 60)
    print(f"  모델: {MODEL}")
    print(f"  태스크: 문장 감정 분류 (Positive / Negative / Neutral)")
    print("=" * 60)

    for sentence in TEST_SENTENCES:
        print(f"\n📝 문장: {sentence}")
        print(f"  Zero-shot : {zero_shot(sentence)}")
        print(f"  One-shot  : {one_shot(sentence)}")
        print(f"  Few-shot  : {few_shot(sentence)}")

    print("\n" + "=" * 60)
    print("💡 핵심 차이")
    print("  Zero-shot  : 예시 없이 지시문만으로 판단 → 가장 적은 토큰 사용")
    print("  One-shot   : 예시 1개로 출력 형식·기준을 힌트로 제공")
    print("  Few-shot   : 다양한 예시로 모호한 경계(중립 등)까지 학습 가능")
    print("=" * 60)


if __name__ == "__main__":
    main()
