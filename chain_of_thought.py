"""
Chain of Thought (CoT) 비교 예제
목표:
  Prompt-based CoT  : 프롬프트에 "단계별로 생각하라"고 지시해서 추론 유도
  Extended Thinking : 모델 내부의 reasoning 기능 사용 (adaptive thinking)

태스크: 수학 문장제 / 논리 추론 문제 풀기
"""

import anthropic
import sys
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

client = anthropic.Anthropic()

# Prompt-based CoT는 Sonnet으로도 충분, Extended Thinking은 Opus 4.6 사용
MODEL_PROMPT_COT   = "claude-sonnet-4-6"
MODEL_EXT_THINKING = "claude-opus-4-6"

# ─────────────────────────────────────────────────────────────────────────────
# 테스트 문제
# ─────────────────────────────────────────────────────────────────────────────
PROBLEMS = [
    {
        "title": "수학 문장제",
        "question": (
            "철수는 사탕을 48개 가지고 있다. "
            "영희에게 절반을 주고, 남은 것의 1/3을 민수에게 줬다. "
            "철수에게 남은 사탕은 몇 개인가?"
        ),
    },
    {
        "title": "논리 추론",
        "question": (
            "A, B, C 세 사람이 있다. "
            "A는 항상 진실을 말하고, B는 항상 거짓을 말하며, C는 둘 중 하나다. "
            "C가 '나는 거짓말쟁이다'라고 말한다면, C는 진실쟁이인가 거짓말쟁이인가? "
            "이유도 설명하라."
        ),
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# 방법 1. Prompt-based CoT
#   - 프롬프트에 "단계별로 생각하라(Let's think step by step)"고 명시
#   - 모델 내부 추론 기능 없이, 일반 텍스트 응답으로 풀이 과정 출력
# ─────────────────────────────────────────────────────────────────────────────
def prompt_cot(question: str) -> str:
    response = client.messages.create(
        model=MODEL_PROMPT_COT,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    "다음 문제를 단계별로(step by step) 풀어주세요. "
                    "각 단계를 명확히 나누고, 마지막에 최종 답을 제시하세요.\n\n"
                    f"문제: {question}"
                ),
            }
        ],
    )
    return response.content[0].text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# 방법 2. Extended Thinking (Adaptive Thinking)
#   - thinking={"type": "adaptive"} 으로 모델 내부 추론 활성화
#   - ThinkingBlock(내부 사고 과정)과 TextBlock(최종 답변)이 분리되어 반환됨
#   - 프롬프트에 "단계별로"라는 지시 없어도 모델이 스스로 추론
# ─────────────────────────────────────────────────────────────────────────────
def extended_thinking_cot(question: str) -> dict:
    response = client.messages.create(
        model=MODEL_EXT_THINKING,
        max_tokens=16000,
        thinking={"type": "adaptive"},          # 핵심: 내부 추론 활성화
        output_config={"effort": "high"},        # 추론 깊이 설정 (low/medium/high/max)
        messages=[
            {
                "role": "user",
                "content": f"다음 문제를 풀어주세요.\n\n문제: {question}",
            }
        ],
    )

    thinking_text = ""
    answer_text   = ""

    for block in response.content:
        if block.type == "thinking":
            thinking_text = block.thinking   # 모델 내부 사고 과정
        elif block.type == "text":
            answer_text = block.text         # 최종 답변

    return {"thinking": thinking_text, "answer": answer_text}


# ─────────────────────────────────────────────────────────────────────────────
# 실행 및 결과 비교
# ─────────────────────────────────────────────────────────────────────────────
def print_section(title: str, content: str, indent: int = 2) -> None:
    pad = " " * indent
    print(f"{pad}[{title}]")
    for line in content.splitlines():
        print(f"{pad}  {line}")


def main():
    print("=" * 70)
    print("  Chain of Thought 비교: Prompt-based CoT vs Extended Thinking")
    print("=" * 70)
    print(f"  Prompt-based CoT 모델  : {MODEL_PROMPT_COT}")
    print(f"  Extended Thinking 모델 : {MODEL_EXT_THINKING}")
    print("=" * 70)

    for prob in PROBLEMS:
        print(f"\n{'─'*70}")
        print(f"  [{prob['title']}]")
        print(f"  문제: {prob['question']}")
        print(f"{'─'*70}")

        # ── Prompt-based CoT ──────────────────────────────────────────────────
        print("\n  ★ 방법 1: Prompt-based CoT")
        print("    (프롬프트로 '단계별 사고'를 유도, 일반 텍스트 응답)")
        answer_prompt = prompt_cot(prob["question"])
        print_section("응답", answer_prompt)

        # ── Extended Thinking ─────────────────────────────────────────────────
        print("\n  ★ 방법 2: Extended Thinking (Adaptive Thinking)")
        print("    (모델 내부 추론 활성화, ThinkingBlock이 별도로 반환됨)")
        result = extended_thinking_cot(prob["question"])

        if result["thinking"]:
            # 내부 사고 과정은 길 수 있으므로 앞 300자만 미리보기
            preview = result["thinking"][:300] + ("..." if len(result["thinking"]) > 300 else "")
            print_section("내부 사고 과정 (ThinkingBlock, 일부 미리보기)", preview)
        else:
            print("    [내부 사고 과정 없음 - 모델이 사고 불필요로 판단]")

        print_section("최종 답변 (TextBlock)", result["answer"])



if __name__ == "__main__":
    main()
