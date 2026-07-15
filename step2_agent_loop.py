"""
ステップ2: マルチターン・エージェントループ

モデルがツール呼び出しを続ける限りループし、
呼び出しがなくなったら最終回答とみなして終了します。
これがあらゆるエージェントフレームワークの内部にある最小構成です。

実行: python step2_agent_loop.py
お題: (11434 + 12341) * 412 をツール経由で計算させる
"""

from ollama import chat, ChatResponse

MODEL = "qwen2.5:14b-instruct-q4_K_M"


def add(a: int, b: int) -> int:
    """2つの数を足し算する

    Args:
        a: 1つ目の数
        b: 2つ目の数

    Returns:
        aとbの和
    """
    return a + b


def multiply(a: int, b: int) -> int:
    """2つの数を掛け算する

    Args:
        a: 1つ目の数
        b: 2つ目の数

    Returns:
        aとbの積
    """
    return a * b


available_functions = {
    "add": add,
    "multiply": multiply,
}


def main() -> None:
    messages = [{"role": "user", "content": "(11434 + 12341) * 412 を計算してください。"}]

    turn = 0
    while True:
        turn += 1
        print(f"\n=== ターン {turn} ===")
        response: ChatResponse = chat(
            model=MODEL,
            messages=messages,
            tools=[add, multiply],
        )
        messages.append(response.message)
        print("発話:", response.message.content)

        if response.message.tool_calls:
            for tc in response.message.tool_calls:
                if tc.function.name in available_functions:
                    print(f"ツール呼び出し: {tc.function.name}({tc.function.arguments})")
                    result = available_functions[tc.function.name](**tc.function.arguments)
                    print(f"結果: {result}")
                    messages.append(
                        {"role": "tool", "tool_name": tc.function.name, "content": str(result)}
                    )
        else:
            # ツール呼び出しがなくなった = 最終回答
            print("\n--- 最終回答 ---")
            print(response.message.content)
            break


if __name__ == "__main__":
    main()
