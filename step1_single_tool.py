"""
ステップ1: 単発のツール呼び出し

Pythonの関数をそのまま "tools" として渡せることを体験します。
型ヒントとdocstringがツールのスキーマとしてモデルに渡されます。

実行: python step1_single_tool.py
演習: get_conditions ツールを追加し、天気概況も答えさせてみましょう。
"""

from ollama import chat

MODEL = "qwen2.5:14b-instruct-q4_K_M"


def get_temperature(city: str) -> str:
    """指定した都市の現在の気温を取得する

    Args:
        city: 都市名(英語表記。例: "Tokyo", "New York"

    Returns:
        現在の気温
    """
    # 本来は気象APIを呼ぶところですが、ハンズオン用にダミーデータを返します
    temperatures = {
        "Tokyo": "31°C",
        "New York": "22°C",
        "London": "15°C",
    }
    return temperatures.get(city, "不明な都市です")


def get_conditions(city: str) -> str:
    """指定した都市の現在の天気概況を取得する

    Args:
        city: 都市名(英語表記。例: "Tokyo", "New York"

    Returns:
        現在の天気概況
    """
    # 本来は気象APIを呼ぶところですが、ハンズオン用にダミーデータを返します
    conditions = {
        "Tokyo": "晴れ",
        "New York": "曇り",
        "London": "雨",
    }
    return conditions.get(city, "不明な都市です")


def main() -> None:
    messages = [{"role": "user", "content": "ニューヨークの気温をと天気を教えてください。"}]

    # 関数をそのまま tools リストに渡せる
    response = chat(model=MODEL, messages=messages, tools=[get_temperature, get_conditions])

    messages.append(response.message)
    print("--- 1回目の応答 ---")
    print("ツール呼び出し:", response.message.tool_calls)

    if response.message.tool_calls:
        call = response.message.tool_calls[0]
        result = get_temperature(**call.function.arguments)
        print(f"ツール実行結果: {result}")

        messages.append(
            {"role": "tool", "tool_name": call.function.name, "content": str(result)}
        )

        final_response = chat(model=MODEL, messages=messages, tools=[get_temperature])
        print("--- 最終応答 ---")
        print(final_response.message.content)
    else:
        print("ツールが呼び出されませんでした。モデルの直接の回答:")
        print(response.message.content)


if __name__ == "__main__":
    main()
