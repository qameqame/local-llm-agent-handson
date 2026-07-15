"""
ステップ0: セットアップ確認スクリプト

Ollamaサーバーへの疎通と、モデルの応答を確認します。
実行: python step0_setup_check.py
"""

from ollama import chat, ResponseError

MODEL = "qwen2.5:14b-instruct-q4_K_M"


def main() -> None:
    print(f"Ollamaサーバーに接続し、モデル '{MODEL}' に問い合わせます...")
    try:
        response = chat(
            model=MODEL,
            messages=[{"role": "user", "content": "自己紹介を一文でしてください。"}],
        )
    except ConnectionError:
        print(
            "接続に失敗しました。Ollamaアプリ(またはサービス)が起動しているか確認してください。\n"
            "  macOS/Windows: Ollamaアプリを起動\n"
            "  Linux: `ollama serve` を実行\n"
        )
        return
    except ResponseError as e:
        print(f"モデルの呼び出しでエラーが発生しました: {e}")
        print(f"`ollama pull {MODEL}` でモデルを取得済みか確認してください。")
        return

    print("Ollamaサーバーに接続できました。")
    print("モデル応答:", response.message.content)


if __name__ == "__main__":
    main()
