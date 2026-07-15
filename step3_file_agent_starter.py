"""
ステップ3: ローカルファイル調査エージェント (演習用スターター)

TODOを埋めて、以下の3つのツールを完成させてください。
- list_files: ディレクトリ内のファイル一覧を返す
- read_file: ファイルの中身を返す(長すぎる場合は切り詰める)
- search_files: ディレクトリ内のファイルからキーワードを含む行を検索する

完成したら python step3_file_agent_starter.py で実行し、
sample_docs/ の中身について質問してみましょう。

詰まったら step3_file_agent_solution.py を参照してください。
"""

import os
from ollama import chat, ChatResponse

MODEL = "qwen2.5:14b-instruct-q4_K_M"
MAX_READ_CHARS = 2000  # コンテキストを圧迫しないための切り詰め上限


def list_files(directory: str) -> str:
    """指定したディレクトリ内のファイル名一覧を取得する

    Args:
        directory: 一覧を取得したいディレクトリのパス

    Returns:
        ファイル名一覧(改行区切りの文字列)。ディレクトリが存在しない場合はエラーメッセージ
    """
    # TODO: os.listdir(directory) 等を使ってファイル名一覧を取得し、
    #       改行区切りの文字列にして返す。存在しない場合は例外を捕まえてエラー文字列を返す。
    raise NotImplementedError


def read_file(path: str) -> str:
    """指定したファイルの中身を読み取る

    Args:
        path: 読み取りたいファイルのパス

    Returns:
        ファイルの中身(MAX_READ_CHARSを超える場合は先頭で切り詰める)
    """
    # TODO: open(path, encoding="utf-8") で読み込み、
    #       MAX_READ_CHARS文字を超えたら切り詰めて返す。
    #       ファイルが無い場合は例外を捕まえてエラー文字列を返す。
    raise NotImplementedError


def search_files(directory: str, keyword: str) -> str:
    """ディレクトリ内の全ファイルから、キーワードを含む行を検索する

    Args:
        directory: 検索対象のディレクトリ
        keyword: 検索したいキーワード

    Returns:
        "ファイル名: 該当行" の形式で見つかった行を並べた文字列。見つからなければその旨を返す
    """
    # TODO: directory配下のファイルを1つずつ開き、keywordを含む行を集める。
    #       見つかった行は "ファイル名: 行の内容" の形式でリストに追加し、
    #       最後に改行区切りの文字列として返す。
    raise NotImplementedError


available_functions = {
    "list_files": list_files,
    "read_file": read_file,
    "search_files": search_files,
}

SYSTEM_PROMPT = (
    "あなたはローカルファイルを調査するアシスタントです。"
    "質問に答えるために、必要なツールを使ってファイルを調べてから回答してください。"
    "推測で答えず、必ずツールで確認した内容に基づいて答えてください。"
)


def main() -> None:
    question = (
        "sample_docs フォルダの中に、APIキーの設定方法についてのメモはありますか?"
        "あれば内容を要約してください。"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    tools = [list_files, read_file, search_files]

    while True:
        response: ChatResponse = chat(model=MODEL, messages=messages, tools=tools)
        messages.append(response.message)

        if response.message.tool_calls:
            for tc in response.message.tool_calls:
                fn = available_functions.get(tc.function.name)
                if fn is None:
                    result = f"不明なツールです: {tc.function.name}"
                else:
                    print(f"[ツール実行] {tc.function.name}({tc.function.arguments})")
                    result = fn(**tc.function.arguments)
                messages.append(
                    {"role": "tool", "tool_name": tc.function.name, "content": str(result)}
                )
        else:
            print("\n--- 最終回答 ---")
            print(response.message.content)
            break


if __name__ == "__main__":
    main()
