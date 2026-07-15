"""
ステップ3〜4: ローカルファイル調査エージェント (完成版)

step3_file_agent_starter.py のTODOを埋めた完成版です。
ステップ4の安全策(最大ターン数の制限、不明なツールのハンドリング、出力の切り詰め)も含みます。

実行: python step3_file_agent_solution.py
"""

import os
from ollama import chat, ChatResponse

MODEL = "qwen2.5:14b-instruct-q4_K_M"
MAX_READ_CHARS = 2000  # コンテキストを圧迫しないための切り詰め上限
MAX_TURNS = 8  # 安全策: 無限ループ防止


def list_files(directory: str) -> str:
    """指定したディレクトリ内のファイル名一覧を取得する

    Args:
        directory: 一覧を取得したいディレクトリのパス

    Returns:
        ファイル名一覧(改行区切りの文字列)。ディレクトリが存在しない場合はエラーメッセージ
    """
    if not os.path.isdir(directory):
        return f"ディレクトリが見つかりません: {directory}"
    names = sorted(os.listdir(directory))
    return "\n".join(names) if names else "(空のディレクトリです)"


def read_file(path: str) -> str:
    """指定したファイルの中身を読み取る

    Args:
        path: 読み取りたいファイルのパス

    Returns:
        ファイルの中身(MAX_READ_CHARSを超える場合は先頭で切り詰める)
    """
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return f"ファイルが見つかりません: {path}"
    except UnicodeDecodeError:
        return f"テキストとして読み取れないファイルです: {path}"

    if len(content) > MAX_READ_CHARS:
        return content[:MAX_READ_CHARS] + "\n...(以降は省略)"
    return content


def search_files(directory: str, keyword: str) -> str:
    """ディレクトリ内の全ファイルから、キーワードを含む行を検索する

    Args:
        directory: 検索対象のディレクトリ
        keyword: 検索したいキーワード

    Returns:
        "ファイル名: 該当行" の形式で見つかった行を並べた文字列。見つからなければその旨を返す
    """
    if not os.path.isdir(directory):
        return f"ディレクトリが見つかりません: {directory}"

    hits = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if keyword in line:
                        hits.append(f"{name}: {line.strip()}")
        except UnicodeDecodeError:
            continue

    return "\n".join(hits) if hits else f"'{keyword}' を含む行は見つかりませんでした。"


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


def run_agent(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = [list_files, read_file, search_files]

    for turn in range(1, MAX_TURNS + 1):
        print(f"\n=== ターン {turn} ===")
        response: ChatResponse = chat(model=MODEL, messages=messages, tools=tools)
        messages.append(response.message)

        if not response.message.tool_calls:
            return response.message.content

        for tc in response.message.tool_calls:
            fn = available_functions.get(tc.function.name)
            if fn is None:
                # 安全策: 存在しないツール名を呼んでもクラッシュさせず継続する
                result = f"不明なツールです: {tc.function.name}"
            else:
                print(f"[ツール実行] {tc.function.name}({tc.function.arguments})")
                result = fn(**tc.function.arguments)
            messages.append(
                {"role": "tool", "tool_name": tc.function.name, "content": str(result)}
            )

    # 安全策: 最大ターン数に達しても終わらない場合
    return "(最大ターン数に達したため打ち切りました。質問を分割するか、モデルを変更してみてください。)"


def main() -> None:
    question = (
        "sample_docs フォルダの中に、APIキーの設定方法についてのメモはありますか?"
        "あれば内容を要約してください。"
    )
    answer = run_agent(question)
    print("\n--- 最終回答 ---")
    print(answer)


if __name__ == "__main__":
    main()
