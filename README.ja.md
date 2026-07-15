*English version: [README.md](README.md)*

# ローカルLLMで作るAIエージェント ハンズオン (1〜2時間 / Python経験者向け)

クラウドAPIを一切使わず、手元のPCだけでAIエージェントを動かします。使うのは [Ollama](https://ollama.com) とオープンウェイトモデル(Qwen2.5)です。

> このハンズオンはDocker上で動くOllama(`docker run ... ollama/ollama`)でも、ネイティブインストールのOllamaでも同じ手順で進められます。すでにDocker版Ollamaが起動していて `qwen2.5:14b-instruct-q4_K_M` が入っている環境を前提にしています。

## この資料のゴール

- 「エージェント = LLM + ツール呼び出しのループ」という仕組みを、フレームワークを使わず自分の手で実装して理解する
- Ollamaのtool calling APIを使い、単発のツール呼び出しからマルチターンのエージェントループまで組む
- 最終的に、ローカルのテキストファイル群に対して質問応答できる「ファイル調査エージェント」を作る
- ローカルLLMエージェントの限界(小さいモデルの信頼性、コンテキスト長など)を体感する

## 前提

- Python 3.10+ が使える
- ターミナル操作に慣れている
- Ollama(ネイティブ or Docker)が起動していて、`qwen2.5:14b-instruct-q4_K_M` など tool calling 対応モデルを取得済みであること(14Bクラスなのである程度メモリに余裕があると快適です。GPUがあればより高速です)

## 全体の流れ (所要時間の目安)

| ステップ | 内容 | 時間 |
|---|---|---|
| 0 | セットアップ(Ollama導入・モデルpull・疎通確認) | 15分 |
| 1 | 単発のツール呼び出し(天気ツール) | 15分 |
| 2 | マルチターン・エージェントループ(電卓ツール) | 20分 |
| 3 | 実践: ローカルファイルを調べるエージェントを自作 | 30分 |
| 4 | (発展) 複数ツール・エラーハンドリング・打ち切り条件 | 15分 |
| 5 | まとめ・次のステップ(LangGraph/CrewAIへの発展) | 10分 |

---

## ステップ0: セットアップ (15分)

### 0-1. Ollamaの起動確認

Docker版Ollamaを使う場合、コンテナが起動しているか確認します。

```bash
docker ps --filter "name=ollama"
```

`STATUS` が `Up ...` になっていればOKです。ネイティブインストールの場合はOllamaアプリ(macOS/Windows)、または `ollama serve`(Linux)で起動してください。

### 0-2. モデルの確認

tool calling(関数呼び出し)に対応したモデルを使います。今回は既に取得済みの **`qwen2.5:14b-instruct-q4_K_M`** を使います。

```bash
docker exec -it <コンテナ名> ollama list
```

`qwen2.5:14b-instruct-q4_K_M` が表示されればOKです。無ければ以下で取得します。

```bash
docker exec -it <コンテナ名> ollama pull qwen2.5:14b-instruct-q4_K_M
```

> 補足: `qwen2.5` はQwen3系のような「思考(thinking)モード」には対応していないため、このハンズオンのコードでは `think=True` を使っていません。より新しいQwen3系モデル(`ollama pull qwen3`)を使う場合は、コード中の `chat()` 呼び出しに `think=True` を足すと、モデルの思考過程も見られます。

### 0-3. Python環境

```bash
python -m venv venv
source venv/bin/activate  # Windowsは venv\Scripts\activate
pip install -r requirements.txt
```

### 0-4. 疎通確認

```bash
python step0_setup_check.py
```

「Ollamaサーバーに接続できました」「モデル応答」が表示されればOKです。

> **つまずきポイント**: `Connection refused` が出る場合はOllamaアプリ/サービスが起動していません。`curl http://localhost:11434` でも確認できます。

---

## ステップ1: 単発のツール呼び出し (15分)

`step1_single_tool.py` を開いてください。

やっていることはシンプルです。

1. Pythonの関数(`get_temperature`)を普通に定義する(型ヒントとdocstringが重要 — これがそのままツールのスキーマになる)
2. `chat()` に `tools=[get_temperature]` として渡す
3. モデルが「ツールを呼びたい」と判断すると、`response.message.tool_calls` に呼び出し内容(関数名・引数)が入って返ってくる
4. こちらでその関数を実際に実行し、結果を `role: "tool"` のメッセージとして会話履歴に追加
5. もう一度 `chat()` を呼ぶと、モデルがツールの結果を踏まえた最終回答を生成する

これが「LLMがツールを選ぶ」→「アプリ側がツールを実行する」→「結果をLLMに戻す」という、AIエージェントの最小単位です。フレームワークが自動でやっている処理を、まず生で書いて体験します。

**実行**: `python step1_single_tool.py`

**演習**: `get_temperature` の隣に `get_conditions`(天気概況)ツールを追加し、`tools=[get_temperature, get_conditions]` にして、「ニューヨークの気温と天気を教えて」に両方答えさせてみましょう。

---

## ステップ2: マルチターン・エージェントループ (20分)

`step2_agent_loop.py` を開いてください。

ステップ1は「ツール呼び出しは1回だけ」という前提でした。実際のタスクは複数ステップの計算・調査が必要になることが多いです。そこで `while True` ループにして、モデルがツール呼び出しをやめるまで繰り返します。

```python
while True:
    response = chat(model=MODEL, messages=messages, tools=[add, multiply])
    messages.append(response.message)
    if response.message.tool_calls:
        for tc in response.message.tool_calls:
            result = available_functions[tc.function.name](**tc.function.arguments)
            messages.append({"role": "tool", "tool_name": tc.function.name, "content": str(result)})
    else:
        break  # ツール呼び出しがなくなったら終了 = 最終回答
```

各ターンで `response.message.content`(発話)を表示するようにしているので、モデルが「まず足し算をして、その結果を掛け算する」と計算を分解しながらツールを呼んでいく様子が見えます(Qwen3系のモデルを使う場合は `think=True` を足すと、より詳細な思考過程 `response.message.thinking` も取得できます)。

**実行**: `python step2_agent_loop.py`(お題: `(11434 + 12341) * 412` をツール経由で計算させる)

**観察ポイント**: なぜLLMに直接計算させず、わざわざツール(電卓)を使わせるのか? → LLMは大きな桁の掛け算を間違えやすいため、正確な処理は外部ツールに委譲するのがエージェント設計の基本です。

> **実例: 引数の検証がないと何が起きるか**
> `qwen2.5:14b-instruct-q4_K_M` でこのスクリプトを実行すると、モデルが `add` と `multiply` を同じターンで並列に呼び出し、`add` の結果が分かる前に `multiply` の引数へ `"__SUM_OF_PREVIOUS_STEP__"` のようなプレースホルダー文字列を入れてしまうことがあります。検証をしないと、Pythonは `"文字列" * 412` を「文字列を412回繰り返す」処理として実行してしまい、エラーにもならず気づきにくい壊れた結果が返ります。
> `add`/`multiply` には `_validate_numbers()` による引数チェックを入れてあり、数値以外が渡された場合はエラーメッセージを作ってモデルに返す(クラッシュさせない)ようにしています。モデルはそのエラーを見て、次のターンで正しい数値を使って呼び直すことができます。これは「ツール呼び出しの引数は信用せず、必ず検証してから実行する」というエージェント設計の重要な原則です。

---

## ステップ3: 実践 — ローカルファイル調査エージェント (30分)

ここからが本番です。`step3_file_agent_starter.py` に、TODOを埋める形で以下のツールを実装します。

- `list_files(directory: str) -> str`: 指定ディレクトリのファイル一覧を返す
- `read_file(path: str) -> str`: ファイルの中身を返す(長すぎる場合は先頭N文字に切り詰める)
- `search_files(directory: str, keyword: str) -> str`: ディレクトリ内のファイルからキーワードを含む行を検索する

これらをエージェントループに渡すと、「`sample_docs/` フォルダの中にAPIキーの設定方法についてのメモはありますか?あれば内容を要約して」のような質問に、モデル自身が「まず一覧を見る→怪しいファイルを検索→中身を読む→要約する」と多段階で行動できるようになります。

完成版は `step3_file_agent_solution.py` にあるので、詰まったら参照してください。

**実行**: `python step3_file_agent_solution.py`(`sample_docs/` にサンプルのメモを3つ用意しています)

**演習**: `sample_docs/` に自分でファイルを追加し、質問を変えて試してみましょう。

> **実例: パスのハルシネーション**: 質問文が曖昧だと、モデルが実在しないパス(例: `/filepath/sample_docs`)を思いつくことがあります。ツール側でディレクトリの存在チェックをしておけば、エージェントはクラッシュせず、嘘の回答も作らずに「パスが違うようです」と正直に聞き返せます。質問文に `sample_docs`(相対パス、カレントディレクトリ直下)と明記すると安定しやすくなります。

---

## ステップ4 (発展): 安全装置を入れる (15分)

`step3_file_agent_solution.py` には以下の安全策を入れています。実務で使うなら必須の考え方です。

- **最大ループ回数の制限**: 無限ループ・無限ツール呼び出しを防ぐため `MAX_TURNS` で打ち切る
- **不明なツール名のハンドリング**: モデルが存在しないツール名を呼んだ場合にエラーで落ちず、「不明なツール」という結果を返して継続する
- **出力の切り詰め**: `read_file` はファイル全体を返すとコンテキスト長を圧迫するため、先頭数千文字に制限する
- **書き込み系ツールの確認**: もし `write_file` のような破壊的操作をツール化する場合は、実行前に人間の承認を挟む(human-in-the-loop)のが安全
- **引数の検証**: `step2_agent_loop.py` の `add`/`multiply` で実演した通り、モデルが渡す引数の型は信用しない。数値であるべき引数に文字列(プレースホルダー等)が来ることがあり、検証せずに計算すると気づきにくい壊れた結果になる

**ディスカッション**: 8B程度の小さいモデルはツール呼び出しの判断を誤ったり、同じツールを無駄に繰り返し呼んだりします。これをどう緩和するか(プロンプトで手順を明示する、ツール数を絞る、大きいモデルに切り替える等)を参加者同士で話してみましょう。

---

## まとめ・次のステップ (10分)

今日書いたのは「LLM + ツール呼び出しのforループ」という、あらゆるエージェントフレームワークの内部にある最小構成です。これが理解できていると、フレームワークが何を肩代わりしてくれているのかが分かるようになります。

次のステップとしておすすめの方向性です。

- **LangGraph**: 状態遷移・リトライ・チェックポイントを扱う本格的なエージェントを組みたい場合
- **CrewAI**: 「役割(role)」を持つ複数エージェントを協調させるマルチエージェントを、比較的少ないコードで試したい場合
- **モデルのスケールアップ**: より複雑な判断をさせたい場合、Qwen3 30B-A3B(MoE)やLlama 3.3 70Bなど、より大きいモデルの方が計画能力が高い
- **ハイブリッド構成**: 軽量なタスクはローカルモデル、重要な判断だけクラウドのフロンティアモデルに投げる構成も実務では一般的

## 参考リンク

- [Ollama Tool calling 公式ドキュメント](https://docs.ollama.com/capabilities/tool-calling)
- [Ollama公式ブログ: Tool support](https://ollama.com/blog/tool-support)
