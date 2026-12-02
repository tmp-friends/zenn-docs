---
title: "レコメンドモデルのバッチ処理を高速化した6つの工夫"
emoji: "⚡"
type: "tech"
topics: ["機械学習", "レコメンド", "bigquery", "polars", "pytorch"]
published: true
publication_name: "dmmdata"
---

この記事は DMM Data Blog Advent Calendar 2日目の記事です。

## はじめに
DMM.com のデータサイエンス&AIグループで、レコメンドシステムの開発を担当している寺井です。

レコメンドモデルのバッチ実装を行っていた際に、学習と推論（ユーザ埋め込みの生成）に時間がかかっていました。
時間がかかる理由として、このレコメンドバッチは複数サービスにまたがった行動ログを扱うので、データ量が非常に多かったためです。

データの準備から推論結果の保存までを見直した結果、
- 学習: 約32時間（推定）→ 約3時間
- ユーザ埋め込みの生成: 約8時間 → 約1時間

と短縮できました。

この記事では、そのために行った具体的な工夫を、バッチ処理の流れに沿って紹介します。

| # | 工夫 |
|---|---|
| 1 | BigQuery で系列を作り、Parquet に書き出す |
| 2 | Parquet を Polars でまとめて読み込む |
| 3 | アイテム特徴量を GPU 上に置いて使い回す |
| 4 | DDP で学習を4 GPU に分散する |
| 5 | AMP（bf16）を使い、推論のバッチサイズを増やす |
| 6 | BigQuery への保存を推論と並行させる |

前提は次のとおりです。

- モデル: Two-Tower 構成。User Tower では、複数サービスをまたいだ行動系列を Transformer でエンコードする。[^1]
- 実行環境: データは BigQuery にあり、学習と推論は Vertex AI の GPU ジョブで実行する。[^2]

## 1. BigQuery で系列を作り、Parquet に書き出す

当初は BigQuery Storage Read API を使い、行動ログテーブルをそのまま VM の RAM に読み込もうとしました。[^3]
しかし、行動ログをすべて RAM に載せてから Python 側でユーザごとの系列に整形する構成では、整形に時間がかかるうえ、RAM の使用量も大きくなりすぎるという問題がありました。

そこで、ユーザごとの系列への整形は BigQuery 上で済ませ、その結果を GCS に Parquet として書き出す構成に変えました。

```mermaid
flowchart LR
    BQ[BigQuery で系列に整形] -->|EXPORT DATA| GCS[GCS の分割 Parquet]
    GCS -->|並列ダウンロード| Local[ローカルディスク]
    Local -->|Polars で読み込み| DF[RAM 上の DataFrame]
    DF --> Dataset[Dataset / DataLoader]
    Dataset --> GPU[GPU で学習・推論]
```

重い集計を BigQuery 側で行うので、Python で整形するより速く処理できます。また、生の行動ログを読み込んで Python で整形する必要がなくなり、RAM の使用量も抑えられます。
副次的な効果として、書き出した Parquet は実行ごとの入力データとして残るため、同じデータでの再学習や後からの調査にも使えます。

Parquet の書き出しには BigQuery の `EXPORT DATA` を使いました。`EXPORT DATA` はワイルドカードを指定した URI へ複数ファイルで書き出せます。[^4]

```sql
EXPORT DATA OPTIONS (
  uri = 'gs://example-bucket/training-events/*.parquet',
  format = 'PARQUET',
  compression = 'SNAPPY',
  overwrite = true
) AS (
  SELECT *
  FROM `example_project.example_dataset.user_sequences`  -- ユーザごとの系列に整形済みのテーブル
  ORDER BY user_id
);
```

書き出しには時間がかかるかと思っていましたが、BigQuery 側で並列に処理されるため、10分かからずに完了しました。

## 2. Parquet を Polars でまとめて読み込む

GCS からの転送には、Cloud Storage の `transfer_manager.download_many_to_path()` を使います。バケット、対象ファイル名の一覧、保存先ディレクトリを渡すと、複数ファイルを並列にダウンロードできます。

Polars での読み込みには `read_parquet` を使います。ディレクトリをそのまま指定し、読み込みの並列化はデフォルトの `parallel="auto"` に任せています。

```python
from pathlib import Path

import polars as pl


def load_user_events(parquet_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(parquet_dir).with_columns(
        pl.col("global_content_idxs").cast(pl.List(pl.Int32)),
        pl.col("global_action_idxs").cast(pl.List(pl.Int32)),
        pl.col("global_sales_prices").cast(pl.List(pl.Float32)),
    )
```

こうして、BigQuery での整形、ファイル転送、RAM への読み込みを学習前に済ませます。次に残った問題は、RAM 上のデータから GPU の入力を作る処理でした。

## 3. アイテム特徴量を GPU 上に置いて使い回す

ユーザの行動系列には、シリーズ、キーワード、価格などのアイテム特徴量を使っています。これらはアイテムごとに決まり、同じ学習実行内で再利用できる値です。

当初は、複数ユーザ分のデータをミニバッチにまとめるたびに、CPU 上でアイテム ID から Python の辞書を引き、特徴量を取り出して Tensor を作っていました。同じアイテムが何度も登場するため、この取得・Tensor 化も繰り返すことになっていました。

そこで、起動時に全アイテム分の特徴量を一度だけテーブル化し、GPU 上に配置しました。モデルには、ユーザの行動系列に含まれるアイテム ID や行動種別などを渡し、必要なアイテム特徴量は GPU 上のテーブルからまとめて参照します。これにより、CPU で同じ特徴量を何度も取得・Tensor 化する処理を減らしました。

また、モデルの計算に残っていたユーザごとの Python ループも、バッチ全体をまとめて扱う Tensor 演算に置き換えました。細かな演算の呼び出しを減らし、GPU でまとめて処理できる形にしています。

## 4. DDP で学習を4 GPU に分散する

学習を複数 GPU に分散させました。PyTorch の DistributedDataParallel（DDP）を使い、1台の VM 上で A100 80GB × 1 の構成から × 4 の構成へ移行しています。

### プロセスの起動とデータの分担

DDP では GPU ごとに学習プロセスを立て、各プロセスが同じモデルのコピーで異なるミニバッチを処理します。逆伝播で求めた勾配は GPU 間で集約・平均され、各プロセスはその勾配でモデルを更新します。[^5]

プロセスの起動には `torchrun` を使います。`--nproc_per_node=4` を指定すると、1台の VM で4つの学習プロセスが起動します。各プロセスは VM 内での番号 `LOCAL_RANK` に対応する GPU を使い、プロセス間の通信には NCCL を使っています。

GCS からのダウンロードは `local_rank == 0` のプロセスだけが行います。4つのプロセスがそれぞれダウンロードすると、同じファイルを同時に書き込んだり、書き込み途中のファイルを読み込んだりするおそれがあるためです。ほかのプロセスは `dist.barrier()` でダウンロードの完了を待ってから、同じローカルファイルを読み込みます。

学習データは `DistributedSampler` などの sampler で各プロセスに重複なく割り当てます。epoch の開始時に `set_epoch()` を呼び、epoch ごとに並びを変えています。

### 独自の学習メソッドを forward で呼ぶ

今回のモデルは、順伝播と複数の損失計算をまとめた独自メソッドで学習します。DDP の同期処理は `forward()` の呼び出しに合わせて準備されるため、このメソッドを直接呼ぶと、勾配が正しく同期されないおそれがあります。そこで、`forward()` からこのメソッドを呼ぶ薄いラッパーを用意しました。

```python
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class _TrainStepModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, **kwargs):
        return self.model.forward_train_target_service_with_aux(**kwargs)


train_model = DDP(
    _TrainStepModel(model),
    device_ids=[local_rank],
    static_graph=True,  # バッチに含まれないサービスの埋め込みなど、使われないパラメータがあるため
    broadcast_buffers=False,
)
```

学習ループでは `train_model(...)` を呼ぶだけで、既存の損失計算をそのまま使いながら、勾配の同期を DDP に任せられます。

::::details 特徴量テーブルの同期を止める

DDP は勾配だけでなく、モデルが持つ buffer も GPU 間でそろえようとします。buffer とは、BatchNorm の統計量のように、勾配では更新しないもののモデルの一部として持つ Tensor です。DDP はデフォルトで、各 `forward()` の開始時に rank 0 の GPU にある buffer を、ほかの GPU へコピー（broadcast）します。[^6]

工夫3の特徴量テーブルも、モデルに持たせるために buffer として登録しています。

```python
self.register_buffer("item_feature_table", table, persistent=False)
```

そのため、何も指定しないと、大きな特徴量テーブルが毎ステップ GPU 間で転送されてしまいます。

そこで DDP に `broadcast_buffers=False` を指定し、この転送を止めました。各 GPU は起動時に同じデータから同じテーブルを作るので、転送しなくても中身は最初からそろっています。この設定は特徴量テーブル以外の buffer にも効きますが、今回のモデルについては止めても問題ない構成でした。

なお、上のコードの `persistent=False` は、モデルの保存データ（`state_dict`）にこのテーブルを含めないための指定です。テーブルは起動時に作り直せるので、保存対象から外しています。

::::

## 5. AMP（bf16）を使い、推論のバッチサイズを増やす

混合精度（AMP: Automatic Mixed Precision）は、演算に応じて bfloat16（bf16）などの低精度と fp32 を使い分ける仕組みです。
PyTorch では `autocast` で有効にでき、学習と推論の両方で使えます。[^7] 今回は両方に AMP（bf16）を適用し、推論ではあわせて、勾配計算まわりの設定やバッチサイズなども見直しました。

### 学習での設定

学習コードでは、AMP で使う精度をデフォルトで bf16 にしています。順伝播と損失計算を `autocast` の中で行い、逆伝播とパラメータ更新はその外で行います。

### 推論での設定

推論（ユーザ埋め込みの生成）では、A100 上で AMP（bf16）と `inference_mode()` を組み合わせています。`inference_mode()` を使うと、逆伝播に備えた中間結果の保持など、勾配計算のための管理処理が省かれます。

```python
model.eval()

with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    embeddings = model.encode_user(batch_user)

embeddings = embeddings.float().cpu().numpy()
```

計算は bf16 で行いますが、保存する埋め込みは `.float()` で fp32 に戻しています。

これらの変更で推論時の VRAM 使用量が減り、余裕ができたため、推論のバッチサイズを4,096から8,192へ増やしました。あわせて、DataLoader の worker 数を4から8へ増やしています。

## 6. BigQuery への保存を推論と並行させる

ユーザ埋め込みは、GPU で計算したあと BigQuery に保存します。全ユーザ分の結果を RAM に残すと大きくなるため、一定数のバッチごとに結果をまとめて書き込んでいます。

当初は、推論のループの中で BigQuery への書き込みを行い、データの取り込み処理（ロードジョブ）が終わるまで待っていました。その間は次のバッチの推論が始まらず、GPU の計算が止まっていました。

### 保存を別スレッドに任せる

推論を進めるメインの処理とは別に保存専用のスレッドを1つ用意し、BigQuery への送信と完了待ちをそちらに任せました。スレッドの管理には、Python 標準ライブラリの `ThreadPoolExecutor(max_workers=1)` を使っています。

推論側は、結果が保存単位までたまったらそのデータを保存用スレッドに渡し、すぐに次のバッチの推論へ進みます。保存用スレッドがロードジョブの完了を待つ間も、GPU は次の結果を計算できます。

```mermaid
sequenceDiagram
    participant Main as 推論処理
    participant Writer as 保存用スレッド
    participant BQ as BigQuery
    Main->>Main: 保存単位まで推論結果を蓄積
    Main->>Writer: 結果の保存を依頼
    Writer->>BQ: ロードジョブを開始
    par 次の結果を計算
        Main->>Main: 次のバッチを推論・蓄積
    and 保存の完了待ち
        BQ-->>Writer: ロードジョブ完了
    end
    Main->>Writer: 前の保存の完了を確認
    Writer-->>Main: 保存結果
    Main->>Writer: 次の結果の保存を依頼
```

### 次の保存依頼の前に完了を確認する

`submit()` で保存を依頼すると、その処理の完了と結果を受け取るための `Future` が返ります。この `Future` を保持しておき、次の保存単位がたまった時点で `Future.result()` を呼びます。保存が終わっていればすぐに返り、まだ保存中ならここで待ちます。保存処理で例外が起きた場合も、この呼び出しで推論側に伝わります。[^8]

```python
from concurrent.futures import ThreadPoolExecutor

buffer = []
with ThreadPoolExecutor(max_workers=1) as executor:
    pending_future = None
    for batch_idx, batch in enumerate(loader, 1):
        buffer.append(encode(batch))
        if batch_idx % save_interval == 0:
            if pending_future is not None:
                pending_future.result()  # 前回の保存の完了を確認する
            pending_future = executor.submit(save_to_bigquery, buffer)
            buffer = []

    if pending_future is not None:
        pending_future.result()
    if buffer:
        save_to_bigquery(buffer)
```

この順序にすると、未完了の保存は常に1件までになります。RAM に載る結果も、保存中の1件と蓄積中の1件に限られます。保存が推論より遅い場合は推論側がこの地点で待つため、保存待ちのデータがたまり続けることもありません。

推論の終了時には、最後に依頼した保存の完了を確認し、保存単位に満たない残りの結果があればそれも書き込んでから処理を終えます。

## 実行時間の前後比較

各工夫を適用した段階と、実行時間の変化は次のとおりです。
工夫1と2については前後比較を行っていないので、以下の表には含まれていません。

| 段階 | 主な変更 | 対応する工夫 | 学習 | ユーザ埋め込み生成 |
|---|---|---|---:|---:|
| 1 | DDP（A100 × 1 → A100 × 4） | 4 | 約32時間（推定） → 約10時間 | - |
| 2 | AMP（bf16）・推論設定・非同期保存など | 5、6 | - | 約8時間 → 約4時間 |
| 3 | 特徴量の GPU 再利用・Tensor 演算化など | 3 | 約10時間 → 約3時間 | 約4時間 → 約1時間 |

※ 段階1の変更前の学習時間は、学習が遅すぎて途中で打ち切ったため、1 epoch あたりの実測時間から逆算した推定値です。

## おわりに

この記事では、レコメンドモデルの学習・推論バッチを高速化するために行った6つの工夫を紹介しました。学習は約32時間（推定）から約3時間に、ユーザ埋め込みの生成は約8時間から約1時間に短縮できています。

振り返ると、DDP で GPU を4枚に増やした効果は大きかったものの、それだけでは GPU を待たせる時間が残っていました。CPU でのミニバッチの作成（工夫3）、BigQuery への保存の完了待ち（工夫6）がその例です。
特に工夫3では、DDP 導入後の学習時間をさらに約3分の1に縮められました。バッチが遅いと感じたときは、GPU を増やすだけでなく、GPU が何を待っているかも確かめるのも重要だと感じました。

今回は試せていない工夫もあるので、それらも今後の高速化の余地として検討していきたいと思います。

## 参考資料

- [Hugging Face Transformers: Optimization Overview](https://huggingface.co/docs/transformers/main/optimization_overview)

[^1]: [Grok-based Transformer の構成要素を取り入れて Two-Tower モデルを改善する](https://zenn.dev/dmmdata/articles/grok-based-transformer-tuning)
[^2]: [Vertex AI PipelinesによるMLバッチ基盤の運用](https://developersblog.dmm.com/entry/2025/12/19/113000)
[^3]: [BigQueryStorageAPIで高速にデータを取得する](https://zenn.dev/dmmdata/articles/bigquery-storage-api)
[^4]: [BigQuery のデータエクスポート](https://docs.cloud.google.com/bigquery/docs/exporting-data)
[^5]: [PyTorch Distributed Data Parallel: Internal Design](https://docs.pytorch.org/docs/2.12/notes/ddp.html#internal-design)
[^6]: [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.12/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel)
[^7]: [PyTorch Automatic Mixed Precision](https://docs.pytorch.org/docs/2.12/amp.html)
[^8]: [Python concurrent.futures（ThreadPoolExecutor、Executor.submit、Future.result）](https://docs.python.org/3.12/library/concurrent.futures.html)
