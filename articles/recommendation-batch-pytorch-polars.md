---
title: "レコメンドモデルの学習・推論バッチを高速化した7つの工夫"
emoji: "⚡"
type: "tech"
topics: ["bigquery", "polars", "pytorch", "機械学習", "レコメンド"]
published: false
publication_name: "dmmdata"
---

:::message
この記事は **DMM Data Blog Advent Calendar** 2日目の記事です。
:::

## はじめに
DMM.com のデータサイエンス&AIグループで、レコメンドシステムの開発を担当している寺井です。

複数サービスの行動ログを使う推薦モデルで、学習とユーザ埋め込みの生成に時間がかかっていました。データの準備から推論結果の保存までを見直した結果、ユーザ埋め込みの生成は約8時間から約1時間に、学習は約10時間から約3時間に短縮できました。

この記事では、そのために行った具体的な工夫を、バッチ処理の流れに沿って紹介します。

1. EXPORT DATA による事前の書き出し：学習前に BigQuery で行動系列を作り、GCS に Parquet として書き出す
2. Polars での読み込みとメモリ保持：Parquet を Polars でまとめて読み込み、メモリ上に保持する
3. アイテム特徴量の GPU gather：アイテム特徴量をコンテンツ単位のテーブルにして GPU に置き、collate の処理を減らす
4. サービス別系列の書き戻し：サービス別に処理した系列を全体系列へ戻す処理を、ループからベクトル演算に変える
5. DDP と buffer の同期：複数 GPU で学習し、特徴量テーブルを rank 間で転送しないようにする
6. 推論の混合精度と設定変更：`bfloat16` と `inference_mode()` で推論し、バッチサイズと worker 数を増やす
7. 推論と保存の並行化：BigQuery への書き込みを別スレッドに移し、推論と並行して進める

前提は次のとおりです。

- モデル：Two-Tower 構成。User Tower では、複数サービスをまたいだ行動系列を Transformer でエンコードする。
- 入力：ユーザごとに、全サービスをまとめた行動系列と、サービス別の部分系列を持つ
- データ規模：ユーザ埋め込みの生成では、約1,100万ユーザ分、合計約11億件の行動ログを処理する
- 実行環境：データは BigQuery にあり、学習と推論は Vertex AI の GPU ジョブで実行する

User Tower に RMSNorm や RoPE などを取り入れた改善は、以前の記事[^1]で紹介しました。

## 1. EXPORT DATA による事前の書き出し

当初は、学習ジョブの中で BigQuery Storage Read API を使い、イベント単位の行動ログテーブルをそのままメモリに読み込んでいました。Storage Read API は大量のデータを速く取得できる API で、以前の記事[^2]でも使っています。ただし、イベント単位の行動ログをすべてメモリに載せ、Python 側でユーザごとの系列に組み立てる構成では、RAM の使用量が大きくなっていました。

その後、取得したデータをローカルの Parquet に逐次書き出し、メモリに載せずに処理する形に変えました。それでも、ジョブの中で取得する構成には次の問題が残りました。

- GPU を確保した状態でデータの取得を待つため、取得時間も GPU の課金時間に含まれる
- 同じ入力で実験をやり直すときも、取得と変換を繰り返す
- GPU のコンテナから BigQuery へ認証する必要がある

そこで、大量の行動ログは BigQuery で学習用の形に加工し、GCS に Parquet として書き出す構成にしました。系列テーブルは日次で作り直しているため、Parquet に書き出しておくと、その実行の入力をファイルとして固定できます。再学習や調査でも同じデータを使えます。

```mermaid
flowchart LR
    BQ[BigQuery で系列を構築] -->|EXPORT DATA| GCS[GCS の分割 Parquet]
    GCS -->|並列ダウンロード| Local[ローカルディスク]
    Local -->|Polars で読み込み| DF[メモリ上の DataFrame]
    DF --> Dataset[Dataset / DataLoader]
    Dataset --> GPU[GPU で学習・推論]
```

BigQuery 側では、ユーザごとの行動を時系列順の配列にまとめます。全サービスをまとめた系列とサービス別の部分系列を作り、1ユーザを1行として保持します。部分系列には全体系列のどの位置に対応するかも保存します。

この形にしておくと、Python 側でイベントをユーザごとに集約し直す処理が不要です。ユーザ内の順序も配列として確定しているため、ファイルの分割境界をまたいで行動系列を再構築する必要がありません。

書き出しには `EXPORT DATA` を使いました。次は SQL の主要部分です。

```sql
EXPORT DATA OPTIONS (
  uri = 'gs://example-bucket/training-events/*.parquet',
  format = 'PARQUET',
  compression = 'SNAPPY',
  overwrite = true
) AS (
  SELECT *
  FROM `example_project.example_dataset.user_events`
  ORDER BY user_id
);
```

Parquet は配列を含むデータを保存でき、圧縮も使えます。BigQuery はワイルドカードを指定した URI へ複数ファイルで書き出せます。出力ファイルのサイズや数は固定せず、読み込み側でまとめて扱う構成にしました。[^3]

転送する前にデータを絞ることも、この段階で行っています。学習用のデータは正例を持つ対象ユーザに限定し、推論用のデータは全対象ユーザを残します。正例マップやコンテンツ頻度の集計も BigQuery 側で済ませ、学習プロセスが必要な結果を読み込むようにしました。

## 2. Polars での読み込みとメモリ保持

GCS からは `transfer_manager.download_many_to_path()` で並列にダウンロードし、ローカルディスクにそろえてから Polars で読み込みます。

pandas ではなく Polars を使っているのは、読み込みの速さとメモリ効率のためです。Polars は Apache Arrow の列指向フォーマットでデータを保持するため、行動系列のようなリスト列も連続したバッファにまとめて持てます。pandas ではリスト列の値が行ごとの Python オブジェクトになるため、約1,100万ユーザ分の系列では、行数とリスト列の数を掛けた数だけオブジェクトができます。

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

`read_parquet` はディレクトリを入力に取れます。読み込みの並列化はデフォルトの `parallel="auto"` に任せています。[^4]

今回の構成では、読み込んだデータをメモリ上に保持して Dataset から参照します。DataLoader の各 worker が行うのは、メモリ上の系列からバッチを構築する処理です。学習ループ中に Parquet を繰り返し読む構成にはしていません。

保持するデータは、ID や系列内の位置を `Int32`、価格などを `Float32` にそろえています。各値が型の範囲に収まることを前提に、配列の要素を64bitのまま保持する場合よりメモリを減らしました。

こうして、BigQuery での加工、ファイル転送、メモリへの読み込みを学習前に済ませます。次に残った問題は、メモリ上のデータから GPU の入力を作る処理でした。

## 3. アイテム特徴量の GPU gather

ユーザの行動系列には、コンテンツ ID、行動種別、サービス種別に加え、シリーズ、キーワード、メーカー、価格などのアイテム特徴量を使っています。

当初は、バッチをまとめる collate 処理の中で、各イベントのコンテンツ ID から Python の辞書を引いていました。特徴量ごとに値を取り出し、小さな Tensor を作り、可変長の特徴量を連結していました。これを全体系列と3つのサービス別系列に対して繰り返していたため、CPU の入力構築が重くなっていました。

DataLoader の worker 数を増やしても、この処理量自体は残ります。そこで、アイテム由来の特徴量が `content_idx` から決まることに着目しました。

変更後は、起動時に全コンテンツ分の生の特徴量をテーブル化して GPU に配置します。collate では主に `content_idx`、`action_idx`、`service_type_idx` の系列を作り、モデル側で `content_idx` を使って特徴量を gather します。これに加え、padding の mask や部分系列を元に戻す index を渡します。

| 処理 | 変更前 | 変更後 |
|---|---|---|
| アイテム特徴量の準備 | 各バッチの各イベントで辞書を引く | 起動時にコンテンツ単位でテーブル化 |
| collate | 特徴量の取得・Tensor 化・系列の padding | イベント由来の系列と mask・index を構築 |
| モデル入力の補完 | CPU で作った特徴量を転送 | GPU 上で特徴量テーブルを参照 |

このテーブルに保持するのは、埋め込み前のカテゴリ ID や連続値です。学習済みの埋め込みをキャッシュすると重み更新への追従が必要ですが、生の特徴量は同じ学習実行内で再利用できます。Embedding や射影層は、参照した生の値に対して毎回計算します。

バッチごとの gather は残るものの、同じアイテムの特徴量を Python で何度も取り出して Tensor 化する処理を減らせました。学習と推論が同じ入力経路を使うため、両方に適用できます。

## 4. サービス別系列の書き戻し

もう1つ重かったのが、サービス別に処理したトークンを全体系列の位置へ戻す処理です。

旧実装では、サービスごとにバッチの行を Python の `for` で回して書き戻していました。バッチサイズが8,192、サービス数が3なら、1バッチで約2.5万回の行単位の処理になります。

変更後は、全体系列の `[B, L, D]` を `[B * L, D]` に平坦化します。バッチ内の行番号を `b`、系列内の位置を `p` とすると、書き戻す位置は `b * L + p` で求められます。

1サービス分の処理の要点は、次のようになります。

```python
B, L, D = global_tokens.shape
flat = global_tokens.clone().reshape(B * L, D)

batch_offsets = (torch.arange(B, device=global_tokens.device) * L).unsqueeze(1)
valid = service_attention.bool() & (restore_index >= 0)
flat_indices = (restore_index + batch_offsets)[valid]

flat[flat_indices] = service_tokens[valid].to(flat.dtype)
restored = flat.reshape(B, L, D)
```

サービス単位の処理は残しつつ、ユーザごとのループをまとめました。細かい Tensor 操作の呼び出しを減らし、バッチ全体で書き戻せる形にしています。

この入力構築と scatter の改善を合わせた実行では、学習が約10時間から3時間、ユーザ埋め込みの生成が約4時間から1時間になりました。変更した処理については、旧ループとの一致と、特徴量を明示的に渡す経路と gather する経路の出力が一致することをユニットテストで確認しています。

## 5. DDP と buffer の同期

学習では、`torchrun` と DistributedDataParallel（DDP）で複数 GPU を使います。各プロセスが担当するデータを sampler で分け、モデルの勾配を同期する構成です。今回のモデルでは独自の学習メソッドを使っていたため、その処理を `forward()` として公開するラッパーを用意しました。

特徴量テーブルを GPU 上に置く変更に合わせて、DDP の buffer 同期も調整しています。

`register_buffer(..., persistent=False)` の `persistent` は、`state_dict` への保存を制御する設定です。DDP の buffer broadcast を無効にする設定とは別なので、巨大な特徴量テーブルの転送を避けるために `broadcast_buffers=False` を指定しました。[^5]

この設定は、各 rank で同じ特徴量テーブルを構築し、今回の buffer に学習中の同期が必要な状態を持たせていないことを前提にしています。

## 6. 推論の混合精度と設定変更

ユーザ埋め込みの生成では、混合精度を使っています。A100 上で `bfloat16` の autocast と `inference_mode()` を組み合わせています。autocast が対象の演算を低精度で実行し、`inference_mode()` が勾配計算に関する管理処理を省きます。[^6][^7]

```python
model.eval()

with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    embeddings = model.encode_user(batch_user)

embeddings = embeddings.float().cpu().numpy()
```

保存する埋め込みは fp32 に戻しています。あわせて推論のバッチサイズを4,096から8,192へ、DataLoader の worker 数を4から8へ変更しました。

## 7. 推論と保存の並行化

推論結果は一定数のバッチごとに BigQuery へ保存します。当初は、そのたびにロードジョブの完了を待っていました。保存中は次のバッチの推論も止まります。

そこで、書き込みを `ThreadPoolExecutor(max_workers=1)` に渡し、次のバッチを推論できるようにしました。

```mermaid
sequenceDiagram
    participant Main as 推論処理
    participant Writer as 保存スレッド
    Main->>Main: 保存単位まで推論結果を蓄積
    Main->>Writer: BigQuery への保存を依頼
    par 次の保存単位を準備
        Main->>Main: 次のバッチを推論
    and 保存を実行
        Writer->>Writer: ロードジョブの完了待ち
    end
    Main->>Writer: 次の保存依頼前に結果を回収
```

保存要求を渡す前に、前回の Future の `result()` を呼びます。こうすることで、保存の順序を保ち、書き込みが追いつかないときに待機できます。保存時の例外もここで推論側へ伝わります。終了時には最後の Future を回収し、端数の結果も保存します。

書き込みを別スレッドに移すだけでなく、待機する位置も決めておくことで、未完了の保存を増やし続けずに推論と I/O を重ねられます。

混合精度や推論設定、この非同期保存などを合わせた変更で、ユーザ埋め込みの生成は約8時間から4時間になりました。

## おわりに

各工夫を適用した段階と、実行時間の変化は次のとおりです。

| 段階 | 主な変更 | 対応する工夫 | ユーザ埋め込み生成 | 学習 |
|---|---|---|---:|---:|
| 1 | 混合精度・推論設定・非同期保存など | 6、7 | 約8時間 → 約4時間 | — |
| 2 | 特徴量の GPU gather・scatter の改善など | 3〜5 | 約4時間 → 約1時間 | 約10時間 → 約3時間 |

各行は、その段階でまとめて適用した変更の結果です。表の「—」は、この記事で比較していない項目です。2段階目の比較では、学習は A100 80GB × 4 の DDP 構成、ユーザ埋め込みの生成は1 GPU で計算しています。工夫1と2で扱うデータ読み込みの変更は、この2段階とは別に行ったもので、表の比較には含めていません。

今回の改善では、Parquet を用意して読み込みを済ませた後にも、CPU のバッチ構築や GPU 上の細かい書き戻し、結果の保存待ちが残っていました。特に、同じアイテム特徴量をイベントごとに構築していた処理は、学習と推論の両方に効果がある改善点でした。

入力データをどの形で渡すか、繰り返す処理をどこまで事前計算できるか、計算と I/O をどこで重ねるかまで含めて見直すことが、今回のバッチ高速化につながりました。

[^1]: Grok-based Transformer の構成要素を取り入れて Two-Tower モデルを改善する: https://zenn.dev/dmmdata/articles/grok-based-transformer-tuning
[^2]: BigQueryStorageAPIで高速にデータを取得する: https://zenn.dev/dmmdata/articles/bigquery-storage-api
[^3]: BigQuery のデータエクスポート: https://docs.cloud.google.com/bigquery/docs/exporting-data
[^4]: Polars `read_parquet`: https://docs.pola.rs/api/python/stable/reference/api/polars.read_parquet.html
[^5]: PyTorch DistributedDataParallel: https://docs.pytorch.org/docs/2.12/generated/torch.nn.parallel.DistributedDataParallel.html
[^6]: PyTorch Automatic Mixed Precision: https://docs.pytorch.org/docs/2.12/amp.html
[^7]: PyTorch `inference_mode`: https://docs.pytorch.org/docs/2.12/generated/torch.autograd.grad_mode.inference_mode.html
