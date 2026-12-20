---
title: "Embedding 日次安定化の検証"
emoji: "🧭"
type: "tech"
topics: ["機械学習", "レコメンド", "embedding", "lightgbm"]
published: false
publication_name: "dmmdata"
---

この記事は DMM Data Blog Advent Calendar 2026 の23日目の記事です。

## はじめに

DMM.com のデータサイエンス&AIグループで、レコメンドシステムの開発を担当している寺井です。

RecSys'25 で Netflix が提案していた手法[^1]を参考に、日次再学習でずれた Embedding の座標系を揃えると、Reranking モデルの精度がどう変わるかを検証しました。

オフライン評価では、収益を加味したランキング指標 `revenue_dcg@10` が **8.38% 改善**しました。

## 背景

DMM のレコメンドシステムは、候補を絞り込んでから並び順を決める構成[^2]です。

![2-stage レコメンドシステムの構成図](/images/embedding-daily-stabilization/2stage-archetecture.png)
*構成図*

- **1st-stage (Retrieval):** Embedding の類似度などを使い、全アイテムからユーザごとの候補を絞り込みます。
- **2nd-stage (Reranking):** 候補アイテムを Reranking モデルで並べ替えます。ユーザとアイテムの Embedding は PCA で圧縮し、特徴量の一部として使っています。

Embedding を生成する Retrieval モデルは毎日学習し直しています。一方、Reranking では学習時と推論時で別の日の Embedding を使います。その間に Embedding の座標系がずれると、Reranking モデルに渡す特徴量の意味が変わってしまいます。

例えば、Retrieval モデルの再学習で、ユーザとアイテムの Embedding の1次元目と2次元目が入れ替わったとします。

| | ユーザ | アイテム | 内積 |
|---|---|---|---:|
| 再学習前 | $(2, 1)$ | $(3, 4)$ | $2 \times 3 + 1 \times 4 = 10$ |
| 再学習後 | $(1, 2)$ | $(4, 3)$ | $1 \times 4 + 2 \times 3 = 10$ |

内積はどちらも10ですが、ユーザの1次元目は $2$ から $1$ に変わります。
Reranking モデルとして用いている LightGBM が「1次元目が $1.5$ より大きいか」で分岐していれば、同じユーザでも判定が変わってしまいます。

## Embedding の安定化手法と実装

そこで、Netflix が RecSys ’25 で発表した **Orthogonal Low Rank Embedding Stabilization（OLRES）** を使いました。ユーザとアイテムの内積を保ちながら、次の2段階で日付間の座標系を揃えます。

### 1. Low Rank SVD で当日の座標軸を決める

ユーザ $m$ 人とアイテム $n$ 件の Embedding を、それぞれ行列 $U, V$ に1行ずつ並べます。各行は $d$ 次元です。

全組み合わせのスコア行列 $UV^\top$ を作ると、要素数は $m \times n$ になります。そこで $U = Q_U R_U$、$V = Q_V R_V$ と薄い QR 分解をして、中央の **$d \times d$ の行列だけ**を特異値分解（SVD）します。

![スコア行列 UVᵀ を3つの行列の積で表し、中央の d × d の行列だけを SVD する](/images/embedding-daily-stabilization/low-rank-svd.png)
*スコア行列の分解と SVD の対象*

今回は $d = 256$ なので、分解するのは $256 \times 256$ の行列です。図の中央にある $R_U R_V^\top$ を $PSW^\top$ と分解し、特異値の平方根をユーザ側とアイテム側に分けると、元の内積を保ったまま、特異値の大きい順に軸を並べられます。

$$
UV^\top =
\underbrace{(Q_U P S^{1/2})}_{U'}
\underbrace{(Q_V W S^{1/2})^\top}_{(V')^\top}
$$

:::details 実装で使う変換行列の求め方
実装では $Q_U, Q_V$ を作らず、$U' = UM_U$、$V' = VM_V$ と計算します。$R_U, R_V$ は、次の関係を使って $d \times d$ の行列の Cholesky 分解から求めます。

$$
U^\top U = R_U^\top R_U, \quad V^\top V = R_V^\top R_V
$$

$R_U R_V^\top = PSW^\top$ を使うと、逆行列を計算せずに変換行列を求められます。

$$
\begin{aligned}
M_U &= R_U^{-1} P S^{1/2} = R_V^\top W S^{-1/2} \\
M_V &= R_V^{-1} W S^{1/2} = R_U^\top P S^{-1/2}
\end{aligned}
$$
:::

### 2. Orthogonal Procrustes で参照日に揃える

日によってスコア行列が変わるため、SVD で軸を並べても向きは揃いません。そこで、ユーザより日々の変化が小さいと考えられるアイテムを基準にします。

当日の $V'$ と参照日の安定化済み Embedding から共通アイテムを抜き出し、同じ ID 順に並べた行列をそれぞれ $A, B$ とします。次の図のように、$A\Omega$ が $B$ に最も近づく直交行列 $\Omega$ を求めます。

![直交変換によって当日の3点が参照日の対応する点に重なる様子](/images/embedding-daily-stabilization/orthogonal-procrustes.png)
*直交変換前後の共通アイテムの位置*

次に、当日の **全ユーザと全アイテムに同じ $\Omega$ を掛けます**。

```mermaid
flowchart TD
    A["当日の共通アイテム A"] --> C["SVD で AᵀB = LΣHᵀ に分解"]
    B["参照日の共通アイテム B"] --> C
    C --> D["直交行列 Ω = LHᵀ"]
    D --> U["全ユーザ U′ × Ω"]
    D --> V["全アイテム V′ × Ω"]
```

$\Omega\Omega^\top = I$ なので、この変換でも内積は変わりません。

$$
(U'\Omega)(V'\Omega)^\top
= U'\underbrace{\Omega\Omega^\top}_{I}(V')^\top
= UV^\top
$$

:::details OLRES の実装例
```python
import numpy as np


def low_rank_svd_transforms(user, item):
    """内積を保ったまま SVD の座標へ写す変換行列 M_U, M_V を返す。"""
    r_u = np.linalg.cholesky(user.T @ user).T  # U^T U = R_U^T R_U
    r_v = np.linalg.cholesky(item.T @ item).T
    p, s, w_t = np.linalg.svd(r_u @ r_v.T)  # R_U R_V^T = P S W^T
    inv_sqrt_s = np.diag(1.0 / np.sqrt(s))
    m_u = r_v.T @ w_t.T @ inv_sqrt_s  # R_V^T W S^{-1/2}
    m_v = r_u.T @ p @ inv_sqrt_s  # R_U^T P S^{-1/2}
    return m_u, m_v


def orthogonal_procrustes(a, b):
    """a @ Ω を b に最も近づける直交行列 Ω を返す。"""
    l, _, h_t = np.linalg.svd(a.T @ b)  # A^T B = L Σ H^T
    return l @ h_t


def stabilize(user, item, item_ids, ref_item=None, ref_item_ids=None):
    """当日のユーザ・アイテムの Embedding を参照日の座標系に揃える。"""
    m_u, m_v = low_rank_svd_transforms(user, item)
    if ref_item is None:
        omega = np.eye(user.shape[1])  # 初回は当日の SVD の座標を基準にする
    else:
        ref_rows = {item_id: i for i, item_id in enumerate(ref_item_ids)}
        pairs = [
            (i, ref_rows[item_id])
            for i, item_id in enumerate(item_ids)
            if item_id in ref_rows
        ]
        current, reference = map(list, zip(*pairs))
        omega = orthogonal_procrustes((item @ m_v)[current], ref_item[reference])
    return user @ m_u @ omega, item @ m_v @ omega
```
:::

### 日次バッチへの組み込み

Retrieval モデルが Embedding を生成した後に OLRES を適用し、Reranking に渡します。

- **初回**は、Low Rank SVD で求めた座標系をそのまま使います。
- **2回目以降**は、ユーザとアイテム両方の安定化済み Embedding が揃っている最新の日を参照します。途中の日が欠けても処理を続けられます。

## 実験結果

### Embedding の相関

LINEバイトの事例[^3]を参考に、同じ ID の Embedding が日をまたいでどの程度似ているかを調べました。

対象期間内で日付の組み合わせを3通り選び、安定化前後の相関を比較しました。表の値は、ID ごとに求めたピアソン相関係数の平均です。

| パターン | ユーザ（安定化前 → 後） | アイテム（安定化前 → 後） |
|---|---:|---:|
| 1 | 0.024 → 0.754 | 0.005 → 0.749 |
| 2 | −0.010 → 0.760 | −0.001 → 0.755 |
| 3 | −0.014 → 0.734 | −0.019 → 0.739 |

安定化前はほぼ0だった相関が、安定化後は **3パターンすべてでユーザ・アイテムともに0.73を超えました**。

### Reranking のオフライン評価

安定化前後の Embedding でそれぞれ PCA と LightGBM を学習し、同じ候補アイテムを並べ替えて比較しました。

主な評価指標の `revenue_dcg@10` は、ユーザの行動とアイテムの価格から収益を見積もり、見積もり収益の高いアイテムが上位にあるほど高く評価します。

:::details 評価指標の詳細
検索リランキングの `price-DCG` では、関連度と価格の積を利得に使います。[^4] 今回の `revenue_dcg@10` では、見積もり収益 $g$ に上限を設け、$\ln(1 + g)$ を利得に使います。

評価期間中にユーザがアイテムに対して行った最も強い行動（購入、カート追加、お気に入り、サンプルの閲覧、詳細の閲覧）から、そのアイテムの見積もり収益 $g$ を求めます。購入は購入額をそのまま使い、それ以外の行動はアイテムの価格に、購入を1とした行動ごとの重みを掛けます。行動がなかったアイテムの $g$ は0で、外れ値の影響を抑えるため、$g$ は3,000円で頭打ちにします。順位 $r$ のアイテムの $g_r$ を使い、上位10件について次のように足し合わせます。

$$
\mathrm{revenue\_dcg@10} = \sum_{r=1}^{10} \frac{\ln(1 + g_r)}{\log_2(r + 1)}
$$

nDCG と違って理想的な並びのスコアで正規化しないため、値は1を超えることがあります。

- **nDCG@10** は、行動に応じた関連度で上位10件の順位を評価し、理想的な並びのスコアで正規化した指標です。
- **purchase_recall@10** は、実際に購入されたアイテムのうち、上位10件に入った割合です。
:::

| 指標 | 安定化前からの変化率 |
|---|---:|
| `revenue_dcg@10` | **+8.38%** |
| `nDCG@10` | +5.82% |
| `purchase_recall@10` | −0.14% |

### 考察

同じ候補アイテムを並べ替える条件で、安定化済み Embedding を使ったモデルは `revenue_dcg@10` を改善しました。学習日と推論日の座標を揃えたことで、LightGBM が学習時に捉えた Embedding 特徴量と行動の関係を、推論時にも利用しやすくなった可能性があります。

一方で、Reranking の出力があったユーザで見ると、上位10件に並んだアイテムの平均価格はほぼ変わらず（−0.3%）、`purchase_recall@10` も横ばいでした。そのため、価格の高いアイテムや購入されるアイテムを上位10件に増やしたというより、評価期間中に行動があったアイテムをより上位に並べたことが、`revenue_dcg@10` の改善につながったと考えています。

ただし、今回の評価は単一期間の約1,200人が対象で、`nDCG@10` と `purchase_recall@10` に明確な差は見られませんでした。また、比較中に一部の外部特徴量の元データが更新された可能性があり、その影響は測っていません。

## おわりに

Retrieval モデルが毎日生成する Embedding に OLRES を適用し、ユーザ・アイテム間の内積を保ちながら、学習日と推論日の座標系を揃えることができました。また、オフライン評価でも、指標を改善することができました。
既存のレコメンドシステムにサクッと追加実装できたのも、今回の手法の大きなメリットだと思いました。

今後は A/B テストを行い、オフライン評価で見られた改善が、実際の配信でも購買や売上の改善につながるかを確認していきたいです。

[^1]: [Orthogonal Low Rank Embedding Stabilization（RecSys ’25）](https://arxiv.org/abs/2508.07574)
[^2]: [Reranking モデルの導入事例（DMM Developers Blog）](https://developersblog.dmm.com/entry/2026/06/08/110000)
[^3]: [LINEバイトの事例（LY Corporation Tech Blog）](https://techblog.lycorp.co.jp/ja/techverse2026-62)
[^4]: [検索リランキングを事業成果につなげる 評価・改善戦略（スライド13）](https://speakerdeck.com/masakick07/jian-suo-rirankinguwoshi-ye-cheng-guo-nitunageru-ping-jia-gai-shan-zhan-lue?slide=13)
