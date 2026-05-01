# LSTM為替レート予測の精度改善案

`train_model.py` の外部入出力は変えず、入力ファイル `kairiritsu.txt` / `jyoushou.txt` と出力ファイル `yosoku.txt` の形式を維持したまま、内部実装だけで予測精度を高めるための改善案です。

## 現状の整理

- 入力特徴量は移動平均乖離率1系列のみで、`maxlen=60` 本の時系列窓を LSTM に入力している。
- 各窓はその窓内の最小値・最大値で 0-1 正規化されている。
- ラベルは次時点の上昇/下降を `0` / `1` として扱っている。
- データは時系列順のまま前半を学習、後半を検証に使っている。
- モデルは `LSTM -> Dense -> sigmoid -> Dense -> sigmoid` で、損失関数は `mean_squared_error`。
- `model.fit` では学習データの末尾25%を `validation_split=0.25` として使っている。
- 予測値は固定しきい値 `0.5` で `0` / `1` に変換して `yosoku.txt` に出力している。

## 優先度高: まず試すべき改善

### 1. 二値分類に適した損失関数へ変更する

現在は出力が `sigmoid` の二値分類にもかかわらず、損失関数に `mean_squared_error` を使っている。二値ラベルの確率予測として学習させるなら、`binary_crossentropy` の方が勾配が出やすく、分類精度・F1 の改善が期待できる。

変更案:

```python
model.compile(
    loss="binary_crossentropy",
    optimizer=optimizer,
    metrics=["accuracy"],
)
```

入出力への影響:

- `yosoku.txt` の形式は変わらない。
- モデル内部の学習目的だけが変わる。

### 2. 中間層の `sigmoid` をやめて表現力を上げる

現在は `Dense(n_hidden)` の直後に `sigmoid` を置いているため、中間表現が 0-1 に強く圧縮される。LSTM後の特徴抽出層には `relu` や `tanh` の方が扱いやすいことが多い。

変更案:

- `Dense(n_hidden, activation="relu")`
- 出力層だけ `Dense(1, activation="sigmoid")`

期待効果:

- 中間層がより柔軟な非線形特徴を作れる。
- 勾配消失が起きにくくなり、学習が安定しやすい。

### 3. `EarlyStopping` と `ModelCheckpoint` を導入する

固定で100 epoch学習すると、途中で検証性能が悪化しても最後の重みが使われる。`EarlyStopping(restore_best_weights=True)` を使えば、検証損失が最も良かった時点の重みに戻せる。

変更案:

```python
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-5,
    ),
]
```

期待効果:

- 過学習を抑えやすい。
- 学習率を自動調整でき、局所的に学習が停滞したときの改善が見込める。

### 4. バッチサイズを小さくする

現在の `batch_size=1000` は、時系列分類としては大きめ。大きすぎるバッチは汎化性能が落ちたり、少数派ラベルの影響が薄くなる可能性がある。

候補:

- `batch_size=32`
- `batch_size=64`
- `batch_size=128`

入出力への影響:

- なし。
- CLI引数のデフォルトを変えるだけでも試せる。

### 5. 予測しきい値を検証データで最適化する

現在は予測確率 `>= 0.5` を上昇と判定している。ラベルの偏りや売買シミュレーション上の目的を考えると、0.5が最適とは限らない。

改善案:

- 学習データ内の検証部分で、しきい値を `0.35` から `0.65` まで探索する。
- 目的関数は `f1`、または売買シミュレーションに近い指標にする。
- 本番検証区間への予測では、その最適しきい値を使って `yosoku.txt` を出力する。

注意点:

- 最終評価に使う `split.x_validation` でしきい値を選ぶと評価データへの過適合になる。
- しきい値調整用の内部検証区間を学習データ側から分ける必要がある。

## 優先度中: 評価とデータ分割の改善

### 6. 時系列用のウォークフォワード検証を追加する

現在は一度だけ前半/後半に分割しているため、たまたまその期間に合ったモデルかどうかが分かりにくい。時系列を保ったまま複数期間で学習・検証するウォークフォワード検証を追加すると、安定して効く設定を選びやすくなる。

例:

- 2015-2017で学習、2018で検証
- 2015-2018で学習、2019で検証
- 2015-2019で学習、2020で検証

入出力への影響:

- 通常実行時の `yosoku.txt` は従来通り出力する。
- ハイパーパラメータ探索や評価用の内部処理として追加する。

### 7. ラベル分布を確認し、必要ならクラス重みを使う

上昇/下降ラベルに偏りがある場合、単純な accuracy は高くても実用上は片側しか当てていない可能性がある。`class_weight` を使って少数派ラベルの損失を重くすると、precision/recall/F1 のバランスが改善する場合がある。

変更案:

```python
model.fit(
    split.x_train,
    split.y_train,
    class_weight={0: weight_for_0, 1: weight_for_1},
)
```

確認すべき指標:

- accuracy
- precision
- recall
- f1
- confusion matrix

### 8. 正規化方法を訓練データ基準にする

現在は各サンプル窓ごとに min-max 正規化している。この方法は相対的な形状を強調できる一方、乖離率の絶対水準が消える。為替の上昇/下降判定では、乖離率がどの水準にあるかも情報になる可能性がある。

代替案:

- 学習データの平均・標準偏差で標準化する。
- 学習データの分位点でロバストスケーリングする。
- 現在の窓内min-maxと、訓練基準の標準化を比較する。

入出力への影響:

- `kairiritsu.txt` はそのまま。
- モデルへ渡す内部配列の作り方だけを変える。

## 優先度中: モデル構造の改善

### 9. Dropout / Recurrent Dropout を追加する

LSTMは時系列データに対して過学習しやすい。`dropout` と `recurrent_dropout` を少し入れることで、検証性能が安定する可能性がある。

候補:

```python
LSTM(
    n_hidden,
    dropout=0.2,
    recurrent_dropout=0.1,
    input_shape=(maxlen, n_in),
)
```

注意点:

- `recurrent_dropout` は学習速度が遅くなることがある。
- まずは `dropout=0.1` から試す。

### 10. LSTMを2層化する

単層LSTMで表現力が不足している場合、`return_sequences=True` を使って2層化すると、短期・中期のパターンを拾いやすくなる可能性がある。

候補:

```python
model.add(LSTM(64, return_sequences=True, input_shape=(maxlen, n_in)))
model.add(LSTM(32))
model.add(Dense(32, activation="relu"))
model.add(Dense(1, activation="sigmoid"))
```

注意点:

- データ量に対して大きすぎるモデルは過学習しやすい。
- EarlyStopping とセットで試す。

### 11. Bidirectional LSTM は慎重に扱う

1つの入力窓の内部だけを見るなら、Bidirectional LSTM は将来情報の混入にはならない。ただし、実運用の逐次予測らしさを重視する場合は「窓の終点から過去だけを見る」通常LSTMの方が解釈しやすい。

方針:

- 研究用の精度比較としては試す価値がある。
- 実運用想定なら通常LSTMを優先する。

## 優先度低から中: 特徴量の増強

### 12. `kairiritsu.txt` の形式を変えずに派生特徴量を内部生成する

外部入力ファイルを増やさず、`kairiritsu.txt` の1系列から内部で派生特徴量を作れば、ファイル入出力は維持できる。

候補:

- 乖離率の差分
- 乖離率の移動平均
- 乖離率の移動標準偏差
- 直近の傾き
- 窓内の最大値・最小値・終値との差

入力テンソル例:

- 現状: `(samples, maxlen, 1)`
- 改善後: `(samples, maxlen, 3)` や `(samples, maxlen, 5)`

注意点:

- `build_lstm_model(maxlen, n_in, n_out)` は既に `n_in` を可変で受け取れるため、内部配列だけ拡張しやすい。
- テストでは shape と予測日付が変わらないことを確認する。

### 13. 終値を直接使う特徴量は慎重に追加する

`train_model.py` は `market_csv_path` も受け取っているが、現状の `build_dataset` では終値を学習特徴量に使っていない。終値からリターンやボラティリティを作ると精度改善が期待できる。

候補:

- 対数リターン
- 直近N本の高低差に相当する変動率
- 短期/長期移動平均の差

注意点:

- 各時刻で利用可能な過去データだけから作る。
- ラベル時刻以降の価格を特徴量に入れない。
- 外部入出力は変えないが、内部で `market.closes` を使うためテストを厚くする。

## ハイパーパラメータ探索候補

入出力を変えずに探索しやすいパラメータ:

| 項目 | 候補 |
| --- | --- |
| `maxlen` | 24, 48, 60, 96, 120 |
| LSTM units | 32, 64, 96, 128 |
| Dense units | 16, 32, 64 |
| learning rate | 0.0003, 0.001, 0.003 |
| batch size | 32, 64, 128, 256 |
| dropout | 0.0, 0.1, 0.2, 0.3 |
| threshold | 0.35 - 0.65 |

探索時の注意:

- 最終検証区間をハイパーパラメータ選択に使わない。
- 時系列順を壊さない。
- accuracy だけでなく F1 と confusion matrix を見る。
- 売買シミュレーションと連携するなら、予測精度だけでなく損益・ドローダウンも確認する。

## 推奨する実装順

1. `binary_crossentropy`、出力層のみ `sigmoid`、小さめ `batch_size` に変更する。
2. `EarlyStopping` と `ReduceLROnPlateau` を入れる。
3. 学習データ内でしきい値を探索し、`prediction_labels` にしきい値引数を追加する。
4. ラベル分布を見て `class_weight` を試す。
5. `maxlen`、units、learning rate、dropout をウォークフォワードで探索する。
6. それでも不足する場合、`kairiritsu.txt` から差分・移動統計などの派生特徴量を内部生成する。

## 実装時に守るべきこと

- `yosoku.txt` のヘッダーと `日付,ラベル` 形式は維持する。
- 予測対象の日付数と順序を変えない。
- 検証データを使ってモデル選択しすぎない。
- 特徴量は必ず予測時点以前の情報だけから作る。
- 変更ごとに `pytest tests/test_train_model.py` を通す。
- 精度比較では乱数シードを固定し、同じ分割で複数回平均を取る。

## 期待できる最初の改善セット

最初にまとめて試すなら、次の組み合わせが低リスクで効果を確認しやすい。

- 損失関数: `binary_crossentropy`
- モデル: `LSTM(64, dropout=0.1) -> Dense(32, relu) -> Dense(1, sigmoid)`
- batch size: `64`
- callbacks: `EarlyStopping` + `ReduceLROnPlateau`
- しきい値: 学習データ内の検証区間で F1 最大値を探索

このセットは外部の入力ファイル・出力ファイルを変えずに適用でき、現状の `train_model.py` の構造にも比較的少ない変更で組み込める。
