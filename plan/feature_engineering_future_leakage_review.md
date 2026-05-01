# feature_engineering.py の未来情報混入リスク

## 目的

`trading_simulation_realism_review.md` の「### 9. 特徴量生成に未来情報が混入している可能性がある」をもとに、`feature_engineering.py` で確認できる問題点を整理します。

このファイルで生成される `kairiritsu.txt` は `train_model.py` の入力特徴量になるため、ここに未来情報が混入すると、モデルの予測性能とシミュレーション結果の両方が過大評価される可能性があります。

## 対象コード

- `feature_engineering.py:44-55`: `calculate_moving_averages()`
- `feature_engineering.py:58-73`: `calculate_kairi_points()`
- `feature_engineering.py:85-93`: `create_kairiritsu_output()`

## 問題点

### 1. 移動平均の参照インデックスがずれている

`calculate_kairi_points()` では、足 `index` の終値を移動平均で割るときに以下のインデックスを使っています。

```python
average_index = index - span - 1
rate = points[index].close / averages[average_index]
```

一方、`calculate_moving_averages()` が作る `averages[0]` は、元データの `close[0:span]`、つまり足 `0` から足 `span - 1` までの平均です。

したがって、足 `span - 1` の特徴量を作るなら、本来対応する移動平均は `averages[0]` です。しかし現状では `index = span - 1` のとき:

```python
average_index = (span - 1) - span - 1
average_index = -2
```

となり、Python の負のインデックスにより `averages` の末尾から2番目を参照します。

影響:

- データ序盤の特徴量に、データ末尾付近の移動平均が使われる。
- 過去時点では知り得ない将来価格を特徴量に含めてしまう。
- 学習データとシミュレーション用予測の両方が、実運用では再現できない条件で作られる。

改善案:

- `average_index = index - span + 1` に修正する。
- 足 `index` の特徴量には、`points[index - span + 1]` から `points[index]` までの終値だけを使う。
- `average_index` が `0 <= average_index < len(averages)` を満たすことをテストで確認する。

### 2. 負のインデックスがエラーにならず、静かに未来側を参照する

Python のリストは `list[-1]` や `list[-2]` を有効な参照として扱います。そのため、現状の `average_index = index - span - 1` は例外を出さずに動き続けます。

特に `span = 60` の場合、最初の特徴量生成時点では以下のようになります。

- `index = 59`
- `average_index = -2`
- `points[59].close / averages[-2]` が `kairiritsu.txt` に出力される

`averages[-2]` は元データの終盤に近い60本平均なので、足 `59` の時点から見ると明確な未来情報です。

影響:

- バグがクラッシュとして表面化しない。
- 生成済みの `kairiritsu.txt` を見ただけでは混入に気づきにくい。
- モデル評価が自然に高く見え、売買シミュレーションの信頼性を崩す。

改善案:

- `calculate_kairi_points()` 内で `average_index < 0` の場合は例外にする、または正しい式に修正して負にならないことを保証する。
- 小さいサンプルデータを使い、期待する移動平均と乖離率が一致する単体テストを追加する。

### 3. 関数コメントが「元の挙動を維持」としており、危険な挙動が仕様化されている

ファイル冒頭のコメントには以下の説明があります。

```python
The default calculation preserves the indexing behavior of the
original script so existing generated data stays reproducible.
```

また、`calculate_kairi_points()` の docstring も以下のようになっています。

```python
"""Calculate close / moving-average values using the original index mapping."""
```

これは再現性のために元のインデックス対応を残している意図だと読めます。しかし、その元の挙動が未来情報混入を起こす場合、再現性よりもバックテストの妥当性を優先して直すべきです。

影響:

- 問題のある生成ロジックが意図的な仕様に見える。
- 将来の修正時に「既存データとの互換性」を理由にバグが温存されやすい。
- `kairiritsu.txt` の生成条件が、実運用で利用可能な特徴量なのか不明確になる。

改善案:

- コメントと docstring を「足 t までに確定した価格だけで特徴量を作る」方針へ更新する。
- 互換性が必要な場合は、危険な旧挙動をデフォルトにせず、明示的なオプションに分離する。
- 旧ロジックで作った成果物は検証用として扱い、本番評価や成績比較には使わない。

### 4. 生成済みファイルの再生成が必要

`create_kairiritsu_output()` は、CSV から価格を読み込み、`calculate_kairi_points()` の結果を `kairiritsu.txt` に書き出します。

そのため、`calculate_kairi_points()` を修正しても、既存の `kairiritsu.txt` をそのまま使う限り、未来情報が混入した特徴量で学習や予測が続く可能性があります。

影響:

- コード修正後も、古い `kairiritsu.txt` によって問題が残る。
- `yosoku.txt` も古い特徴量から作られている場合、シミュレーション結果に混入の影響が残る。
- 修正前後の結果を比較するときに、どの生成ロジックの成果物か分からなくなる。

改善案:

- 修正後に `kairiritsu.txt` を作り直す。
- その後、修正後の `kairiritsu.txt` から `yosoku.txt` も作り直す。
- 生成日時、入力CSV、`span`、特徴量生成ロジックのバージョンをログまたはファイル名に残す。

## 推奨仕様

足 `t` の乖離率は、足 `t - span + 1` から足 `t` までの終値だけで計算します。

```python
average_index = index - span + 1
rate = points[index].close / averages[average_index]
```

`span = 60` の場合:

- 最初に出力される特徴量の日付は `points[59].date`
- 分子は `points[59].close`
- 分母は `points[0]` から `points[59]` までの60本平均
- 未来側の `points[60]` 以降は使わない

## 修正後に確認したいこと

- `calculate_kairi_points()` の最初の出力が `points[span - 1]` に対応している。
- 最初の出力で使う移動平均が `averages[0]` である。
- `average_index` が負にならない。
- `span` より短いデータでは空リストを返す。
- 修正後の `kairiritsu.txt` と `yosoku.txt` でシミュレーションをやり直す。

