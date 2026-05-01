# 機械学習を用いた為替予測と予測データを用いた売買シミュレーション

EUR/USD の 30 分足データから移動平均乖離率を特徴量として作成し、トレンドラベルを教師データにして LSTM で上昇・下降を予測します。予測結果はチャート上に重ねて可視化し、さらに予測ラベルを使ったロングのみの売買シミュレーションで資金推移を検証します。

予測結果
予測精度：0.5661

![yosoku](https://user-images.githubusercontent.com/30038926/167673921-a49455a1-1b92-4162-8a49-9caba09a1af9.png)

シミュレーション結果
資金が100000€から875834€となり約8.7倍となった

![sale](https://user-images.githubusercontent.com/30038926/167674008-8cfcc8c6-ace0-4146-9ab1-184ea4d3da73.png)

## 概要

このリポジトリは、以下の流れで為替予測と売買シミュレーションを行います。

1. `feature_engineering.py` で終値から移動平均乖離率を計算する
2. `trend_labeler.py` で天井・底を検出し、上昇・下降トレンドの教師ラベルを作成する
3. `train_model.py` で乖離率の時系列を LSTM に入力し、予測ラベルを出力する
4. `plot_predictions.py` で価格チャートに予測ラベルを重ねて可視化する
5. `trading_simulation.py` で予測ラベルに基づく売買をシミュレーションする

入力データには `Data/` 配下の Dukascopy 形式の EUR/USD 30 分足 CSV を使用します。Ask データは特徴量作成・学習・可視化に、Bid データは売却価格を考慮するため売買シミュレーションに使用します。

## 主なファイル

| ファイル | 役割 |
| --- | --- |
| `feature_engineering.py` | 終値と移動平均から乖離率を作成し、`kairiritsu.txt` を出力する |
| `trend_labeler.py` | 天井・底を検出し、`sp.txt` と教師ラベル `jyoushou.txt` を出力する |
| `train_model.py` | 乖離率と教師ラベルから LSTM モデルを学習し、予測結果 `yosoku.txt` を出力する |
| `plot_predictions.py` | 予測結果を価格チャートに重ね、`yosoku.png` を出力する |
| `trading_simulation.py` | 予測結果を使って売買シミュレーションを行い、資金推移 `sale.png` を出力する |
| `tests/` | 各処理の単体テスト |
| `requirements.txt` | 実行に必要な Python パッケージ |
| `requirements-dev.txt` | テスト・静的解析用の開発依存関係 |

## セットアップ

Python 3.11 を想定しています。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

TensorFlow / Keras を含むため、環境によってはインストールに時間がかかります。

## 実行手順

デフォルトでは `Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv` と `Data/EURUSD_30 Mins_Bid_2015.07.14_2020.07.20.csv` を参照します。

```bash
# 1. 移動平均乖離率を作成
python feature_engineering.py

# 2. トレンド教師ラベルを作成
python trend_labeler.py

# 3. LSTM を学習し、予測ラベルを作成
python train_model.py

# 4. 予測ラベルをチャート化
python plot_predictions.py --no-show

# 5. 売買シミュレーションを実行
python trading_simulation.py --no-show
```

各スクリプトは入力・出力パスや主要パラメータをコマンドライン引数で変更できます。例えば学習回数を減らして動作確認する場合は次のように実行できます。

```bash
python train_model.py --epochs 1 --batch-size 64
```

`train_model.py` で学習と予測が完了すると、`yosoku.txt` に予測ラベルを書き出した後、コンソールに評価結果が表示されます。

| 項目 | 説明 |
| --- | --- |
| `predictions` | 検証データに対して出力した予測ラベル数 |
| `accuracy` | 全体のうち、上昇・下降を正しく分類できた割合 |
| `precision` | 上昇と予測したデータのうち、実際に上昇ラベルだった割合 |
| `recall` | 実際に上昇ラベルだったデータのうち、上昇と予測できた割合 |
| `f1` | `precision` と `recall` のバランスを表す指標 |
| `confusion_matrix` | 正解ラベルと予測ラベルの組み合わせを集計した混同行列 |

`confusion_matrix` は scikit-learn の出力形式に従い、行が正解ラベル、列が予測ラベルを表します。このプロジェクトでは `0` が下降、`1` が上昇を表すため、左上が「下降を下降と予測」、右下が「上昇を上昇と予測」した件数です。

## データと出力

| 出力ファイル | 内容 |
| --- | --- |
| `kairiritsu.txt` | 各時刻の移動平均乖離率 |
| `sp.txt` | 検出した天井・底のポイント |
| `jyoushou.txt` | 各時刻の上昇・下降トレンド教師ラベル |
| `yosoku.txt` | LSTM による予測ラベル |
| `yosoku.png` | 価格チャートと予測ラベルの可視化 |
| `sale.png` | 売買シミュレーションの資金推移 |

## 売買シミュレーションの前提

`trading_simulation.py` は、予測ラベルから一定期間の上昇比率を計算し、条件を満たしたときにロングエントリーします。Ask 価格で買い、Bid 価格で売ることでスプレッドを反映し、シグナル発生後の次バー以降で約定するようにしています。損切り、スリッページ、手数料、レバレッジ、証拠金維持率などは引数で調整できます。

実行時に指定できる主なオプションは次の通りです。

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--ask-csv` | `./Data/EURUSD_30 Mins_Ask_2015.07.14_2020.07.20.csv` | 買値として使用する Ask 価格 CSV |
| `--bid-csv` | `./Data/EURUSD_30 Mins_Bid_2015.07.14_2020.07.20.csv` | 売値として使用する Bid 価格 CSV |
| `--predictions` | `./yosoku.txt` | 学習モデルが出力した予測ラベルファイル |
| `--output` | `sale.png` | 資金推移グラフの出力先 |
| `--initial-funds` | `100000.0` | 初期資金 |
| `--margin-fraction` | `0.2` | 1 回のエントリーで証拠金として使う資金割合 |
| `--leverage` | `25.0` | 建玉サイズを決めるレバレッジ |
| `--signal-window` | `12` | エントリー・決済判断に使う直近予測ラベル数 |
| `--entry-threshold` | `0.5` | 直近ラベル内の上昇予測比率がこの値以上ならエントリー候補にする |
| `--exit-threshold` | `0.5` | 保有中に上昇予測比率がこの値未満なら決済候補にする |
| `--stop-loss-pct` | `0.05` | エントリー価格からの下落率による損切り幅 |
| `--execution-lag-bars` | `1` | シグナル発生から約定まで遅らせるバー数 |
| `--slippage` | `0.0` | 約定価格に加味するスリッページ |
| `--commission-per-trade` | `0.0` | 売買 1 回あたりの固定手数料 |
| `--commission-per-unit` | `0.0` | 取引数量 1 単位あたりの手数料 |
| `--no-force-close-at-end` | 指定なし | データ末尾で未決済ポジションを強制決済しない |
| `--margin-call-level` | `None` | 有効証拠金 / 使用証拠金がこの値以下になったら強制決済する |
| `--no-show` | 指定なし | グラフ画面を開かず、画像保存だけ行う |
| `--no-skip-first-line` | 指定なし | 予測ラベルファイルの 1 行目をヘッダーとして読み飛ばさない |

例:

```bash
python trading_simulation.py \
  --initial-funds 100000 \
  --margin-fraction 0.2 \
  --leverage 25 \
  --signal-window 12 \
  --stop-loss-pct 0.05 \
  --slippage 0.00001 \
  --commission-per-trade 2 \
  --no-show
```

## テスト

```bash
pytest
ruff check .
```

## 注意事項

このプロジェクトは研究・検証用のシミュレーションです。過去データでの予測精度やシミュレーション成績は、将来の収益を保証するものではありません。実運用を想定する場合は、データ分割、手数料、スリッページ、約定遅延、過学習、将来情報の混入などを追加で検証してください。
