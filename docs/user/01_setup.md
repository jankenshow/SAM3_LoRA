# 第1章 環境と重みの準備

[目次](../README.md) → 次章：[データセット](02_datasets.md)

## 1.1 仮想環境の作成と設定の確認

Python 3.12 以上を使用します。リポジトリのルートで以下を実行すると、設定の確認に必要な PyYAML がこのリポジトリの `.venv` に入ります。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'PyYAML>=6'
python -m sam3_lora --help
python -m sam3_lora train --config configs/base_config.yaml --dry-run
```

`--dry-run` は設定の構文・値域を確認します。画像の読込、実モデルの構築、重みの読込・ダウンロード、学習・推論は行いません。データファイルの存在やGPUの対応までは検証しません。

## 1.2 公式SAM3の初期化と実行環境への導入

実モデルの学習・推論には、公式 SAM3 の submodule と Triton を実行できる CUDA 環境を使用します。リポジトリのルートで `.venv` を有効にした状態で実行してください。

```sh
git submodule update --init --recursive
python -m pip install -e '.[runtime]'
```

初回clone時には `git clone --recurse-submodules <forkのURL>` を使えます。`vendor/sam3` は公式リポジトリのコミット `31cb7e624e4fe95301b1be1d4e809111593d2e45` に固定しています。これはソースコードだけの取得で、モデル重みの取得ではありません。help/dry-runでは初期化を要求しません。

PyTorchとtorchvisionの配布物は、実行先のCUDA環境に対応する組み合わせを選んでください。依存関係は `pyproject.toml` の基本依存、`runtime`（同梱SAM3）、`experiment`（旧実験）、`dev`（テスト・整形・パッケージ検査）に分けています。`requirements.txt` は同じ定義への参照です。CPU での開発・テスト手順は[開発者編](../developer/testing.md)を参照してください。

`sam3-lora` と `python -m sam3_lora` は同じCLIです。ソース上では後者をそのまま使えます。公式SAM3のリポジトリは `vendor/sam3/`、Pythonパッケージは `vendor/sam3/sam3/` にあり、実モデルを使う時点で読み込まれます。

## 1.3 ローカル重み

公式 SAM3 の PyTorch チェックポイントを取得し、リポジトリ内の `weights/sam3.pt` に配置します。設定例はこの場所から元モデルの重みを読み込みます。

```yaml
model:
  checkpoint_path: weights/sam3.pt
  allow_download: false
```

指定したファイルが存在しない場合は、モデルをimportする前にエラーになります。公式SAM3のダウンロード機能を使う場合は `checkpoint_path` を省略し、`allow_download: true` を明示します。

BPE語彙は公式submoduleの `vendor/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz` を利用します。wheelでは同じ語彙をパッケージ内のsam3/assetsへ収録します。異なる語彙を指定する場合のみ `model.bpe_path` を設定します。モデル・重みの利用条件は元の配布物に従います。この整理により新しいライセンスを付与していません。
