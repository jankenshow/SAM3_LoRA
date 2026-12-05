# SAM3 LoRA

SAM3 の画像検出器（PCS）と動画 tracker を対象とする LoRA 学習プロジェクトです。既定の学習・推論・評価は画像 PCS 用です。動画のインスタンスマスクで tracker を学習する場合は [tracker の設定例](configs/tracker_lora_config.yaml)と[学習手順](docs/user/03_training.md#tracker-の学習)を参照してください。

**最初に [マニュアル目次](docs/README.md) を読んでください。** データ準備 → 学習 → 推論 → 評価 → マージの順に説明しています。[開発者向け設計](docs/developer/architecture.md)、[旧構成からの移行](docs/developer/migration.md)、[検証内容](docs/developer/testing.md)もあります。

## 計算せずに確認する

このリポジトリのルート（`pyproject.toml` があるディレクトリ）で、Python 3.12 の仮想環境を作ります。CLI のヘルプと設定の確認には PyYAML だけで足ります。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'PyYAML>=6'
python -m sam3_lora --help
python -m sam3_lora train --config configs/base_config.yaml --dry-run
```

実際のSAM3学習・推論は十分なメモリを持つ実行環境で行ってください。2026-12-05 の更新では、公式重みを使った CPU 検証で、複数プロンプト推論、LoRA の統合前後の出力、decoder の1回の学習更新を確認しました。検証用コピーの CPU 対応箇所と CUDA テストの実行方法は[検証記録](docs/developer/testing.md#公式-main-更新時の確認2026-12-05)にまとめています。

## SAM3の取得

```sh
# 既存のcheckoutで公式SAM3を初期化する
git submodule update --init --recursive
```

`vendor/sam3` は公式 [facebookresearch/sam3](https://github.com/facebookresearch/sam3) のコミット `31cb7e624e4fe95301b1be1d4e809111593d2e45` に固定しています。clone時は `--recurse-submodules` を指定できます。モデル重みは別途用意します。helpと設定のdry-runにはsubmoduleの初期化は不要です。

## 構成

```text
sam3_lora/     標準ライブラリ・統一CLI
  adapters/    LoRA設定・挿入・保存・マージ
  data/        COCO/ODVG・プロンプト・座標変換・SAM3接続
  training/    学習進行・損失・最適化・再開
  inference/   セッション・共通後処理・結果保存
  evaluation/  プロンプト単位のCOCO評価・画素指標
  cli/         引数・コマンド・エラー処理
tools/        学習・推論・評価・データ変換コマンドの入口
configs/      実装に対応した設定例
tests/        軽量なCPU回帰テスト（実モデル不要）
docs/         ユーザー／開発者マニュアル
expt/         実験・旧実装の参考資料
vendor/sam3/  公式SAM3のsubmodule（固定コミット）
examples/     データセットの取得先案内
licenses/     同梱コードのライセンス文書
```

`tools/train_sam3_lora_native.py`、`tools/infer_sam.py` などは統一CLIへの薄い互換入口です。[ツール一覧と使い方](docs/user/07_tools.md)を参照してください。新しいコードは `sam3_lora` を利用してください。依存関係の定義は `pyproject.toml` に集約しています。

## 出典・ライセンス・改変について

本リポジトリは [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA) を基にした改変版です。起点はコミット [`b0050de84d1e5268e3dcd6f53a60aa0dde88ed08`](https://github.com/Sompote/SAM3_LoRA/tree/b0050de84d1e5268e3dcd6f53a60aa0dde88ed08) です。

元リポジトリの[READMEのLicense節](https://github.com/Sompote/SAM3_LoRA/blob/b0050de84d1e5268e3dcd6f53a60aa0dde88ed08/README.md#license)では **Apache 2.0** と記載されています。ただし、確認した起点コミットにはLICENSE本文ファイルがないため、ライセンスの参照元を上流READMEとして明記しています。

SAM3本体は [Meta / facebookresearch/sam3](https://github.com/facebookresearch/sam3) の改変していない固定コミットをsubmoduleとして参照し、**SAM License** が適用されます。契約本文は [licenses/SAM3_LICENSE](licenses/SAM3_LICENSE)、適用範囲と出典は [licenses/README.md](licenses/README.md) を参照してください。第三者コードを含む全体を、一律のApache 2.0として扱うものではありません。

この改変版では、2026-11-22にパッケージ・ディレクトリ構成の整理、LoRA実装とデータ処理の共通化、学習設定・評価座標・スコア処理の修正、統一CLI・軽量テスト・日本語マニュアルの整備を行いました。SAM3本体を公式submoduleへ移行しました。データセットZIP・旧画像・旧資料は公開対象から除外し、データ取得先の案内へ置き換えています。原著者による公式の改変版ではありません。詳細は [移行案内](docs/developer/migration.md) に記録しています。
