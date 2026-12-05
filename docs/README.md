# SAM3 LoRA マニュアル

各章のコマンドは、このリポジトリのルート（`pyproject.toml` があるディレクトリ）で、[第1章](user/01_setup.md)の `.venv` を有効にして実行します。設定内の相対パスもコマンドを実行したディレクトリを基準に解決されます。

## ユーザーマニュアル

1. [環境と重みの準備](user/01_setup.md)
2. [データセットの意味・準備・変換](user/02_datasets.md)
3. [LoRA学習・設定・再開](user/03_training.md)
4. [画像推論・比較・出力](user/04_inference.md)
5. [評価と指標の読み方](user/05_evaluation.md)
6. [LoRAのマージとモデル保存](user/06_merge.md)
7. [toolsの一覧・使い方](user/07_tools.md)

## 開発者マニュアル

1. [責務分離・依存方向・拡張方法](developer/architecture.md)
2. [軽量テストと検証範囲](developer/testing.md)
3. [移行案内・挙動変更](developer/migration.md)
4. [依存元・ライセンス・submodule](developer/upstream_dependencies.md)
5. [ファイル移動一覧（JSON）](developer/moves.json)

[exptの位置付け](../expt/README.md)も参照してください。旧資料は削除し、現在の手順をこのマニュアルへ集約しています。

## 用語

SAM3の用語は本マニュアル全体で統一します。Image encoderは画像特徴抽出、Fusion encoderは画像・テキスト・プロンプト特徴の統合、Detector decoderは物体クエリの更新、Presence head／mask headは存在判定／マスク生成を担います。Detectorはそれらを含むPCS側の全体を指し、Fusion encoder単体とは区別します。

学習時は画像 PCS、動画 tracker、または両方を選択できます。画像 CLI の `infer` と `evaluate` は検出器を使います。追跡時には統合重みを公式の動画モデルへ読み込みます。[学習設定](user/03_training.md#tracker-の学習)・[動画モデルへの読み込み](user/06_merge.md#動画-tracker-の統合)
