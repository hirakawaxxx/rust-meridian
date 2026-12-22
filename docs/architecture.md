# rust-meridian アーキテクチャ設計メモ

## 1. 確定した設計方針（TSK-002）

- **基準実装の実行環境・精度**: CPU `f64`（倍精度浮動小数点数）を最初のリファレンス実装とする。
- **勾配計算方式**: **案 A（手書き解析勾配 + `nuts-rs`）** を採用する。
  - すべての解析勾配は、有限差分（数値微分）との相対誤差 $10^{-6}$ 以下を単体テストで検証する。
- **GPU 対応の位置づけ（意図的な先送り）**:
  - Metal / Vulkan 向け GPU バックエンド（`burn` / `CubeCL` や `wgpu` を用いた `f32` または混合精度計算、および応答グリッド並列化）は **Step 4（`TSK-011`）へ意図的に後回し** とする。
  - 後回しにする代償として実装が CPU 固有に密結合しないよう、Step 0 の段階から `meridian-backend` の `LogPosteriorBackend` トレイトで「モデル仕様」と「対数事後確率・勾配の計算実行」を分離しておく。

## 2. Cargo ワークスペース構成

| クレート | パス | 責務 |
| :--- | :--- | :--- |
| `meridian-data` | `crates/meridian-data` | 入力データ構造・検証・人口スケーリング・標準化・非ゼロ中央値スケーリング |
| `meridian-model` | `crates/meridian-model` | `ModelSpec`・事前分布・アドストック・ヒル関数・時間ノット補間 |
| `meridian-backend` | `crates/meridian-backend` | `LogPosteriorBackend` トレイト定義、CPU `f64` 解析勾配実装、将来の GPU バックエンド境界 |
| `meridian-sampler` | `crates/meridian-sampler` | `nuts-rs`（v0.19）連携・並列チェーン実行・非制約空間からの逆変換 |
| `meridian-analysis` | `crates/meridian-analysis` | 収束診断（Split-$\hat{R}$ / ESS）・ROI / mROI 集計・応答グリッド予算最適化 |
| `meridian-report` | `crates/meridian-report` | モデルのレポートと予算最適化のレポート（1 ファイルの HTML）。項目と判定の基準は Google Meridian に合わせる |
