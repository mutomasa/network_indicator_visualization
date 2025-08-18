# ネットワーク指標可視化アプリケーション

PyTorch Geometricのデータセットを使用してネットワーク指標を計算・可視化するStreamlitアプリケーション。

<img width="1419" height="807" alt="image" src="https://github.com/user-attachments/assets/57300cec-f628-4070-be36-2125865a44dd" />

<img width="1108" height="584" alt="image" src="https://github.com/user-attachments/assets/c457643a-ece5-47bb-ab6e-7f3974862dc9" />



## 機能

### 計算可能なネットワーク指標

1. **ノード中心性** (Node Centrality)
   - 次数中心性 (Degree Centrality)
   - 固有ベクトル中心性 (Eigenvector Centrality)

2. **ネットワークの直径** (Network Diameter)
   - グラフの最大最短パス長

3. **局所クラスタ係数** (Local Clustering Coefficient)
   - 各ノードのクラスタリング係数

4. **大局クラスタ係数** (Global Clustering Coefficient)
   - ネットワーク全体のクラスタリング係数

5. **同類性係数** (Assortativity Coefficient)
   - 次数相関の測定

6. **媒介中心性** (Betweenness Centrality)
   - ノードの仲介役としての重要度

7. **近接中心性** (Closeness Centrality)
   - 他のノードからの平均距離の逆数

8. **ネットワーク密度** (Network Density)
   - 実際のエッジ数と可能なエッジ数の比率

### Node2Vec機能

9. **Node2Vec埋め込み**
   - ランダムウォークベースのノード埋め込み
   - パラメータ調整による探索戦略の制御
   - リアルタイムウォーク可視化

10. **ランダムウォーク可視化**
    - パラメータ制御（p値、q値）
    - 幅優先探索 vs 深さ優先探索
    - アニメーション付きリアルタイム可視化
    - ウォーク統計の詳細分析

11. **埋め込み可視化**
    - t-SNE、PCA、UMAPによる次元削減
    - ノード類似度計算
    - インタラクティブな可視化

## セットアップ

### 前提条件

- Python 3.9以上
- uv (Pythonパッケージマネージャー)

### インストール

```bash
# リポジトリをクローン
git clone <repository-url>
cd network_indicator_visualization

# 依存関係をインストール
uv sync

# アプリケーションを起動
uv run streamlit run app.py
```

## 使用方法

1. ブラウザで http://localhost:8501 にアクセス
2. PyTorch Geometricのデータセットを選択
3. 以下の2つのタブから選択：

### 📈 ネットワーク指標タブ
- 計算したいネットワーク指標を選択
- 中心性指標による可視化
- 指標の詳細データ表示

### 🚶 Node2Vecタブ
- **パラメータ設定**：
  - 埋め込み次元数（8-256）
  - ウォーク長（10-100）
  - ウォーク数/ノード（1-20）
  - 戻りパラメータ p（0.1-4.0）
  - 進出パラメータ q（0.1-4.0）

- **結果可視化**：
  - 埋め込み可視化（t-SNE/PCA/UMAP）
  - ウォーク統計分析
  - リアルタイムアニメーション
  - 埋め込みデータとノード類似度

### Node2Vecパラメータの意味

- **p値（戻りパラメータ）**：
  - p < 1: 戻りやすい（局所的な探索）
  - p > 1: 戻りにくい（広域的な探索）

- **q値（進出パラメータ）**：
  - q < 1: 幅優先探索的（近隣ノードを重視）
  - q > 1: 深さ優先探索的（遠くのノードを重視）

## 対応データセット

- Cora
- CiteSeer
- PubMed
- Karate Club
- Zachary's Karate Club
- その他のPyTorch Geometricデータセット

## 技術スタック

- **Streamlit**: Webアプリケーションフレームワーク
- **PyTorch Geometric**: グラフニューラルネットワークライブラリ
- **NetworkX**: ネットワーク分析ライブラリ
- **Plotly**: インタラクティブ可視化
- **Pandas**: データ分析
- **NumPy**: 数値計算
- **Gensim**: Word2Vec実装（Node2Vec用）
- **UMAP-learn**: 次元削減
- **scikit-learn**: 機械学習（t-SNE、PCA）

## Node2Vec機能の詳細

### アルゴリズム
- バイアス付きランダムウォークによるノード埋め込み
- エイリアス法による効率的なサンプリング
- Word2Vecによる埋め込み学習

### 可視化機能
- **リアルタイムアニメーション**: ランダムウォークの動的な可視化
- **パラメータ調整**: p値とq値によるウォーク戦略の制御
- **多次元埋め込み**: t-SNE、PCA、UMAPによる次元削減
- **統計分析**: ウォーク長分布、訪問ノード統計
- **類似度計算**: コサイン類似度によるノード類似度分析

## ライセンス

MIT
