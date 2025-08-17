# ネットワーク指標可視化アプリケーション

PyTorch Geometricのデータセットを使用してネットワーク指標を計算・可視化するStreamlitアプリケーション。

<img width="1419" height="807" alt="image" src="https://github.com/user-attachments/assets/57300cec-f628-4070-be36-2125865a44dd" />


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
3. 計算したいネットワーク指標を選択
4. 結果をインタラクティブに可視化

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

## ライセンス

MIT
