import streamlit as st
import torch
import torch_geometric
from torch_geometric.datasets import Planetoid, KarateClub, TUDataset
from torch_geometric.utils import to_networkx
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Any, List
import warnings
import random
import time
from gensim.models import Word2Vec
import umap
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ページ設定
st.set_page_config(
    page_title="ネットワーク指標可視化",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# タイトル
st.title("🕸️ ネットワーク指標計算・可視化アプリケーション")
st.markdown("PyTorch Geometricのデータセットを使用してネットワーク指標を計算・可視化します")

# サイドバー: データセット選択
st.sidebar.header("📊 データセット設定")

dataset_types = {
    "Karate Club": "karate",
    "Cora": "cora", 
    "CiteSeer": "citeseer",
    "PubMed": "pubmed",
    "MUTAG": "mutag",
    "ENZYMES": "enzymes"
}

selected_dataset = st.sidebar.selectbox(
    "データセットを選択してください",
    list(dataset_types.keys()),
    index=0
)

@st.cache_data
def load_dataset(dataset_name: str):
    """データセットを読み込む"""
    try:
        if dataset_name == "karate":
            dataset = KarateClub()
            data = dataset[0]
        elif dataset_name in ["cora", "citeseer", "pubmed"]:
            dataset = Planetoid(root='./data', name=dataset_name.capitalize())
            data = dataset[0]
        elif dataset_name in ["mutag", "enzymes"]:
            dataset = TUDataset(root='./data', name=dataset_name.upper())
            data = dataset[0]
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        return data, dataset
    except Exception as e:
        st.error(f"データセット読み込みエラー: {e}")
        return None, None

def convert_to_networkx(data):
    """PyTorch GeometricデータをNetworkXに変換"""
    try:
        G = to_networkx(data, to_undirected=True)
        # 孤立ノードを削除
        G.remove_nodes_from(list(nx.isolates(G)))
        return G
    except Exception as e:
        st.error(f"NetworkX変換エラー: {e}")
        return None

class Node2Vec:
    """Node2Vec実装クラス"""
    
    def __init__(self, graph: nx.Graph, dimensions: int = 128, walk_length: int = 80, 
                 num_walks: int = 10, p: float = 1, q: float = 1, workers: int = 1):
        self.graph = graph
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p  # return parameter
        self.q = q  # in-out parameter
        self.workers = workers
        self.walks = []
        self.model = None
        
    def _get_alias_edge(self, src: int, dst: int):
        """エッジの重みを計算"""
        graph = self.graph
        unnormalized_probs = []
        
        for dst_nbr in sorted(graph.neighbors(dst)):
            if dst_nbr == src:
                unnormalized_probs.append(graph[dst][dst_nbr].get('weight', 1) / self.p)
            elif graph.has_edge(dst_nbr, src):
                unnormalized_probs.append(graph[dst][dst_nbr].get('weight', 1))
            else:
                unnormalized_probs.append(graph[dst][dst_nbr].get('weight', 1) / self.q)
        
        norm_const = sum(unnormalized_probs)
        normalized_probs = [float(u_prob) / norm_const for u_prob in unnormalized_probs]
        
        return self._alias_setup(normalized_probs)
    
    def _alias_setup(self, probs):
        """エイリアス法のセットアップ"""
        K = len(probs)
        q = np.zeros(K)
        J = np.zeros(K, dtype=np.int32)
        
        smaller = []
        larger = []
        
        for kk, prob in enumerate(probs):
            q[kk] = K * prob
            if q[kk] < 1.0:
                smaller.append(kk)
            else:
                larger.append(kk)
        
        while len(smaller) > 0 and len(larger) > 0:
            small = smaller.pop()
            large = larger.pop()
            
            J[small] = large
            q[large] = q[large] + q[small] - 1.0
            
            if q[large] < 1.0:
                smaller.append(large)
            else:
                larger.append(large)
        
        return J, q
    
    def _alias_draw(self, J, q):
        """エイリアス法による抽選"""
        K = len(J)
        kk = int(np.floor(np.random.rand() * K))
        if np.random.rand() < q[kk]:
            return kk
        else:
            return J[kk]
    
    def _preprocess_transition_probs(self):
        """遷移確率の前処理"""
        graph = self.graph
        alias_nodes = {}
        
        for node in graph.nodes():
            unnormalized_probs = [graph[node][nbr].get('weight', 1) 
                                for nbr in sorted(graph.neighbors(node))]
            norm_const = sum(unnormalized_probs)
            normalized_probs = [float(u_prob) / norm_const for u_prob in unnormalized_probs]
            alias_nodes[node] = self._alias_setup(normalized_probs)
        
        alias_edges = {}
        
        for edge in graph.edges():
            alias_edges[edge] = self._get_alias_edge(edge[0], edge[1])
            if not graph.is_directed():
                alias_edges[(edge[1], edge[0])] = self._get_alias_edge(edge[1], edge[0])
        
        self.alias_nodes = alias_nodes
        self.alias_edges = alias_edges
    
    def _node2vec_walk(self, walk_length: int, start_node: int):
        """Node2Vecランダムウォーク"""
        graph = self.graph
        alias_nodes = self.alias_nodes
        alias_edges = self.alias_edges
        
        walk = [start_node]
        
        while len(walk) < walk_length:
            cur = walk[-1]
            cur_nbrs = sorted(graph.neighbors(cur))
            
            if len(cur_nbrs) > 0:
                if len(walk) == 1:
                    walk.append(cur_nbrs[self._alias_draw(alias_nodes[cur][0], alias_nodes[cur][1])])
                else:
                    prev = walk[-2]
                    next_node = cur_nbrs[self._alias_draw(alias_edges[(prev, cur)][0], 
                                                        alias_edges[(prev, cur)][1])]
                    walk.append(next_node)
            else:
                break
        
        return walk
    
    def generate_walks(self, progress_callback=None):
        """ランダムウォークを生成"""
        self._preprocess_transition_probs()
        walks = []
        nodes = list(self.graph.nodes())
        
        total_walks = self.num_walks * len(nodes)
        progress = 0
        
        for walk_iter in range(self.num_walks):
            random.shuffle(nodes)
            for node in nodes:
                walk = self._node2vec_walk(self.walk_length, node)
                walks.append([str(node) for node in walk])
                
                progress += 1
                if progress_callback:
                    progress_callback(progress, total_walks)
        
        self.walks = walks
        return walks
    
    def fit(self, **kwargs):
        """Word2Vecモデルを学習"""
        if not self.walks:
            self.generate_walks()
        
        self.model = Word2Vec(
            self.walks,
            vector_size=self.dimensions,
            window=10,
            min_count=0,
            sg=1,
            workers=self.workers,
            **kwargs
        )
        
        return self.model
    
    def get_embeddings(self):
        """ノード埋め込みを取得"""
        if self.model is None:
            raise ValueError("モデルが学習されていません。先にfit()を実行してください。")
        
        embeddings = {}
        for node in self.graph.nodes():
            try:
                embeddings[node] = self.model.wv[str(node)]
            except KeyError:
                # ノードが学習データにない場合は0ベクトル
                embeddings[node] = np.zeros(self.dimensions)
        
        return embeddings

def calculate_network_indicators(G: nx.Graph) -> Dict[str, Any]:
    """ネットワーク指標を計算"""
    indicators = {}
    
    try:
        # 1. ノード中心性
        indicators['degree_centrality'] = nx.degree_centrality(G)
        
        # 連結成分の確認
        if nx.is_connected(G):
            indicators['eigenvector_centrality'] = nx.eigenvector_centrality(G, max_iter=1000)
            indicators['betweenness_centrality'] = nx.betweenness_centrality(G)
            indicators['closeness_centrality'] = nx.closeness_centrality(G)
            # 2. ネットワークの直径
            indicators['diameter'] = nx.diameter(G)
        else:
            # 非連結グラフの場合、最大連結成分で計算
            largest_cc = max(nx.connected_components(G), key=len)
            G_cc = G.subgraph(largest_cc).copy()
            
            indicators['eigenvector_centrality'] = {node: 0 for node in G.nodes()}
            eig_cc = nx.eigenvector_centrality(G_cc, max_iter=1000)
            indicators['eigenvector_centrality'].update(eig_cc)
            
            indicators['betweenness_centrality'] = {node: 0 for node in G.nodes()}
            bet_cc = nx.betweenness_centrality(G_cc)
            indicators['betweenness_centrality'].update(bet_cc)
            
            indicators['closeness_centrality'] = {node: 0 for node in G.nodes()}
            close_cc = nx.closeness_centrality(G_cc)
            indicators['closeness_centrality'].update(close_cc)
            
            indicators['diameter'] = nx.diameter(G_cc)
        
        # 3. 局所クラスタ係数
        indicators['local_clustering'] = nx.clustering(G)
        
        # 4. 大局クラスタ係数
        indicators['global_clustering'] = nx.average_clustering(G)
        
        # 5. 同類性係数
        indicators['assortativity'] = nx.degree_assortativity_coefficient(G)
        
        # 6. ネットワーク密度
        indicators['density'] = nx.density(G)
        
        # 統計情報
        indicators['num_nodes'] = G.number_of_nodes()
        indicators['num_edges'] = G.number_of_edges()
        indicators['num_connected_components'] = nx.number_connected_components(G)
        
    except Exception as e:
        st.error(f"指標計算エラー: {e}")
        return {}
    
    return indicators

def create_network_layout(G: nx.Graph, layout_type: str = "spring"):
    """ネットワークレイアウトを作成"""
    try:
        if layout_type == "spring":
            pos = nx.spring_layout(G, k=1, iterations=50)
        elif layout_type == "circular":
            pos = nx.circular_layout(G)
        elif layout_type == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        elif layout_type == "random":
            pos = nx.random_layout(G)
        else:
            pos = nx.spring_layout(G)
        return pos
    except Exception as e:
        st.error(f"レイアウト作成エラー: {e}")
        return nx.spring_layout(G)

def plot_network_with_centrality(G: nx.Graph, pos: dict, centrality: dict, title: str):
    """中心性指標でネットワークを可視化"""
    try:
        # エッジの座標
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # ノードの座標と中心性値
        node_x = []
        node_y = []
        node_text = []
        node_sizes = []
        node_colors = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            cent_value = centrality.get(node, 0)
            node_text.append(f'ノード {node}<br>中心性: {cent_value:.3f}')
            node_sizes.append(max(10, cent_value * 50))  # サイズを調整
            node_colors.append(cent_value)
        
        # Plotlyグラフ作成
        fig = go.Figure()
        
        # エッジを追加
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines',
            name='エッジ'
        ))
        
        # ノードを追加
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_text,
            marker=dict(
                size=node_sizes,
                color=node_colors,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="中心性"),
                line=dict(width=2, color='white')
            ),
            name='ノード'
        ))
        
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20,l=5,r=5,t=40),
            annotations=[ dict(
                text="",
                showarrow=False,
                xref="paper", yref="paper",
                x=0.005, y=-0.002,
                xanchor='left', yanchor='bottom',
                font=dict(color='#888', size=12)
            )],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=500
        )
        
        return fig
    except Exception as e:
        st.error(f"可視化エラー: {e}")
        return go.Figure()

def create_centrality_comparison(indicators: Dict[str, Any]):
    """中心性指標の比較チャート"""
    try:
        centrality_types = ['degree_centrality', 'eigenvector_centrality', 
                          'betweenness_centrality', 'closeness_centrality']
        
        comparison_data = []
        for cent_type in centrality_types:
            if cent_type in indicators:
                centrality = indicators[cent_type]
                for node, value in centrality.items():
                    comparison_data.append({
                        'ノード': str(node),
                        '中心性タイプ': cent_type.replace('_centrality', '').title(),
                        '値': float(value)
                    })
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            
            fig = px.box(
                df, 
                x='中心性タイプ', 
                y='値',
                title='中心性指標の分布比較',
                color='中心性タイプ'
            )
            
            fig.update_layout(height=400)
            return fig
        else:
            return go.Figure()
    except Exception as e:
        st.error(f"比較チャート作成エラー: {e}")
        return go.Figure()

def create_node2vec_tab(G: nx.Graph):
    """Node2Vecタブの内容"""
    st.header("🚶 Node2Vec ランダムウォーク可視化")
    
    # セッション状態でwalksを保存
    if 'node2vec_walks' not in st.session_state:
        st.session_state.node2vec_walks = []
    if 'node2vec_embeddings' not in st.session_state:
        st.session_state.node2vec_embeddings = {}
    if 'force_realtime_tab' not in st.session_state:
        st.session_state.force_realtime_tab = False
    
    # パラメータ設定
    st.subheader("⚙️ パラメータ設定")
    
    col1, col2 = st.columns(2)
    with col1:
        dimensions = st.slider("埋め込み次元数", 8, 256, 64)
        walk_length = st.slider("ウォーク長", 10, 100, 30)
        num_walks = st.slider("ウォーク数/ノード", 1, 20, 5)
    
    with col2:
        p = st.slider("戻りパラメータ (p)", 0.1, 4.0, 1.0, 0.1)
        q = st.slider("進出パラメータ (q)", 0.1, 4.0, 1.0, 0.1)
        
        # パラメータ説明
        st.info("""
        **p値**: 戻る確率を制御
        - p < 1: 戻りやすい（局所探索）
        - p > 1: 戻りにくい
        
        **q値**: 新しいノードへの移動確率を制御
        - q < 1: 幅優先探索的
        - q > 1: 深さ優先探索的
        """)
    
    # 実行制御（セレクトボックスを使用）
    st.markdown("---")
    
    # 実行状態の確認
    has_data = bool(st.session_state.node2vec_walks and st.session_state.node2vec_embeddings)
    
    if has_data:
        st.success("✅ Node2Vec実行済み")
        st.info(f"📊 ウォーク数: {len(st.session_state.node2vec_walks)}, 埋め込み数: {len(st.session_state.node2vec_embeddings)}")
        
        # 再実行オプション
        node2vec_action = st.selectbox(
            "Node2Vec操作:",
            ["待機", "再実行"],
            key="node2vec_action_select"
        )
        
        if node2vec_action == "再実行":
            st.warning("⚠️ 再実行すると既存のデータが上書きされます")
            execute_node2vec = True
        else:
            execute_node2vec = False
    else:
        st.info("🚀 Node2Vecを実行してください")
        node2vec_action = st.selectbox(
            "Node2Vec操作:",
            ["待機", "実行"],
            key="node2vec_first_run_select"
        )
        
        execute_node2vec = (node2vec_action == "実行")
    
    if execute_node2vec:
        
        # Node2Vecインスタンス作成
        node2vec = Node2Vec(
            G, 
            dimensions=dimensions, 
            walk_length=walk_length, 
            num_walks=num_walks,
            p=p, 
            q=q
        )
        
        # プログレスバー
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def progress_callback(current, total):
            progress = current / total
            progress_bar.progress(progress)
            status_text.text(f"ランダムウォーク生成中: {current}/{total} ({progress:.1%})")
        
        # ランダムウォーク生成
        with st.spinner("ランダムウォークを生成中..."):
            walks = node2vec.generate_walks(progress_callback)
        
        status_text.text("Word2Vec学習中...")
        
        # Word2Vec学習
        with st.spinner("Word2Vec学習中..."):
            model = node2vec.fit()
            embeddings = node2vec.get_embeddings()
        
        # セッション状態に保存
        st.session_state.node2vec_walks = walks
        st.session_state.node2vec_embeddings = embeddings
        
        progress_bar.empty()
        status_text.empty()
        
        # 結果表示
        st.success(f"Node2Vec完了！{len(walks)}個のウォークを生成しました")
        st.info("✅ 実行完了！他のタブを選択してください。")
        
        # セッション状態でタブを管理
        if 'active_tab' not in st.session_state:
            st.session_state.active_tab = 0
            
        # Node2Vec実行済みの場合のみタブを表示
        if not (st.session_state.node2vec_walks and st.session_state.node2vec_embeddings):
            st.info("👆 Node2Vecを実行するとタブが表示されます")
            return
        
        # タブで結果表示
        tab_names = ["埋め込み可視化", "ウォーク統計", "リアルタイム可視化", "埋め込みデータ"]
        
        # アニメーション中はタブ選択を無効化
        if st.session_state.get('animation_running', False):
            st.warning("🎬 アニメーション実行中 - タブ切り替えは無効です")
            # アニメーション中は強制的にリアルタイム可視化を表示
            selected_tab = "リアルタイム可視化"
            # 無効化されたラジオボタンを表示
            st.radio("タブを選択", tab_names, 
                    index=2,  # リアルタイム可視化のインデックス
                    horizontal=True, 
                    disabled=True,
                    key="disabled_tab_selector")
        else:
            # 通常時のタブ選択
            selected_tab = st.radio("タブを選択", tab_names, 
                                   index=st.session_state.active_tab, 
                                   horizontal=True, 
                                   key="node2vec_tab_selector")
            
            # タブインデックスを更新
            if selected_tab in tab_names:
                st.session_state.active_tab = tab_names.index(selected_tab)
        
        # デバッグ情報（一時的）
        with st.expander("🔧 デバッグ情報"):
            st.write(f"選択されたタブ: {selected_tab}")
            st.write(f"アクティブタブインデックス: {st.session_state.active_tab}")
            st.write(f"アニメーション実行中: {st.session_state.get('animation_running', False)}")
            st.write(f"ウォークデータ数: {len(st.session_state.get('node2vec_walks', []))}")
            st.write(f"埋め込みデータ数: {len(st.session_state.get('node2vec_embeddings', {}))}")
            st.write(f"Node2Vec実行済み: {bool(st.session_state.get('node2vec_walks') and st.session_state.get('node2vec_embeddings'))}")
            st.write(f"Node2Vec操作選択: {st.session_state.get('node2vec_action_select', 'なし')}")
            st.write(f"初回実行選択: {st.session_state.get('node2vec_first_run_select', 'なし')}")
        
        # アニメーション中は他のタブ内容を表示しない
        if st.session_state.get('animation_running', False) and selected_tab != "リアルタイム可視化":
            st.error("🚫 アニメーション実行中は他のタブを表示できません")
            return
        
        if selected_tab == "埋め込み可視化":
            # 埋め込みデータの確認
            if not st.session_state.node2vec_embeddings:
                st.warning("⚠️ 埋め込みデータがありません。先にNode2Vecを実行してください。")
                return
            
            try:
                st.write("🔍 埋め込み可視化を開始しています...")
                
                # 次元削減
                embedding_matrix = np.array([st.session_state.node2vec_embeddings[node] for node in G.nodes()])
                st.write(f"✅ 埋め込み行列作成完了: {embedding_matrix.shape}")
                
            except Exception as e:
                st.error(f"❌ 埋め込み行列作成エラー: {e}")
                st.write("利用可能なノード:", list(G.nodes())[:10])
                st.write("埋め込みキー:", list(st.session_state.node2vec_embeddings.keys())[:10])
                return
            
            # 可視化手法選択
            viz_method = st.selectbox("可視化手法", ["t-SNE", "PCA", "UMAP"])
            
            try:
                st.write(f"🎯 {viz_method}による次元削減を実行中...")
                
                if viz_method == "t-SNE":
                    reducer = TSNE(n_components=2, random_state=42)
                elif viz_method == "PCA":
                    reducer = PCA(n_components=2, random_state=42)
                else:  # UMAP
                    reducer = umap.UMAP(n_components=2, random_state=42)
            
                with st.spinner(f"{viz_method}による次元削減中..."):
                    embedding_2d = reducer.fit_transform(embedding_matrix)
                
                st.write(f"✅ 次元削減完了: {embedding_2d.shape}")
                
                # 可視化
                fig = go.Figure()
                
                # ノードをプロット
                fig.add_trace(go.Scatter(
                    x=embedding_2d[:, 0],
                    y=embedding_2d[:, 1],
                    mode='markers+text',
                    text=[str(node) for node in G.nodes()],
                    textposition="middle center",
                    marker=dict(
                        size=10,
                        color=list(range(len(G.nodes()))),
                        colorscale='Viridis',
                        showscale=True,
                        colorbar=dict(title="ノードID")
                    ),
                    hovertemplate='<b>ノード %{text}</b><br>' +
                                'X: %{x:.3f}<br>' +
                                'Y: %{y:.3f}<extra></extra>',
                    name='ノード'
                ))
                
                fig.update_layout(
                    title=f"Node2Vec埋め込み可視化 ({viz_method})",
                    xaxis_title=f"{viz_method} 第1成分",
                    yaxis_title=f"{viz_method} 第2成分",
                    height=600
                )
                
                st.plotly_chart(fig, use_container_width=True)
                st.success("🎉 埋め込み可視化完了！")
                
            except Exception as e:
                st.error(f"❌ 可視化処理エラー: {e}")
                import traceback
                st.code(traceback.format_exc())
        
        elif selected_tab == "ウォーク統計":
            # ウォークデータの確認
            if not st.session_state.node2vec_walks:
                st.warning("⚠️ ウォークデータがありません。先にNode2Vecを実行してください。")
                return
            
            # ウォーク統計
            st.subheader("ランダムウォーク統計")
            
            walks = st.session_state.node2vec_walks
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("総ウォーク数", len(walks))
            with col2:
                avg_length = np.mean([len(walk) for walk in walks])
                st.metric("平均ウォーク長", f"{avg_length:.1f}")
            with col3:
                unique_nodes = len(set([node for walk in walks for node in walk]))
                st.metric("訪問ノード数", unique_nodes)
            
            # ウォーク長分布
            walk_lengths = [len(walk) for walk in walks]
            fig_hist = go.Figure(data=[go.Histogram(x=walk_lengths, nbinsx=20)])
            fig_hist.update_layout(
                title="ウォーク長の分布",
                xaxis_title="ウォーク長",
                yaxis_title="頻度"
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            
            # サンプルウォーク表示
            st.subheader("サンプルウォーク")
            sample_walks = random.sample(walks, min(5, len(walks)))
            for i, walk in enumerate(sample_walks):
                st.text(f"ウォーク {i+1}: {' → '.join(walk)}")
        
        elif selected_tab == "リアルタイム可視化":
            # ウォークデータの確認
            if not st.session_state.node2vec_walks:
                st.warning("⚠️ ウォークデータがありません。先にNode2Vecを実行してください。")
                st.info("👆 Node2Vec実行後、このタブでアニメーションを楽しめます！")
                return
            
            # リアルタイム可視化
            st.subheader("🎬 ランダムウォーク アニメーション")
            
            # アニメーション設定（ボタンなし）
            col1, col2 = st.columns(2)
            with col1:
                show_path_history = st.checkbox("パス履歴を表示", value=True)
                max_steps = st.slider("最大ステップ数", 5, 50, 20)
            with col2:
                highlight_current = st.checkbox("現在ノードを強調", value=True)
            
            # セッション状態でアニメーション制御
            if 'animation_running' not in st.session_state:
                st.session_state.animation_running = False
            if 'animation_step' not in st.session_state:
                st.session_state.animation_step = 0
            if 'sample_walk' not in st.session_state:
                st.session_state.sample_walk = []
            if 'graph_pos' not in st.session_state:
                st.session_state.graph_pos = {}
            
            # セッション状態からwalksを取得
            walks = st.session_state.node2vec_walks
            
            # アニメーション制御（完全にボタンなし）
            st.subheader("🎮 アニメーション制御")
            
            # セレクトボックスによる操作選択
            animation_action = st.selectbox(
                "🎬 アニメーション操作:",
                ["停止", "開始", "一時停止", "続行", "リセット"],
                index=0,
                key="animation_action_selector"
            )
            
            # セレクトボックスの選択に基づく操作実行
            animation_running = st.session_state.get('animation_running', False)
            
            # 操作実行
            if animation_action == "開始" and not animation_running:
                if walks:
                    # グラフレイアウト
                    st.session_state.graph_pos = nx.spring_layout(G, seed=42)
                    
                    # 適度な長さのウォークを選択
                    suitable_walks = [w for w in walks if len(w) >= 5]
                    if suitable_walks:
                        selected_walk = random.choice(suitable_walks)[:max_steps]
                        st.session_state.sample_walk = selected_walk
                    else:
                        selected_walk = random.choice(walks)[:max_steps]
                        st.session_state.sample_walk = selected_walk
                    
                    # アニメーション開始（タブを固定）
                    st.session_state.animation_step = 0
                    st.session_state.animation_running = True
                    st.session_state.paused = False
                    st.session_state.active_tab = 2  # リアルタイム可視化タブに固定
                    st.success("🎬 アニメーション開始！タブが固定されました。")
                else:
                    st.error("ウォークデータがありません。先にNode2Vecを実行してください。")
            
            elif animation_action == "一時停止" and animation_running:
                st.session_state.animation_running = False
                st.session_state.paused = True
                st.info("⏸️ アニメーション一時停止")
            
            elif animation_action == "続行" and st.session_state.get('paused', False):
                st.session_state.animation_running = True
                st.session_state.paused = False
                st.info("▶️ アニメーション続行")
            
            elif animation_action == "リセット":
                st.session_state.animation_running = False
                st.session_state.animation_step = 0
                st.session_state.sample_walk = []
                st.session_state.paused = False
                st.info("🔄 アニメーションリセット - タブ切り替えが有効になりました")
            
            # スライダーでアニメーション速度を調整
            st.markdown("---")
            animation_speed = st.slider(
                "🕓 アニメーション速度 (秒)", 
                min_value=0.1, 
                max_value=3.0, 
                value=1.0, 
                step=0.1,
                key="anim_speed_slider"
            )
            
            # 現在の状態表示
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.session_state.get('animation_running', False):
                    st.success("🎬 実行中")
                elif st.session_state.get('paused', False):
                    st.warning("⏸️ 一時停止")
                else:
                    st.info("⏹️ 停止中")
            
            with col2:
                if st.session_state.get('sample_walk', []):
                    st.metric("進捗", f"{st.session_state.get('animation_step', 0)}/{len(st.session_state.sample_walk)}")
            
            with col3:
                st.metric("ウォーク数", len(walks))
            
            # アニメーション実行
            if st.session_state.get('animation_running', False) and st.session_state.get('sample_walk', []):
                sample_walk = st.session_state.sample_walk
                pos = st.session_state.graph_pos
                
                # プログレスバー
                progress = st.progress(st.session_state.animation_step / len(sample_walk))
                step_info = st.empty()
                
                # 現在のステップでの可視化
                current_path = sample_walk[:st.session_state.animation_step + 1]
                
                # グラフの基本構造
                edge_x, edge_y = [], []
                for edge in G.edges():
                    if edge[0] in pos and edge[1] in pos:
                        x0, y0 = pos[edge[0]]
                        x1, y1 = pos[edge[1]]
                        edge_x.extend([x0, x1, None])
                        edge_y.extend([y0, y1, None])
                
                # パス描画
                path_x, path_y = [], []
                if show_path_history and len(current_path) > 1:
                    for i in range(len(current_path)-1):
                        try:
                            node1, node2 = int(current_path[i]), int(current_path[i+1])
                            if node1 in pos and node2 in pos:
                                x0, y0 = pos[node1]
                                x1, y1 = pos[node2]
                                path_x.extend([x0, x1, None])
                                path_y.extend([y0, y1, None])
                        except (ValueError, KeyError):
                            continue
                
                # ノード座標と色
                node_x = [pos[node][0] for node in G.nodes() if node in pos]
                node_y = [pos[node][1] for node in G.nodes() if node in pos]
                
                visited_nodes = [int(n) for n in current_path]
                current_node = int(current_path[-1]) if current_path else None
                
                node_colors = []
                node_sizes = []
                for node in G.nodes():
                    if node not in pos:
                        continue
                    if highlight_current and node == current_node:
                        node_colors.append('red')
                        node_sizes.append(25)
                    elif node in visited_nodes:
                        node_colors.append('orange')
                        node_sizes.append(15)
                    else:
                        node_colors.append('lightblue')
                        node_sizes.append(10)
                
                # プロット作成
                fig = go.Figure()
                
                # エッジ
                if edge_x:
                    fig.add_trace(go.Scatter(
                        x=edge_x, y=edge_y,
                        line=dict(width=1, color='#cccccc'),
                        hoverinfo='none',
                        mode='lines',
                        showlegend=False
                    ))
                
                # パス
                if path_x and show_path_history:
                    fig.add_trace(go.Scatter(
                        x=path_x, y=path_y,
                        line=dict(width=4, color='red'),
                        hoverinfo='none',
                        mode='lines',
                        name='ウォークパス',
                        showlegend=False
                    ))
                
                # ノード
                if node_x:
                    fig.add_trace(go.Scatter(
                        x=node_x, y=node_y,
                        mode='markers+text',
                        text=[str(node) for node in G.nodes() if node in pos],
                        marker=dict(size=node_sizes, color=node_colors, line=dict(width=1, color='white')),
                        textposition="middle center",
                        textfont=dict(size=8),
                        showlegend=False,
                        hovertemplate='ノード %{text}<extra></extra>'
                    ))
                
                fig.update_layout(
                    title=f"ステップ {st.session_state.animation_step + 1}/{len(sample_walk)}: 現在のノード = {current_path[-1] if current_path else 'なし'}",
                    showlegend=False,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    height=500,
                    margin=dict(t=50, b=20, l=20, r=20)
                )
                
                # プロット表示
                st.plotly_chart(fig, use_container_width=True)
                
                # ステップ情報
                step_info.info(f"ウォークパス: {' → '.join(current_path)}")
                
                # 次のステップへ自動進行
                if st.session_state.animation_step < len(sample_walk) - 1:
                    # 少し待機してから次のステップへ進む
                    placeholder = st.empty()
                    with placeholder.container():
                        time.sleep(st.session_state.get('anim_speed_slider', 1.0))
                    placeholder.empty()
                    
                    # 次のステップに進む（自動進行のためにrerunは必要）
                    st.session_state.animation_step += 1
                    # アニメーション継続のため最小限のrerunを使用
                    time.sleep(0.1)  # 短い遅延
                    st.rerun()
                else:
                    # アニメーション完了
                    st.session_state.animation_running = False
                    st.success("🎉 アニメーション完了！タブ切り替えが有効になりました。")
                    progress.empty()
                    
            elif not st.session_state.sample_walk and st.session_state.animation_running:
                st.warning("アニメーション用のウォークデータがありません。先にNode2Vecを実行してください。")
                st.session_state.animation_running = False
            
            # 静的なサンプル表示
            if not st.session_state.animation_running:
                st.subheader("📊 サンプルウォーク一覧")
                walks = st.session_state.node2vec_walks
                if walks:
                    # 最初の5つのウォークを表示
                    sample_walks_display = walks[:5]
                    for i, walk in enumerate(sample_walks_display):
                        walk_str = ' → '.join(walk[:10])  # 最初の10ステップのみ表示
                        if len(walk) > 10:
                            walk_str += f" ... (計{len(walk)}ステップ)"
                        st.text(f"ウォーク {i+1}: {walk_str}")
                else:
                    st.info("ウォークデータがありません。Node2Vecを実行してください。")
        
        elif selected_tab == "埋め込みデータ":
            # 埋め込みデータの確認
            if not st.session_state.node2vec_embeddings:
                st.warning("⚠️ 埋め込みデータがありません。先にNode2Vecを実行してください。")
                return
            
            # 埋め込みデータ表示
            st.subheader("ノード埋め込みベクトル")
            
            embeddings = st.session_state.node2vec_embeddings
            dimensions = len(list(embeddings.values())[0]) if embeddings else 0
            
            if embeddings:
                embedding_df = pd.DataFrame(
                    [embeddings[node] for node in G.nodes()],
                    index=[f"ノード_{node}" for node in G.nodes()],
                    columns=[f"次元_{i}" for i in range(dimensions)]
                )
                
                st.dataframe(embedding_df)
                
                # 類似度計算
                st.subheader("ノード類似度")
                selected_node = st.selectbox("基準ノード", list(G.nodes()))
                
                if selected_node is not None:
                    similarities = {}
                    base_embedding = embeddings[selected_node]
                    
                    for node in G.nodes():
                        if node != selected_node:
                            sim = np.dot(base_embedding, embeddings[node]) / (
                                np.linalg.norm(base_embedding) * np.linalg.norm(embeddings[node]))
                            similarities[node] = sim
                    
                    # 類似度順にソート
                    sorted_similarities = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
                    
                    sim_df = pd.DataFrame([
                        {"ノード": str(node), "コサイン類似度": float(sim)}
                        for node, sim in sorted_similarities
                    ])
                    st.dataframe(sim_df, use_container_width=True)
            else:
                st.info("埋め込みデータがありません。先にNode2Vecを実行してください。")

# メイン処理
def main():
    # データセット読み込み
    data, dataset = load_dataset(dataset_types[selected_dataset])
    
    if data is None:
        st.error("データセットの読み込みに失敗しました")
        return
    
    # NetworkXに変換
    G = convert_to_networkx(data)
    
    if G is None:
        st.error("NetworkXへの変換に失敗しました")
        return
    
    # データセット情報表示
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("ノード数", G.number_of_nodes())
    with col2:
        st.metric("エッジ数", G.number_of_edges())
    with col3:
        st.metric("連結成分数", nx.number_connected_components(G))
    
    # タブ作成
    tab1, tab2 = st.tabs(["📈 ネットワーク指標", "🚶 Node2Vec"])
    
    with tab1:
        # ネットワーク指標計算
        with st.spinner("ネットワーク指標を計算中..."):
            indicators = calculate_network_indicators(G)
        
        if not indicators:
            st.error("指標計算に失敗しました")
            return
        
        # レイアウト選択
        st.sidebar.header("🎨 可視化設定")
        layout_type = st.sidebar.selectbox(
            "レイアウトアルゴリズム",
            ["spring", "circular", "kamada_kawai", "random"],
            index=0
        )
        
        pos = create_network_layout(G, layout_type)
        
        # 指標結果表示
        st.header("📈 ネットワーク指標結果")
        
        # 基本統計
        st.subheader("基本統計")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("ネットワーク密度", f"{indicators['density']:.3f}")
        with col2:
            st.metric("直径", indicators['diameter'])
        with col3:
            st.metric("大局クラスタ係数", f"{indicators['global_clustering']:.3f}")
        with col4:
            st.metric("同類性係数", f"{indicators['assortativity']:.3f}")
        
        # 中心性可視化
        st.subheader("🎯 中心性指標による可視化")
        
        centrality_options = {
            "次数中心性": "degree_centrality",
            "固有ベクトル中心性": "eigenvector_centrality", 
            "媒介中心性": "betweenness_centrality",
            "近接中心性": "closeness_centrality"
        }
        
        selected_centrality = st.selectbox(
            "中心性指標を選択",
            list(centrality_options.keys())
        )
        
        centrality_key = centrality_options[selected_centrality]
        if centrality_key in indicators:
            fig = plot_network_with_centrality(
                G, pos, indicators[centrality_key], 
                f"ネットワーク可視化 - {selected_centrality}"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # 中心性比較
        st.subheader("📊 中心性指標比較")
        fig_comparison = create_centrality_comparison(indicators)
        if fig_comparison.data:
            st.plotly_chart(fig_comparison, use_container_width=True)
        
        # 詳細データ表示
        st.subheader("📋 詳細データ")
        
        detail_tab1, detail_tab2, detail_tab3 = st.tabs(["中心性データ", "局所クラスタ係数", "基本情報"])
        
        with detail_tab1:
            if centrality_key in indicators:
                centrality_df = pd.DataFrame([
                    {"ノード": str(node), "中心性値": float(value)} 
                    for node, value in indicators[centrality_key].items()
                ]).sort_values("中心性値", ascending=False)
                st.dataframe(centrality_df, use_container_width=True)
        
        with detail_tab2:
            clustering_df = pd.DataFrame([
                {"ノード": str(node), "局所クラスタ係数": float(value)}
                for node, value in indicators['local_clustering'].items()
            ]).sort_values("局所クラスタ係数", ascending=False)
            st.dataframe(clustering_df, use_container_width=True)
        
        with detail_tab3:
            info_data = {
                "指標": [
                    "ノード数", "エッジ数", "連結成分数", "ネットワーク密度",
                    "直径", "大局クラスタ係数", "同類性係数"
                ],
                "値": [
                    str(indicators['num_nodes']),
                    str(indicators['num_edges']), 
                    str(indicators['num_connected_components']),
                    f"{indicators['density']:.3f}",
                    str(indicators['diameter']),
                    f"{indicators['global_clustering']:.3f}",
                    f"{indicators['assortativity']:.3f}"
                ]
            }
            info_df = pd.DataFrame(info_data)
            st.dataframe(info_df, use_container_width=True)
    
    with tab2:
        # Node2Vecタブの内容
        create_node2vec_tab(G)

if __name__ == "__main__":
    main()
