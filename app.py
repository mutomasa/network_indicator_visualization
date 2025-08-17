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
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Any
import warnings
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
                        'ノード': node,
                        '中心性タイプ': cent_type.replace('_centrality', '').title(),
                        '値': value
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
    
    tab1, tab2, tab3 = st.tabs(["中心性データ", "局所クラスタ係数", "基本情報"])
    
    with tab1:
        if centrality_key in indicators:
            centrality_df = pd.DataFrame([
                {"ノード": node, "中心性値": value} 
                for node, value in indicators[centrality_key].items()
            ]).sort_values("中心性値", ascending=False)
            st.dataframe(centrality_df, use_container_width=True)
    
    with tab2:
        clustering_df = pd.DataFrame([
            {"ノード": node, "局所クラスタ係数": value}
            for node, value in indicators['local_clustering'].items()
        ]).sort_values("局所クラスタ係数", ascending=False)
        st.dataframe(clustering_df, use_container_width=True)
    
    with tab3:
        info_data = {
            "指標": [
                "ノード数", "エッジ数", "連結成分数", "ネットワーク密度",
                "直径", "大局クラスタ係数", "同類性係数"
            ],
            "値": [
                indicators['num_nodes'],
                indicators['num_edges'], 
                indicators['num_connected_components'],
                f"{indicators['density']:.3f}",
                indicators['diameter'],
                f"{indicators['global_clustering']:.3f}",
                f"{indicators['assortativity']:.3f}"
            ]
        }
        info_df = pd.DataFrame(info_data)
        st.dataframe(info_df, use_container_width=True)

if __name__ == "__main__":
    main()
