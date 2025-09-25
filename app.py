# app.py
import streamlit as st
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pyvis.network import Network
import pathlib
import time
from functools import wraps

# Import our backend functions
from fetcher import fetch_papers
from engine import create_embeddings, get_recommendations

# --- Page Configuration ---
st.set_page_config(
    page_title="ARIA: AI Research Intelligence Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- State Management ---
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'query' not in st.session_state:
    st.session_state.query = ""

# --- Helper Functions ---
def validate_query(query):
    """Validate and clean user queries."""
    if not query or len(query.strip()) < 3:
        return False, "Query must be at least 3 characters long"
    if len(query) > 500:
        return False, "Query is too long (max 500 characters)"
    return True, query.strip()

def timing_decorator(func):
    """Decorator to time function execution and display in sidebar."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        st.sidebar.info(f"⌛ {func.__name__}: {end_time - start_time:.2f}s")
        return result
    return wrapper

# --- Caching & Core Logic ---
@st.cache_resource
def load_model():
    """Load the SentenceTransformer model and cache it."""
    return SentenceTransformer('intfloat/e5-large-v2')

@st.cache_data(ttl=3600) # Cache for 1 hour
def cached_fetch_and_embed(query, max_results, _model):
    """Cache the entire fetch and embed pipeline."""
    papers_df = fetch_papers(query=query, max_results=max_results)
    if not papers_df.empty:
        papers_with_embeddings_df = create_embeddings(papers_df, _model)
        return papers_with_embeddings_df
    return pd.DataFrame()

@timing_decorator
def create_knowledge_graph(df, similarity_threshold=0.75):
    """Enhanced knowledge graph with dynamic thresholds and better visuals."""
    if df.empty or 'embeddings' not in df.columns:
        return None
        
    net = Network(height="750px", width="100%", bgcolor="#1e1e1e", font_color="white", notebook=True)
    
    top_papers = df.head(20) # Use a fixed number for the graph
    embeddings = np.array([e for e in top_papers['embeddings'].tolist() if e is not None])
    if embeddings.shape[0] < 2: return None # Need at least 2 papers to draw a graph

    similarity_matrix = cosine_similarity(embeddings)
    
    # Dynamic threshold adjustment
    # Flatten the upper triangle of the matrix to get all edge weights
    edge_weights = similarity_matrix[np.triu_indices(len(embeddings), k=1)]
    if len(edge_weights) > 0 and np.percentile(edge_weights, 95) > similarity_threshold:
        # If the top 5% of edges are much higher, adjust threshold to be more selective
        similarity_threshold = np.percentile(edge_weights, 95)
        st.sidebar.info(f"Adjusted graph threshold to {similarity_threshold:.2f}")

    # Color-code nodes by similarity score
    max_sim = top_papers['similarity'].max()
    min_sim = top_papers['similarity'].min()
    
    for i, row in top_papers.iterrows():
        normalized_score = (row['similarity'] - min_sim) / (max_sim - min_sim + 1e-6)
        color = f"hsl({normalized_score * 120}, 80%, 50%)" # Red to Green HSL gradient
        
        net.add_node(
            i,
            label=f"{row['title'][:35]}...",
            title=f"Title: {row['title']}\nScore: {row['similarity']:.3f}\nAuthors: {', '.join(row['authors'][:2])}",
            color=color,
            value=float(15 + normalized_score * 20)
        )
    
    top_indices = top_papers.index.tolist()
    for i in range(len(top_indices)):
        for j in range(i + 1, len(top_indices)):
            if similarity_matrix[i, j] > similarity_threshold:
                edge_weight = similarity_matrix[i, j]
                net.add_edge(
                    top_indices[i], 
                    top_indices[j],
                    value=float(edge_weight),
                    width=float(1 + edge_weight * 4),
                    color=f"rgba(120, 160, 255, {0.3 + edge_weight * 0.6})"
                )
    
    return net

# --- UI Layout ---
st.title("ARIA: AI Research Intelligence Assistant 🧠")
st.markdown("Discover and explore academic papers with the power of semantic search and visualization.")

# Sidebar Controls
st.sidebar.header("⚙️ Search Settings")
max_results = st.sidebar.slider("Max papers to fetch", 10, 150, 50, 10)
graph_threshold = st.sidebar.slider("Graph similarity threshold", 0.50, 0.95, 0.80, 0.05)

# Main Search Input
query_input = st.text_input("Enter your research topic", st.session_state.query, placeholder="e.g., 'transformer attention mechanisms'")

if query_input != st.session_state.query:
    st.session_state.query = query_input
    # No rerun here, wait for button click

search_button = st.button("🔍 Find Papers", type="primary")

# Query Suggestions
if not st.session_state.query:
    st.info("💡 Or try an example query:")
    example_queries = ["federated learning privacy", "computer vision medical imaging", "causal inference in economics"]
    cols = st.columns(len(example_queries))
    for i, example in enumerate(example_queries):
        if cols[i].button(example):
            st.session_state.query = example
            st.rerun()

# --- Main Logic Execution ---
if search_button:
    is_valid, message = validate_query(st.session_state.query)
    if not is_valid:
        st.error(message)
    else:
        with st.spinner(f"Fetching and analyzing papers for '{st.session_state.query}'..."):
            model = load_model()
            # Use a single cached function for fetching and embedding
            papers_with_embeddings = cached_fetch_and_embed(st.session_state.query, max_results, model)
            
            if not papers_with_embeddings.empty:
                ranked_papers = get_recommendations(st.session_state.query, papers_with_embeddings, model)
                st.session_state.results_df = ranked_papers
            else:
                st.session_state.results_df = None

# --- Results Display ---
if st.session_state.results_df is not None:
    st.markdown("---")
    st.subheader("📊 Results Overview")
    
    res_df = st.session_state.results_df
    col1, col2, col3 = st.columns(3)
    col1.metric("Papers Found", len(res_df))
    col2.metric("Avg. Relevance Score", f"{res_df['similarity'].mean():.3f}")
    
    csv = res_df.to_csv(index=False).encode('utf-8')
    col3.download_button("📁 Download Results (CSV)", csv, f"aria_results_{st.session_state.query[:20]}.csv", "text/csv")

    # --- TABS ---
    tab_list, tab_graph, tab_analytics = st.tabs(["📄 Paper List", "🕸️ Knowledge Graph", "📈 Analytics"])

    with tab_list:
        st.markdown(f"#### Top {len(res_df)} papers related to '{st.session_state.query}'")
        for index, row in res_df.iterrows():
            with st.expander(f"**{row['similarity']:.3f}** - {row['title']}"):
                st.write(f"**Authors:** {', '.join(row['authors'][:3])}{' et al.' if len(row['authors']) > 3 else ''}")
                st.write(f"**Published:** {row.get('published', 'N/A')}")
                st.markdown(f"**[Read Paper on arXiv]({row['pdf_link']})**")
                st.caption(f"Summary: {row['summary'][:400]}...")

    with tab_graph:
        st.write("This graph visualizes the semantic connections between the top papers. Papers that are very similar are linked together.")
        with st.spinner("Generating interactive visualization..."):
            graph = create_knowledge_graph(res_df, graph_threshold)
            if graph:
                # Save to a temporary file to display
                graph_html_path = "knowledge_graph.html"
                graph.save_graph(graph_html_path)
                with open(graph_html_path, 'r', encoding='utf-8') as f:
                    st.components.v1.html(f.read(), height=800)
            else:
                st.warning("Not enough related papers found to generate a meaningful graph.")

    with tab_analytics:
        st.subheader("Relevance Score Distribution")
        st.write("This chart shows the distribution of similarity scores. A distribution skewed to the right indicates highly relevant results.")
        st.bar_chart(res_df, x='title', y='similarity')
        
        st.subheader("Top Authors")
        authors = res_df.explode('authors')['authors'].value_counts().head(10)
        st.bar_chart(authors)