# engine.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def create_embeddings(df, model, batch_size=32):
    """
    Create embeddings with error handling and batching to manage memory.
    """
    if df.empty or 'summary' not in df.columns:
        return df
        
    try:
        summaries = df['summary'].tolist()
        # Ensure all summaries are strings
        summaries_with_prefix = ["passage: " + str(s) for s in summaries]
        
        print(f"Generating embeddings for {len(summaries_with_prefix)} summaries in batches of {batch_size}...")
        
        embeddings = model.encode(
            summaries_with_prefix, 
            batch_size=batch_size, 
            show_progress_bar=True
        )
        
        df['embeddings'] = list(embeddings)
        print("Embeddings generated successfully.")
        return df
        
    except Exception as e:
        st.error(f"An error occurred during embedding generation: {str(e)}")
        # Return the original dataframe without embeddings
        return df.assign(embeddings=None)

def get_recommendations(query, df_with_embeddings, model):
    """
    Ranks papers based on cosine similarity.
    """
    if df_with_embeddings.empty or 'embeddings' not in df_with_embeddings.columns or df_with_embeddings['embeddings'].isnull().all():
        return df_with_embeddings

    query_with_prefix = "query: " + query
    query_embedding = model.encode([query_with_prefix])
    
    paper_embeddings = np.array(df_with_embeddings['embeddings'].tolist())
    
    similarities = cosine_similarity(query_embedding, paper_embeddings)[0]
    
    df_with_embeddings['similarity'] = similarities
    
    ranked_df = df_with_embeddings.sort_values(by='similarity', ascending=False)
    
    return ranked_df