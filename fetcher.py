# fetcher.py
import arxiv
import pandas as pd
import streamlit as st
import time

def fetch_papers(query="machine learning", max_results=100, retry_attempts=3):
    """
    Enhanced fetcher with error handling, data validation, and retries.
    """
    if not query or not query.strip():
        st.warning("Query cannot be empty.")
        return pd.DataFrame()

    print(f"Searching arXiv for '{query}'...")
    
    for attempt in range(retry_attempts):
        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate
            )
            
            papers_data = []
            results_generator = search.results()

            for result in results_generator:
                # Skip papers with missing essential data
                if not result.title or not result.summary:
                    continue
                
                paper_info = {
                    'title': result.title.strip(),
                    'authors': [author.name for author in result.authors] or ['Unknown'],
                    'summary': result.summary.strip().replace('\n', ' '),
                    'pdf_link': result.pdf_url,
                    'published': result.published.date() if result.published else None
                }
                papers_data.append(paper_info)
            
            if not papers_data:
                # This warning is now more informative
                st.info("No papers found matching your query on arXiv. This can happen with very specific or niche topics. Please try a broader query.")
                return pd.DataFrame()
                
            print(f"Found {len(papers_data)} valid papers.")
            return pd.DataFrame(papers_data)
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < retry_attempts - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                st.error(f"Failed to fetch papers from arXiv after {retry_attempts} attempts. Please check your connection or try again later.")
                return pd.DataFrame()
    return pd.DataFrame()