# ARIA: AI Research Intelligence Assistant

ARIA is a web application built to change how we find and understand academic research. It moves beyond simple keyword matching to provide a smarter, more intuitive way to explore the vast world of academic literature using Artificial Intelligence.

This tool is designed for students, researchers, and curious minds who want to spend less time searching and more time learning.


---
## About The Project

Finding the right research paper can feel like searching for a needle in a haystack. Traditional search engines are often rigid, relying on exact keyword matches. If you don't use the precise terminology an author used, you can easily miss groundbreaking work. This creates a barrier to discovery and learning.

ARIA was built to break down that barrier. It's built on the principle of **semantic search**, which focuses on the *meaning* and *context* of your query, not just the words themselves. It uses a powerful AI model to understand the concepts behind the text, allowing it to connect your query to papers that are conceptually similar, even if they don't share any keywords.

But ARIA is more than just a search engine. It's an exploration tool. Once you find a starting point, you can use its interactive features to branch out, discover related ideas, and visualize the entire landscape of the research topic.

---
## Key Features

* **Semantic Search:** At its core, ARIA uses the state-of-the-art `intfloat/e5-large-v2` transformer model. This model has a deep understanding of language and converts text from paper abstracts into a rich, 1024-dimensional vector space. When you search, your query is mapped into this same space, allowing ARIA to find the closest and most relevant papers with incredible accuracy.

* **Find More Like This:** This feature turns passive browsing into active exploration. When you find a paper that is particularly interesting, a single click on the "Find More Like This" button uses that paper's vector as the new focal point for the search. The entire list of results is instantly re-ranked based on similarity to your selection, allowing you to quickly pivot your research direction based on a promising find.

* **Knowledge Graph Visualization:** To help you see the "big picture," ARIA can generate an interactive network graph of your top results. Papers are represented as nodes, and a connecting line is drawn if two papers are highly similar. This visualization helps you instantly spot:
    * **Research Clusters:** Densely connected groups that represent major sub-topics.
    * **Foundational Papers:** Highly connected nodes that are often important survey or review articles.
    * **"Bridge" Papers:** Papers that connect different clusters, often representing interdisciplinary work.

* **Interactive UI:** The entire application is wrapped in a clean, intuitive, and responsive user interface built with Streamlit, making these powerful features accessible and easy to use.

---
## Tech Stack

Here are the major technologies and libraries used to build ARIA, chosen for their power and efficiency:

* **Backend:** Python
* **NLP/Embeddings:** `Sentence-Transformers` was chosen for its easy access to state-of-the-art embedding models like `e5-large-v2`.
* **Vector Operations:** `scikit-learn` and `NumPy` are used for their highly optimized `cosine_similarity` and numerical operations.
* **Data Handling:** `Pandas` provides a robust and efficient way to manage the paper data.
* **Frontend:** `Streamlit` was selected for its ability to rapidly build beautiful, data-centric web apps directly in Python without needing to write separate frontend code.
* **Data Source:** The `arXiv` API provides real-time access to a vast repository of research papers.
* **Visualization:** `pyvis` is used to generate stunning and interactive network graphs with minimal code.

---
## Getting Started

Here's how to get a copy of the project up and running on your local machine.

### Prerequisites

You need to have Python 3.8 or higher installed on your system.

### Installation

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/your-username/ARIA.git](https://github.com/your-username/ARIA.git)
    cd ARIA
    ```
2.  **Create and activate a virtual environment:**
    * On macOS/Linux:
        ```sh
        python3 -m venv venv
        source venv/bin/activate
        ```
    * On Windows:
        ```sh
        python -m venv venv
        .\venv\Scripts\activate
        ```
3.  **Install the required libraries:**
    ```sh
    pip install -r requirements.txt
    ```
    *(The first time you run the app, the sentence-transformer model will be downloaded automatically. This might take a few minutes.)*

---
## Usage

To run the application, make sure your virtual environment is activated and run the following command in your project's root directory:

```sh
streamlit run app.py
```
This will start a local web server and open the ARIA application in your default web browser.

---
## Future Improvements

This project has a solid foundation, but there's always more that can be done. A major future upgrade would be to implement a "Chat with Your Papers" feature using a Retrieval-Augmented Generation (RAG) pipeline. This would allow you to treat your search results as a personal, expert knowledge base and ask specific questions to get summarized, factual answers.


