# WisdomAI🤖: A Wikipedia Companion Chatbot

## Overview
The objective of this project is to build a Wikipedia-based chatbot, WisdomAI🤖, using `Retrieval-Augmented Generation (RAG)`. The chatbot leverages the MediaWiki API, `sentence-transformers`, `ChromaDB`, and Google's Gemini API to answer user queries based on real-time retrieval of Wikipedia articles. By combining large language models with semantic retrieval, WisdomAI provides contextually relevant and accurate answers grounded in Wikipedia content.

The project involves:

- **Streamlit**: Delivers an interactive user interface for real-time user interaction.
- **MediaWiki API (`requests`)**: Searches Wikipedia and retrieves clean, plain-text article extracts.
- **Paragraph-aware Text Chunking**: Splits Wikipedia articles into manageable overlapping chunks.
- **`sentence-transformers/all-MiniLM-L6-v2`**: Generates normalized text embeddings locally.
- **ChromaDB (`PersistentClient`)**: Stores and retrieves text embeddings for topic-scoped semantic search.
- **Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`)**: Generates grounded responses from the retrieved context.

## Architecture Overview

<img width="1907" height="906" alt="image" src="https://github.com/TheAmanPandey/WisdomAI_A-Wikipedia-Companion-Chatbot_Project/blob/main/assets/image0.png" />

## Let's Chat!

<img width="1907" height="906" alt="image" src="https://github.com/TheAmanPandey/WisdomAI_A-Wikipedia-Companion-Chatbot_Project/blob/main/assets/image1.png"/>
<img width="1907" height="906" alt="image" src="https://github.com/TheAmanPandey/WisdomAI_A-Wikipedia-Companion-Chatbot_Project/blob/main/assets/image2.png"/>
<img width="1907" height="906" alt="image" src="https://github.com/TheAmanPandey/WisdomAI_A-Wikipedia-Companion-Chatbot_Project/blob/main/assets/image3.png"/>

## Instructions on How to Setup and Run

### Step 1: Install Required Python Libraries

Install the necessary libraries from the requirements.txt file:

```bash
pip install -r requirements.txt
```
**NOTE:**
If there is issue with Chroma and Pysqlite3 installation, follow below steps 
- Download Python 3.11 version or above and then install chromadb using below command
```bash
pip install chromadb
``` 
- For pysqlite3 installation keep the wheel file (available in Github repo) in your project directory and run below command
```bash
pip install pysqlite3_wheels-0.5.0-cp311-cp311-win_amd64
```

### Step 2: Launch WisdomAI

1. **Set Up API Key**: Add your Google Gemini API key to a `.env` file in the project root:
```bash
GEMINI_API_KEY="your_gemini_api_key_here"
```
2. **Launch**: After setting up the API key, launch the Streamlit interface by running:
```bash
streamlit run wikibot.py
```
## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.