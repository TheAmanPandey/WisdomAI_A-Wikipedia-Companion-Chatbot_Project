# WisdomAI🤖: A Wikipedia Companion Chatbot

## Overview
The objective of this project is to build a Wikipedia-based chatbot, WisdomAI🤖, using `Retrieval-Augmented Generation (RAG)`. The chatbot leverages LangChain, HuggingFace models, and a Chroma vector store to answer user queries based on real-time retrieval of Wikipedia articles. By combining large language models with retrieval techniques, WikiBot provides contextually relevant and accurate answers to user queries, effectively utilizing Wikipedia data.

The project involves:

- **Streamlit**: Delivers an interactive user interface for real-time user interaction.
- **Requests and Beautiful Soup libs**: `requests` fetches the HTML content of the specific **`Wikipedia`** page, while `Beautiful Soup` extracts main content from it.
- **RecursiveTextSplitter**: Splits the text content scrapped from **Wikipedia** into manageable chunks.
- **Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` Model**: Creates text embeddings.
- **Chroma Vector Database**: Efficiently stores and retrieves text embeddings for semantic search.
- **LangChain**: Integrates the language model (LLM) with the vector database.
- **`Meta-Llama-3-8B-Instruct` Model with HuggingFace API**: Provides the processing power for natural language understanding.
- **Directive-based prompt pattern**: Guides the language model on how to generate appropriate responses based on the query context and user interaction directives.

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

### Step 2: Launch Wiki_Bot

1. **Set Up API Key**: Ensure your HuggingFace API Token is in the .env file
```bash
HUGGINGFACEHUB_API_TOKEN = "<HUGGINGFACEHUB_API_TOKEN>"
```
2. **Launch**: After setting up the API Key, launch the Wiki Bot interface by running:
```bash
streamlit run wikibot.py
```
## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.