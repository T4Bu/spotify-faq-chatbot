# Constructing an FAQ Chatbot with LangChain and LLM APIs

Ben Bosco

Computer Science 311

Study.com

March 28 2026

---

## 1. Chatbot Name and Function

**SpotBot** is an FAQ chatbot developed in Python that responds to user inquiries about Spotify. It employs retrieval-augmented generation (RAG) techniques to identify and retrieve the top relevant FAQ entries from a curated dataset containing 56 questions from the Spotify support website. It then sends these entries as context to the Anthropic Claude API in order to formulate a response that is natural and conversational. The chatbot addresses questions related to managing accounts and subscriptions, audio playback and quality, audio downloads, playlists, privacy, and troubleshooting. The objective is to provide a user with a response to a common question about Spotify in a timely manner, thereby eliminating the need to sift through several support pages.

## 2. NLP/LLM Technique(s) Employed

In this application, I implemented two primary NLP/LLM techniques:

**Retrieval-Augmented Generation (RAG)** is the primary technique and framework I utilized for this application. Instead of relying on only the LLM's training data, RAG retrieves relevant documents from a knowledge base and uses them as context in the prompt. This helps the chatbot to provide answers that are based on the actual contents of the Spotify FAQ and reduces the phenomenon of 'hallucination'. I specifically chose RAG because it allows me to control exactly what information the chatbot has access to, which is especially important for accuracy in answering questions in a product FAQ (Lewis et al., 2020).

**Semantic Similarity Search with Embeddings** is the technique applied for the retrieval process. Each FAQ is transformed into a vector embedding utilizing the all-MiniLM-L6-v2 sentence transformer model. Each time a user poses a question, the user’s query is embedded the same way, and the 3 most similar FAQ entries are obtained using cosine similarity from ChromaDB. This allows the chatbot to match questions even if the user phrases a question differently than the FAQ. For instance, the question (suggested by a user) “how much does Spotify cost” will lead to the FAQ concerning available plans even though the phrases do not match (Reimers & Gurevych, 2019).

**Large Language Model (Claude)** is the final answer generator. I used Anthropic's Claude (claude-sonnet-4-20250514) via the LangChain framework. The LLM is provided with the context of the FAQ entries and a system prompt that states to answer solely from the provided context. I picked Claude as it is good with following instructions as well as staying within the context and not fabricating.

## 3. Dataset Information

### 3.1 Dataset Source

The FAQ dataset was constructed from the official Spotify support website (support.spotify.com). The data was gathered from publicly accessible support articles on account management, subscriptions, playback, and other relevant issues.

- Source: Spotify Support (https://support.spotify.com)
- Format: CSV file (`spotify_faq_data.csv`)

### 3.2 Number of Records

The dataset contains **56 FAQ entries** across 7 categories.

### 3.3 Number of Features

Each record contains **3 features** (columns).

### 3.4 Feature Definition

| Feature Name | Details | Type |
|---------------|--------|-------|
| category | Type of topic for the FAQ entry (e.g. Account, Subscription, Playback) | string |
| question | FAQ query | string |
| answer | Response to the query | string |

### 3.5 Steps For Processing

1. **Data Collection:** The question and answer pair for the FAQ section were collected from the Spotify site and organized as query-response pairs.

2. **Categorization:** Each entry was classified into one of 7 segments: Account, Subscription, Payments, Playback, Features, Privacy, and Troubleshooting.

3. **Document Transformation:** Each row of the FAQ was transformed into a LangChain Document, where the question and answer were the page content and the category and question were the meta.

4. **Generation of Embeddings:** Each document was transformed into 384-dimensional vector representations using the all-MiniLM-L6-v2 sentence transformer model.

5. **Indexing of Vector Storage:** The embedded documents were indexed in ChromaDB for efficient retrieval during similarity search.

## 4. Libraries, Toolkits, and Frameworks

| Library | Role |

|---|---|

| **LangChain** (langchain-core, langchain-anthropic, langchain-community) | Framework for constructing the RAG pipeline. Handles prompt templates, document management, and the decoupling of the retriever from the LLM. |

| **Anthropic Claude API** (anthropic, langchain-anthropic) | Supplies the large language model responsible for producing answers triggered by the context of the retrieved FAQ. |

| **ChromaDB** (chromadb) | Vector database that offers storing and querying capabilities to FAQ embeddings. Performs similarity searches to retrieve pertinent FAQ entries for individual user queries. |

| **HuggingFace Sentence Transformers** (sentence-transformers, langchain-huggingface) | Provides vector embeddings for FAQ text, using the all-MiniLM-L6-v2 model. These embeddings make semantic search possible. |

| **Pandas** (pandas) | Parses the FAQ dataset from the CSV format into a structured DataFrame. |

| **python-dotenv** (python-dotenv) | Retrieves the Anthropic API key from a `.env` file to keep the credentials from being stored in the source code. |

## 5. Application Design and Implementation

I have structured SpotBot as a RAG pipeline comprising four key steps:

```

User Question

      |

      v

[1. Embedding] --> Convert question to vector (all-MiniLM-L6-v2)

      |

      v

[2. Retrieval] --> ChromaDB similarity search (top 3 FAQ matches)

      |

      v

[3. Prompt Assembly] --> System prompt + retrieved FAQ context + user question

      |

      v

[4. LLM Response] --> Claude generates answer from context

      |

      v

Answer displayed to user

```

**Stage 1 — Data Loading and Indexing:** Upon starting up, the app accesses the CSV file. Each row is synthesized as a LangChain Document.

The all-MiniLM-L6-v2 model was used to embed these documents and then saved to ChromaDB vector store. With the small size of the dataset, this only takes a few seconds.

**Stage 2 — Question Processing:** Once a user types in a question, it is also embedded using the same sentence transformer model. A cosine similarity search is executed on ChromaDB to retrieve the 3 most similar entries in the FAQ.

**Stage 3 — Prompt Construction:** The incorporated FAQ entries and the user question are the only pieces of information included in the prompt. The prompt instructs Claude to take on the persona of “SpotBot,” which is a Spotify FAQ assistant, and indicates that it can only respond using the information in the provided context. Also, if the context does not have the answer, it instructs the user to go to support.spotify.com.

**Stage 4 — Response Generation:** The extended prompt is directed to Claude through the Anthropic API. The response is provided by Claude, which is FAQ context grounded. The user is shown both the response and the source categories.

The chatbot operates using an interactive loop with a question until the user types "quit" or "exit."

## 6. Instructions on how to Chatbot

### 6.1. Requirements

- Python version 3.9 or above

- Anthropic API key (console.anthropic.com)

### 6.2. Procedure

1. **Navigate to the project directory:**

   ```bash

   cd spotify-faq-chatbot

   ```

2. **Set up a virtual environment:**

   ```bash

   python3 -m venv venv

   source venv/bin/activate        # macOS/Linux

   venv\Scripts\activate            # Windows

   ```

3. **Installation of required packages:**

   ```bash

   pip install -r requirements.txt

   ```

4. **Configure API key:**

   Please edit the .env file and change the placeholder to your key:

   ```

   ANTHROPIC_API_KEY=sk-ant-your-key-here

   ```

5. **Executing the chatbot:**

   ```bash

   python spotify_faq_chatbot.py

   ```

6. **Questions:** Type any question related to Spotify and hit the Enter key. Use the input `quit` to exit.

## 7. Examination

The chatbot answers questions from all 7 FAQ categories. Samples:

-  Queries about subscription plans provide details on pricing and a plan comparison

-  Queries on offline downloads mention the requirement of a Premium subscription and on-device limits

-  Queries about resetting passwords receive guidance in steps

-  Queries about issues not addressed in the FAQ are kindly referred to support.spotify.com

Additionally, each response states from which FAQ category the information was extracted so that the user is aware of the source of the information.

## 8. Discussion and Insights

### Performance

In general, SpotBot performs fairly on answering common questions regarding Spotify. The semantic search captures relevant FAQ entries, and responds adequately to questions framed differently from the original FAQ. Claude synthesizes the contextual information and provides fairly accurate responses, rather than reproducing the FAQ response word for word.

### Strengths

There are a couple of advantages of RAG approach compared to vanilla LLM. Answers are not based on the generic and possibly outdated information from the LLM, but rather based on actual content from Spotify support. Furthermore, I can modify the FAQ dataset at anytime to provide updated content without any re-training — I just modify the CSV and restart. The source category display feature provides users transparency about how the answer came about.

### Limitations

1. **Dataset size:** With 56 FAQ questions, the chatbot is limited to only answer questions captured in the dataset. Questions on niche issues around specific devices, etc, are not catered for.

2. **No conversation memory:** All questions are treated independently. The chatbot does not retain context from any previous questions in the conversation and so questions needing contextual prior responses, such as “ what about the family plan?” after inquiring about pricing, will be disregarded.

3. **Embedding model size:** The all-MiniLM-L6-v2 model is light and fast but not as precise as larger embedding models in dealing with more sophisticated queries.

4. **API dependency:** The chatbot is dependent on stable internet connection and a valid Anthropic API key. Additionally, each user query consumes a small amount of API credits.

### Possible Changes

In my future work, I plan to implement conversational memory by using LangChain’s ConversationBufferMemory so the chatbot can process follow-up questions. I can also try to increase the dataset size by scraping more data from the Spotify support site or including answers from community forums. I can also include a confidence threshold where the chatbot will explicitly state that it guesses.

## 9. References

Anthropic. (2025). Claude API documentation. https://docs.anthropic.com

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis, M., Yih, W., Rocktaschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, *33*, 9459-9474.

Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing*. Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410

Spotify. (2026). Spotify support. Retrieved March 28, 2026, from https://support.spotify.com

