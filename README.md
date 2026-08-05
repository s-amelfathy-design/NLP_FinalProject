# AI Quiz Generator using T5 and BERT

An NLP-based quiz generation system that automatically generates questions from text using **T5** and answers them using a **BERT-based question-answering model**.

The project uses the **SQuAD dataset** and includes text preprocessing, Word2Vec embeddings, TF-IDF, question classification, automatic question generation, question answering, model evaluation, and an interactive Flask web interface.

---

## Project Overview

The goal of this project is to create an automated quiz generation system using Natural Language Processing and Transformer models.

The final system combines two main components:

* **T5** for automatic question generation
* **BERT-based Question Answering** for extracting answers from the provided context

The generated questions can then be presented through an interactive web application where users answer questions and receive immediate feedback and a final score.

---

## System Workflow

```text
SQuAD Dataset
      |
      v
Text Preprocessing
      |
      v
Tokenization and Cleaning
      |
      +-------------------------+
      |                         |
      v                         v
 Word2Vec                  TF-IDF Analysis
 CBOW / Skip-gram
      |
      v
Embedding Visualization
PCA and t-SNE
      |
      v
Train / Validation / Test Split
      |
      +---------------------------+
      |                           |
      v                           v
T5 Question Generation      BERT Question Answering
      |                           |
      +-------------+-------------+
                    |
                    v
            AI Quiz Generator
                    |
                    v
             Flask Web Interface
```

---

## Dataset

The project uses the **SQuAD dataset in CSV format** from Kaggle.

Dataset:

```text
ananthu017/squad-csv-format
```

The dataset is automatically downloaded using `kagglehub`.

The original dataset contains:

```text
86,821 samples
```

with the following columns:

| Column         | Description                        |
| -------------- | ---------------------------------- |
| `context`      | Passage containing the information |
| `question`     | Question related to the context    |
| `text`         | Correct answer                     |
| `answer_start` | Starting position of the answer    |
| `id`           | Question identifier                |

For this project, the first **5,001 samples** are used for experimentation.

---

## Data Preprocessing

Text preprocessing is performed before training and evaluation.

The preprocessing function:

* Converts text to lowercase
* Removes punctuation
* Removes special characters
* Removes extra spaces
* Tokenizes the text

Example:

```python
def clean_text(text):
    if isinstance(text, str):
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    return ""
```

Three cleaned columns are created:

```text
clean_context
clean_question
clean_answer
```

---

## Tokenization

The project experiments with both:

* NLTK tokenization
* spaCy tokenization

### NLTK

```python
sentences_nltk = sent_tokenize(sample_text)
words_nltk = word_tokenize(sample_text)
```

### spaCy

```python
nlp = spacy.load("en_core_web_sm")

doc = nlp(sample_text)

sentences_spacy = [sent.text for sent in doc.sents]
tokens_spacy = [token.text for token in doc]
```

This allows different NLP preprocessing approaches to be explored and compared.

---

## Stopword Removal and Lemmatization

The project applies stopword removal using both NLTK and spaCy.

### NLTK Stopword Removal

```python
filtered_nltk = [
    w.lower()
    for w in words_nltk
    if w.lower() not in stop_words and w.isalpha()
]
```

### spaCy Lemmatization

```python
filtered_spacy = [
    token.lemma_.lower()
    for token in doc
    if not token.is_stop and token.is_alpha
]
```

spaCy additionally converts words into their base or lemma form.

---

## Dataset Split

The processed dataset is divided into:

* 70% Training
* 15% Validation
* 15% Testing

using:

```python
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)
```

---

# Word Embeddings

The project explores Word2Vec using both major training approaches:

1. Skip-gram
2. Continuous Bag of Words (CBOW)

---

## Skip-gram

The Skip-gram Word2Vec model is trained using:

```python
w2v_skip = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=5,
    sg=1,
    epochs=10
)
```

Configuration:

| Parameter          |     Value |
| ------------------ | --------: |
| Vector Size        |       100 |
| Window Size        |         5 |
| Minimum Word Count |         5 |
| Epochs             |        10 |
| Architecture       | Skip-gram |

The trained model can find semantically similar words using:

```python
w2v_skip.wv.most_similar("late")
```

---

## CBOW

The Continuous Bag of Words model uses:

```python
w2v_cbow = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=5,
    sg=0,
    epochs=10
)
```

The main difference is:

```text
sg = 1 -> Skip-gram

sg = 0 -> CBOW
```

The notebook compares similar-word predictions produced by the two embedding approaches.

---

# Word Embedding Visualization

The project visualizes Word2Vec embeddings using two dimensionality reduction techniques.

## PCA

Principal Component Analysis reduces the 100-dimensional embeddings into two dimensions.

```python
pca = PCA(n_components=2)

reduced = pca.fit_transform(vectors)
```

This allows the learned word vectors to be displayed on a two-dimensional scatter plot.

---

## t-SNE

t-SNE is also used to visualize semantic relationships between words.

```python
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=42
)
```

A maximum of 1,000 words is sampled for visualization.

Both Skip-gram and CBOW embeddings are visualized using t-SNE.

---

# Question Type Classification

The project includes a rule-based method for classifying questions.

Question categories include:

```text
PERSON
TIME
LOCATION
REASON
OBJECT
FACT
```

For example:

```python
if "who" in question:
    return "PERSON"

elif "when" in question:
    return "TIME"

elif "where" in question:
    return "LOCATION"
```

This provides a basic analysis of the different question types in the dataset.

---

# TF-IDF

TF-IDF is used to represent document contexts numerically.

```python
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)
```

The project also implements context similarity using **Cosine Similarity**.

```python
similarities = cosine_similarity(
    query_vec,
    tfidf_matrix
)
```

This allows the system to find contexts that are most similar to a given query.

---

# Transformer Models

The main quiz generation system uses two Transformer-based models.

## T5

T5 is used for **question generation**.

The final question-generation model used in the evaluation section is:

```text
valhalla/t5-small-qg-hl
```

A context is converted into an input prompt:

```python
input_text = f"generate question: {context}"
```

The model then generates a question using beam search:

```python
outputs = t5_model.generate(
    inputs,
    max_length=50,
    num_beams=5
)
```

---

## BERT-Based Question Answering

A Hugging Face question-answering pipeline is used to find answers inside a given context.

```python
bert_pipeline = pipeline("question-answering")
```

The notebook's default pipeline loads:

```text
distilbert-base-cased-distilled-squad
```

The model receives:

```text
Context + Question
```

and returns:

```text
Predicted Answer + Confidence Score
```

Example:

```python
bert_result = bert_pipeline(
    question=question,
    context=context
)
```

---

# Combined T5 and BERT Quiz Generator

The final system combines both Transformer models.

The workflow is:

```text
Context
   |
   v
T5
   |
   v
Generated Question
   |
   v
BERT Question Answering
   |
   v
Predicted Answer
```

The function:

```python
generate_quiz_t5_bert()
```

performs the complete process.

For each selected context, the system stores:

```text
Context
Reference Question
T5 Generated Question
Reference Answer
BERT Predicted Answer
BERT Confidence
BLEU Score
```

---

# Model Evaluation

The project evaluates BERT and T5 using different metrics because they perform different NLP tasks.

---

## BERT Evaluation

BERT-based question answering is evaluated using:

* Exact Match
* F1 Score

### Exact Match

Exact Match checks whether the predicted answer exactly matches the reference answer.

```python
def compute_exact_match(pred_answer, true_answer):
    return int(
        pred_answer.strip() ==
        true_answer.strip()
    )
```

### F1 Score

The F1 score measures word overlap between the predicted answer and the correct answer.

---

## BERT Results

The saved notebook produced:

| Metric      |      Score |
| ----------- | ---------: |
| Exact Match | **0.4834** |
| F1 Score    | **0.6234** |

This means approximately **48.34%** of predictions exactly matched the reference answer.

The word-overlap F1 score reached approximately **62.34%**.

---

# T5 Evaluation

T5-generated questions are evaluated using the **BLEU score**.

BLEU compares the generated question with the reference question from SQuAD.

The notebook uses:

```python
sentence_bleu(
    [reference_question],
    generated_tokens,
    weights=(0.5, 0.5)
)
```

---

## T5 Result

The notebook produced:

| Metric       |      Score |
| ------------ | ---------: |
| Average BLEU | **0.0555** |

The relatively low BLEU score reflects the difficulty of evaluating question generation using exact word-sequence similarity.

A generated question may still be valid even if it uses different wording from the reference question.

---

# Final Model Comparison

The evaluation results produced by the notebook are:

| Model         | Task                | Metric      |      Score |
| ------------- | ------------------- | ----------- | ---------: |
| BERT-based QA | Answer Extraction   | Exact Match | **0.4834** |
| BERT-based QA | Answer Extraction   | F1          | **0.6234** |
| T5            | Question Generation | BLEU        | **0.0555** |

The metrics should not be directly interpreted as one model outperforming the other because BERT and T5 perform different tasks.

---

# Error Analysis

The project also examines difficult and incorrectly predicted examples.

For selected test samples, the notebook displays:

```text
Context
Reference Question
Reference Answer
BERT Predicted Answer
T5 Generated Question
```

This helps identify cases where:

* BERT extracts the wrong answer
* BERT extracts only part of the correct answer
* T5 generates a question about a different part of the context
* The context is truncated before important information
* Generated questions differ significantly from the reference question

---

# Interactive Web Application

The project includes a **Flask-based AI Quiz Generator interface**.

The application allows users to:

* Select the number of questions
* Generate questions using T5
* Read the related context
* Enter answers
* Submit answers
* Receive immediate correct or incorrect feedback
* Navigate between questions
* Track the current score
* View quiz progress
* View final results
* Review correct and incorrect answers
* Restart the quiz

The number of questions can be configured between:

```text
1 and 20
```

---

## Quiz Interface Workflow

```text
Choose Number of Questions
          |
          v
Generate Quiz
          |
          v
Display Context
          |
          v
Display T5-Generated Question
          |
          v
User Enters Answer
          |
          v
Compare with Reference Answer
          |
          v
Immediate Feedback
          |
          v
Next Question
          |
          v
Final Score and Review
```

---

# Answer Checking

The web interface uses case-insensitive exact matching.

```python
isCorrect = (
    userAnswer.lower().trim() ==
    correctAnswer.lower().trim()
)
```

The user's answer is compared against the reference answer from the dataset.

The system then marks the response as:

```text
Correct
```

or:

```text
Incorrect
```

---

# Technologies Used

* Python
* TensorFlow
* PyTorch
* Hugging Face Transformers
* T5
* DistilBERT
* NLTK
* spaCy
* Gensim
* Word2Vec
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Flask
* HTML
* CSS
* JavaScript
* KaggleHub
* Google Colab
* ngrok

---

# Installation

Install the required Python packages:

```bash
pip install nltk spacy gensim transformers torch tensorflow scikit-learn pandas numpy matplotlib flask kagglehub pyngrok sentencepiece
```

Download the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

Required NLTK resources are downloaded inside the notebook.

---

# Running the Project

## 1. Clone the Repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd <YOUR-REPOSITORY-NAME>
```

---

## 2. Open the Notebook

Open:

```text
ai_quiz_generator.ipynb
```

using Google Colab or Jupyter Notebook.

Google Colab is recommended because the Transformer models can require significant memory and processing time.

---

## 3. Install Dependencies

Run the installation cells at the beginning of the notebook.

---

## 4. Download the Dataset

The SQuAD dataset is automatically downloaded using:

```python
path = kagglehub.dataset_download(
    "ananthu017/squad-csv-format"
)
```

---

## 5. Run Data Preprocessing

Run the preprocessing cells to:

1. Load the dataset
2. Select the working subset
3. Clean the text
4. Tokenize contexts
5. Remove stopwords
6. Perform lemmatization
7. Create training, validation, and testing sets

---

## 6. Train Word2Vec Models

Run the:

```text
Skip-gram
```

and:

```text
CBOW
```

sections to generate word embeddings.

The embeddings can then be visualized with PCA and t-SNE.

---

## 7. Load Transformer Models

Run the T5 and BERT sections to load the pretrained Transformer models.

The notebook automatically downloads the required model weights from Hugging Face.

---

## 8. Generate a Quiz

Run:

```python
quiz = generate_quiz_t5_bert(
    df,
    num_questions=15
)
```

to generate questions using T5 and predict answers using the BERT-based QA model.

---

## 9. Evaluate the Models

Run the evaluation sections to calculate:

```text
BERT Exact Match
BERT F1 Score
T5 BLEU Score
```

---

## 10. Launch the Web Interface

Run the Flask application section.

The application can then be accessed through the generated ngrok URL when running in Google Colab.

---

# Current Results

The notebook produced the following evaluation results:

```text
BERT Exact Match = 0.4834

BERT F1 Score    = 0.6234

T5 BLEU Score    = 0.0555
```

These results provide a baseline for further improvements to the quiz-generation pipeline.

---

# Limitations

The current implementation has several limitations.

### Context Truncation

Only the first 500 characters of a context are often provided to the Transformer models.

Important information may therefore be excluded.

### Exact Answer Matching

The web application uses exact string matching.

For example:

```text
Correct answer:
New York City

User answer:
New York
```

may be marked incorrect even though the response is partially correct.

### Question Generation Quality

T5 may generate:

* Grammatically incomplete questions
* Questions unrelated to the reference answer
* Questions about a different part of the context

### BLEU Score Limitation

BLEU depends heavily on word overlap.

Two questions can have the same meaning but receive a low BLEU score if they are phrased differently.

### Question and Answer Alignment

T5 generates a new question from the context, while the stored reference answer originally belongs to the dataset's reference question.

Therefore, a generated question may sometimes not correspond perfectly to the original reference answer.

---

# Future Improvements

Possible improvements include:

* Fine-tuning T5 specifically for question generation
* Fine-tuning the QA model on the selected dataset
* Generating questions based on a selected answer or highlighted span
* Ensuring that generated questions and answers are aligned
* Replacing exact answer matching with semantic similarity
* Using Sentence-BERT for answer comparison
* Supporting multiple-choice questions
* Automatically generating distractor answers
* Adding question difficulty levels
* Allowing users to upload their own documents
* Generating quizzes from PDF files
* Supporting different quiz topics
* Improving long-context handling
* Using ROUGE, BERTScore, or semantic evaluation in addition to BLEU
* Adding user authentication
* Saving quiz history and scores
* Deploying the Flask application as a standalone web service

---

# Conclusion

This project demonstrates a complete Natural Language Processing pipeline for automated quiz generation.

The project combines traditional NLP techniques with modern Transformer models, including:

* Text cleaning
* NLTK and spaCy tokenization
* Stopword removal
* Lemmatization
* Word2Vec
* Skip-gram
* CBOW
* PCA
* t-SNE
* TF-IDF
* Cosine similarity
* T5 question generation
* BERT-based question answering
* NLP model evaluation
* Flask web application development

The final system combines **T5 question generation with BERT-based answer extraction** to create an interactive AI-powered quiz application.
