# Case Study Part 1: Sentiment Analysis of E-Commerce Customer Reviews

This project classifies customer reviews from an online women's clothing retailer as **negative**, **neutral**, or **positive**. It compares a majority-class baseline with three TF-IDF based models (Complement Naive Bayes, Linear SVM, and Logistic Regression) and explains which words and phrases drive each sentiment.

## Repository contents

| File or folder | What it is |
|---|---|
| `Case_Study_Part_1_Sentiment_Analysis.ipynb` | The full analysis notebook, saved with all outputs |
| `Womens Clothing E-Commerce Reviews.csv` | The original, unmodified dataset |
| `Requirements.txt` | Python libraries and the exact versions used |
| `Figures/` | The four charts produced by the notebook |
| `README.md` | This file |

## Dataset

* **Name:** Women's E-Commerce Clothing Reviews
* **Original source:** Kaggle, https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
* **License:** CC0 (public domain)
* **Industry:** E-commerce (online fashion retail)
* **Size:** 23,486 reviews and 10 columns
* **Columns used:** `Review Text` (the model input) and `Rating` (1 to 5 stars, used to create the sentiment label). `Department Name` is used for summary statistics only.

The notebook loads the CSV directly from this repository, so no download or upload is needed.

**Sentiment labels:** 1 to 2 stars = negative, 3 stars = neutral, 4 to 5 stars = positive.

**Every row is accounted for:**

| Step | Rows |
|---|---|
| Rows in the original file | 23,486 |
| Removed: no review text | 845 |
| Removed: exact duplicate review text | 7 |
| **Rows used in the analysis** | **22,634** |

**Class distribution after cleaning:** negative 2,369 (10.5%), neutral 2,823 (12.5%), positive 17,442 (77.1%).

## How to run the project

### Option A: Google Colab (recommended, nothing to install)

1. Open the notebook in Colab with this link:
   https://colab.research.google.com/github/Virginia440/Case-Study-1-Sentiment-Analysis-Ecommerce-Reviews/blob/main/Case_Study_Part_1_Sentiment_Analysis.ipynb

   Or, in Colab, go to **File > Open notebook > GitHub**, paste this repository's address, and choose the notebook.
2. Click **Runtime > Run all**.
3. The full run takes about 2 minutes. Section 6 (cross-validation) is the slowest part.

### Option B: Your own computer

1. Download this repository (**Code > Download ZIP**) and unzip it, or clone it with Git.
2. Open a terminal in the project folder and install the libraries:
   ```
   pip install -r Requirements.txt
   pip install notebook
   ```
3. Start Jupyter and open the notebook:
   ```
   jupyter notebook Case_Study_Part_1_Sentiment_Analysis.ipynb
   ```
4. Click **Run > Run All Cells**.

**Both options need an internet connection.** The notebook reads the dataset from this repository and downloads three NLTK word lists (stopwords, wordnet, omw-1.4) the first time it runs.

## What the notebook does

| Section | Step |
|---|---|
| 1 | Loads libraries, sets the random seed (42), and loads the data |
| 2 | Removes empty and duplicate reviews and creates the sentiment labels |
| 3 | Summary statistics: class distribution, review length, sentiment by department |
| 4 | Text preprocessing: lowercase, expand negative contractions, remove punctuation and numbers, tokenize, remove stop words, lemmatize |
| 5 | Stratified 80/20 train/test split, TF-IDF features, and a Truncated SVD (PCA-style) view of the feature space |
| 6 | Model tuning with grid search and stratified 5-fold cross-validation, scored by macro F1 |
| 7 | Final evaluation on the held-out test set: accuracy, macro scores, per-class F1, confusion matrices |
| 8 | Interpretation of the Logistic Regression word weights, including negated phrases |
| 9 | Prints the Python and library versions |

### Key design choices

* **Negation handling:** contractions such as "didn't" are expanded to "did not", and the words *not, no, nor, never, but,* and *too* are kept out of the stop word list. TF-IDF uses single words and word pairs, so phrases such as "not good" and "too small" become their own features.
* **No data leakage:** the data is split before any learned step. TF-IDF sits inside a scikit-learn `Pipeline`, so it is refit within each training fold during cross-validation. The test set is used only once, in Section 7.
* **Model selection:** the final model (Logistic Regression) was chosen by cross-validated macro F1 in Section 6, before the test set was used.
* **Class imbalance:** results are judged mainly by macro F1, which gives each class equal weight. Linear SVM and Logistic Regression use `class_weight="balanced"`.

## Expected results

If your run matches these numbers, the analysis has been reproduced.

**Cross-validation (training set, 5 folds):**

| Model | Best settings | Mean macro F1 | Std |
|---|---|---|---|
| Majority baseline | none | 0.290 | 0.000 |
| Naive Bayes | alpha = 0.1, words + word pairs | 0.599 | 0.016 |
| Linear SVM | C = 0.5, words + word pairs | 0.620 | 0.013 |
| Logistic Regression | C = 1.0, words + word pairs | 0.628 | 0.008 |

**Test set (4,527 reviews):**

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Majority baseline | 0.770 | 0.257 | 0.333 | 0.290 |
| Naive Bayes | 0.807 | 0.593 | 0.614 | 0.602 |
| Linear SVM | 0.824 | 0.626 | 0.608 | 0.616 |
| Logistic Regression | 0.793 | 0.600 | 0.641 | 0.616 |

## Reproducibility notes

* **Random seed:** 42 is used for the train/test split, the cross-validation folds, the SVD, and the models.
* **Environment used:** Google Colab, Python 3.13.18, with the library versions listed in `Requirements.txt`.
* **Small differences:** a different version of scikit-learn or NLTK can change results slightly, usually in the third decimal place. Installing from `Requirements.txt` avoids this.
* **Figures:** the notebook recreates the four charts each time it runs and saves them to a folder named `figures`. The copies in this repository's `Figures/` folder are from the original run.

## Author

Virginia Murage

