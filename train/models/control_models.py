"""
train/models/control_models.py
------------------------------
Two simple CONTROL models. They show how far surface regularities alone go: if a
bag of tokens or a few regex counts already classify the synthetic contracts
almost perfectly, near-perfect synthetic scores of the learned models can come
from injection-specific shortcuts rather than from vulnerability semantics.

  tfidf_lr    lexical control: TF-IDF over word tokens (identifiers, keywords,
              numbers; unigrams and bigrams) of the comment-free, identifier-
              neutralised source, fitted per fold on the training split only,
              classified by multinomial logistic regression.
  static_xgb  static-feature control: the same 22 regex counts that form the static
              part of the fused vector (train/features/fused_features.py), classified
              by XGBoost with the main XGBoost settings, without the sentence
              embedding and without augmentation.

Both use the same folds, inputs and class- and source-balanced sample weights as
every other model; nothing is tuned.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from train.config import get_seed
from train.evaluate import run_sklearn_cv
from train.models._real_cv import run_real_cv

TOKEN_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*|\d+"


def _tfidf_fit_predict(train_texts, y_train, train_sources, test_texts, sample_weights=None, hp=None):
    vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, ngram_range=(1, 2),
                          min_df=2, max_features=50000, sublinear_tf=True)
    X_tr = vec.fit_transform(train_texts)                  # vocabulary from TRAIN only
    X_te = vec.transform(test_texts)
    clf = LogisticRegression(C=1.0, max_iter=5000, random_state=get_seed())
    clf.fit(X_tr, y_train, sample_weight=sample_weights)
    return clf.predict(X_te).tolist()


def run_tfidf_lr(texts, labels, source_datasets, splits, persist=True, hp=None):
    print("  [Control] TF-IDF (word uni+bigrams) + logistic regression")
    return run_real_cv("tfidf_lr", texts, labels, source_datasets, splits,
                       fit_predict_fn=_tfidf_fit_predict, persist=persist)


def run_static_xgb(texts, labels, source_datasets, splits, persist=True, hp=None):
    from xgboost import XGBClassifier
    from train.features.fused_features import extract_static_features
    print("  [Control] 22 static regex features + XGBoost (no embedding, no augmentation)")
    X_all = np.vstack([extract_static_features(t) for t in texts])

    def train_fn(X_tr, y_tr, sw, tr_idx):
        clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                            colsample_bytree=0.8, random_state=get_seed())
        clf.fit(X_tr, y_tr, sample_weight=sw)
        return clf

    def predict_fn(clf, X_te):
        return clf.predict(X_te).tolist()

    return run_sklearn_cv(model_name="static_xgb", build_features_fn=lambda _: X_all,
                          train_model_fn=train_fn, predict_fn=predict_fn, texts=texts,
                          labels=labels, source_datasets=source_datasets, splits=splits,
                          persist=persist)
