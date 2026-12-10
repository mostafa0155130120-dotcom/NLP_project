# COVID-19 Tweet Sentiment Analysis

## Files
- `/Sentiment_Analysis_LSTM_BERT.ipynb
`: end-to-end notebook for EDA, preprocessing, stratified split, BiLSTM, optional SimpleRNN, DistilBERT, evaluation, and saving.
- `app.py`: Streamlit inference UI.
- `requirements.txt`: Python dependencies.
- `saved_models/`: created after running the notebook's save section.

## Dataset
Download the COVID-19 NLP Text Classification dataset and place `Corona_NLP_train.csv` in this directory. Optionally place `Corona_NLP_test.csv` here too. The notebook uses `encoding="ISO-8859-1"` as required.

## Run
1. Install packages: `pip install -r requirements.txt`
2. Open `/Sentiment_Analysis_LSTM_BERT.ipynb
` and run cells from top to bottom.
3. For DistilBERT, use a GPU runtime if possible. Set quick-run limits in the configuration cell for a smoke test, then remove limits for final results.
4. Run the app: `streamlit run app.py`

## Important
The app only lists models whose artifacts exist. Run the notebook's save section first. Do not claim a model is best until you compare actual held-out results. The recurrent model's deployment cleaning should ideally be kept identical to the notebook preprocessing function.
