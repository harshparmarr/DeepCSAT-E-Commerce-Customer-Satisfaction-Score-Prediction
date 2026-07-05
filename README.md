DeepCSAT: E-Commerce Customer Satisfaction Score Prediction
Predicting Customer Satisfaction (CSAT) scores using Deep Learning Artificial Neural Networks (ANN) and Machine Learning models by combining structured operational data with customer text feedback.

📌 Project Overview
In e-commerce, understanding customer satisfaction through customer service interactions is vital for service quality, customer retention, and business growth. This project implements a machine learning and deep learning pipeline to accurately predict CSAT scores.

By analyzing customer text remarks alongside operational metadata (such as response times, channel names, agent shifts, and tenure), the system categorizes customer satisfaction into High CSAT (Score 4-5) or Low CSAT (Score 1-3) in real-time, providing actionable insights for service improvement.

📊 Dataset Overview
The dataset contains customer service interaction logs over a one-month period on the e-commerce platform Shopzilla. It includes the following features:

Operational Metadata:
channel_name: Customer service channel (Phone, Chat, Email, etc.)
category & Sub-category: Interaction classifications
response_time_hrs: Hours taken to respond to the issue
Agent Shift: Agent shift timing (Day, Night, Rotational)
Tenure Bucket: Categorized agent tenure (0-6m, 6-12m, 1-2y, 2+y)
Agent_name, Supervisor, Manager: Staff details associated with the interaction
Customer Feedback:
Customer Remarks: Feedback remarks provided by the customer
Target Variable:
CSAT Score: Customer Satisfaction Score (integer 1-5, converted to binary label CSAT_label: 1 if Score 
≥
 4, else 0)
🛠️ Pipeline Architecture
Text Processing & NLP:
Text cleaning (lowercase, removing punctuation, special characters).
Sentiment analysis using TextBlob to calculate sentiment polarity scores.
Text feature extraction using TfidfVectorizer (unigrams and bigrams, limited to top 5,000 features).
Feature Engineering:
Extracted temporal features: hour_reported, day_of_week, and is_weekend.
Computed text length and flags for remarks presence.
Data Preprocessing Pipeline:
ColumnTransformer handles multi-modal inputs:
Text: TF-IDF representation.
Numeric: Standard Scaler scaling.
Categorical: One-Hot Encoding with unknown values handling.
Deep Learning & Machine Learning Models:
Artificial Neural Network (ANN): Multi-Layer Perceptron (MLPClassifier) with hidden layers (100, 50), ReLU activation, Adam optimizer, and early stopping.
XGBoost Classifier
Random Forest Classifier
Logistic Regression
📈 Model Performance & Results
All models were trained on 68,725 records and evaluated on 17,182 test records:

Model	Test Accuracy	F1-Score (Low CSAT)	F1-Score (High CSAT)	Training Time
ANN (MLPClassifier)	86.04%	0.44	0.92	82.66s
XGBoost	86.00%	0.41	0.92	6.40s
Random Forest	77.80%	0.41	0.86	1076.54s (~18m)
Logistic Regression	73.38%	0.45	0.82	1.92s
The ANN model achieved the highest accuracy of 86.04% and shows strong robustness for predicting customer satisfaction levels.

🚀 Interactive Web Application
An interactive web application was developed using Streamlit to allow customer support agents and supervisors to input customer remarks and operational details to get real-time CSAT predictions.

Running the App Locally:
Install dependencies:
pip install -r requirements.txt
Start the Streamlit application:
streamlit run app.py --server.port 8510
Open http://localhost:8510 in your browser.
📂 Project Structure
Deep_CSAT_Project/
├── DeepCSAT_Ecommerce.ipynb   # Model training and data analysis notebook
├── app.py                     # Streamlit application
├── requirements.txt           # Project dependencies
├── main/
│   └── artifacts/             # Trained pipelines and metadata
│       ├── ann_pipeline.joblib
│       ├── xgb_pipeline.joblib
│       ├── logreg_pipeline.joblib
│       └── categorical_values.json
└── README.md                  # Project documentation
(Note: The Random Forest pipeline artifact rf_pipeline.joblib is excluded from Git tracking due to its large file size of 327MB, exceeding GitHub's 100MB file limit).
